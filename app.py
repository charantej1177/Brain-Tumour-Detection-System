import os
import json
import uuid
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, session, redirect, url_for, send_from_directory
import tensorflow as tf
from database import db_session, init_db, User, Prediction, AuditLog, log_action
from preprocess import load_and_preprocess_mri, generate_gradcam_heatmap, create_synthetic_heatmap

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'brain_tumour_model.h5')
METRICS_PATH = os.path.join(BASE_DIR, 'model_metrics.json')
UPLOADS_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
HEATMAPS_DIR = os.path.join(BASE_DIR, 'static', 'heatmaps')
SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_LABELS = {
    'glioma': 'Glioma Tumour',
    'meningioma': 'Meningioma Tumour',
    'notumor': 'No Tumour (Normal Brain Scan)',
    'pituitary': 'Pituitary Tumour'
}

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'brain_tumour_detection_secret_key_2026')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Global model container
_model = None

def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            print("Model file not found. Running seed setup...")
            from seed_data import setup_all
            setup_all()
        print(f"Loading Keras CNN model from {MODEL_PATH}...")
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

@app.teardown_appcontext
def shutdown_session(exception=None):
    db_session.remove()

# ================= AUTHENTICATION ENDPOINTS =================

@app.route('/api/auth/login', methods=['POST'])
def login():
    data = request.json or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()

    if not username or not password:
        return jsonify({'error': 'Username and password are required.'}), 400

    user = db_session.query(User).filter_by(username=username).first()
    if not user or not user.check_password(password):
        return jsonify({'error': 'Invalid username or password.'}), 401

    session['user_id'] = user.id
    session['username'] = user.username
    session['role'] = user.role
    session['full_name'] = user.full_name

    log_action(user.username, 'LOGIN', f"User logged in with role '{user.role}'", user_id=user.id)

    return jsonify({
        'message': 'Login successful',
        'user': user.to_dict()
    })

@app.route('/api/auth/logout', methods=['POST'])
def logout():
    username = session.get('username', 'anonymous')
    user_id = session.get('user_id')
    if username != 'anonymous':
        log_action(username, 'LOGOUT', 'User logged out', user_id=user_id)
    session.clear()
    return jsonify({'message': 'Logged out successfully'})

@app.route('/api/auth/me', methods=['GET'])
def get_current_user():
    if 'user_id' not in session:
        return jsonify({'authenticated': False}), 200

    user = db_session.query(User).get(session['user_id'])
    if not user:
        session.clear()
        return jsonify({'authenticated': False}), 200

    return jsonify({
        'authenticated': True,
        'user': user.to_dict()
    })

@app.route('/api/auth/register', methods=['POST'])
def register():
    data = request.json or {}
    username = data.get('username', '').strip()
    email = data.get('email', '').strip()
    password = data.get('password', '').strip()
    full_name = data.get('full_name', '').strip()
    role = data.get('role', 'doctor').strip()

    if not username or not email or not password or not full_name:
        return jsonify({'error': 'All fields are required.'}), 400

    if role not in ['doctor', 'admin']:
        role = 'doctor'

    existing_user = db_session.query(User).filter((User.username == username) | (User.email == email)).first()
    if existing_user:
        return jsonify({'error': 'Username or Email already registered.'}), 400

    new_user = User(username=username, email=email, full_name=full_name, role=role)
    new_user.set_password(password)

    db_session.add(new_user)
    db_session.commit()

    log_action(session.get('username', 'System'), 'USER_REGISTRATION', f"Registered user '{username}' with role '{role}'")

    return jsonify({'message': 'Account created successfully', 'user': new_user.to_dict()})

# ================= MODEL INFERENCE & ANALYSIS =================

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        patient_id = request.form.get('patient_id', '').strip() or f"PAT-{uuid.uuid4().hex[:6].upper()}"
        patient_name = request.form.get('patient_name', '').strip() or "Anonymous Patient"
        patient_age = request.form.get('patient_age', type=int) or 45
        patient_gender = request.form.get('patient_gender', '').strip() or "Unspecified"
        doctor_notes = request.form.get('doctor_notes', '').strip()
        sample_name = request.form.get('sample_name', '').strip()

        file = request.files.get('mri_image')
        image_path = None
        saved_filename = None

        if file and file.filename != '':
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in ['.jpg', '.jpeg', '.png', '.dcm', '.bmp']:
                return jsonify({'error': 'Unsupported image format. Please upload JPG, PNG, or BMP.'}), 400

            unique_id = uuid.uuid4().hex[:8]
            saved_filename = f"mri_{unique_id}{ext if ext in ['.jpg', '.png'] else '.jpg'}"
            image_path = os.path.join(UPLOADS_DIR, saved_filename)
            file.save(image_path)

        elif sample_name:
            sample_file_path = os.path.join(SAMPLES_DIR, f"{sample_name}_sample.jpg")
            if not os.path.exists(sample_file_path):
                return jsonify({'error': f"Sample '{sample_name}' not found."}), 400

            unique_id = uuid.uuid4().hex[:8]
            saved_filename = f"sample_{sample_name}_{unique_id}.jpg"
            image_path = os.path.join(UPLOADS_DIR, saved_filename)
            
            # Copy sample file to uploads
            img = cv2.imread(sample_file_path)
            cv2.imwrite(image_path, img)

        else:
            return jsonify({'error': 'No image file uploaded or sample scan selected.'}), 400

        # Preprocess MRI with OpenCV
        input_tensor, preprocessed_rgb, cropped_rgb = load_and_preprocess_mri(image_path)

        # Preprocessed image save
        preprocessed_filename = f"prep_{saved_filename}"
        preprocessed_path = os.path.join(UPLOADS_DIR, preprocessed_filename)
        cv2.imwrite(preprocessed_path, cv2.cvtColor(preprocessed_rgb, cv2.COLOR_RGB2BGR))

        # Model Inference
        model = get_model()
        predictions = model.predict(input_tensor)[0]

        top_class_idx = int(np.argmax(predictions))
        predicted_class = CLASSES[top_class_idx]
        confidence = float(predictions[top_class_idx])

        probabilities = {CLASSES[i]: float(predictions[i]) for i in range(len(CLASSES))}

        # Grad-CAM Heatmap generation
        superimposed_rgb, heatmap_only_rgb = generate_gradcam_heatmap(model, input_tensor, cropped_rgb, top_class_idx)
        heatmap_filename = f"heatmap_{saved_filename}"
        heatmap_path = os.path.join(HEATMAPS_DIR, heatmap_filename)
        cv2.imwrite(heatmap_path, cv2.cvtColor(superimposed_rgb, cv2.COLOR_RGB2BGR))

        # Store in Database
        user_id = session.get('user_id')
        prediction_record = Prediction(
            user_id=user_id,
            patient_id=patient_id,
            patient_name=patient_name,
            patient_age=patient_age,
            patient_gender=patient_gender,
            image_filename=saved_filename,
            preprocessed_filename=preprocessed_filename,
            heatmap_filename=heatmap_filename,
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities_json=json.dumps(probabilities),
            doctor_notes=doctor_notes
        )
        db_session.add(prediction_record)
        db_session.commit()

        username = session.get('username', 'Guest/Doctor')
        log_action(username, 'SCAN_DIAGNOSIS', f"Processed scan for {patient_name} ({patient_id}) -> {predicted_class} ({confidence*100:.1f}%)", user_id=user_id)

        result_payload = prediction_record.to_dict()
        result_payload['class_label'] = CLASS_LABELS.get(predicted_class, predicted_class)
        result_payload['is_tumour'] = (predicted_class != 'notumor')
        result_payload['image_url'] = f"/static/uploads/{saved_filename}"
        result_payload['preprocessed_url'] = f"/static/uploads/{preprocessed_filename}"
        result_payload['heatmap_url'] = f"/static/heatmaps/{heatmap_filename}"

        return jsonify({
            'success': True,
            'prediction': result_payload
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': f"Failed to process MRI scan: {str(e)}"}), 500

# ================= HISTORY & RECORDS =================

@app.route('/api/history', methods=['GET'])
def get_history():
    query_str = request.args.get('q', '').strip()
    class_filter = request.args.get('class', '').strip()
    
    query = db_session.query(Prediction)
    if query_str:
        query = query.filter((Prediction.patient_name.ilike(f"%{query_str}%")) | (Prediction.patient_id.ilike(f"%{query_str}%")))
    if class_filter and class_filter in CLASSES:
        query = query.filter(Prediction.predicted_class == class_filter)

    predictions = query.order_by(Prediction.created_at.desc()).all()
    results = []
    for p in predictions:
        d = p.to_dict()
        d['class_label'] = CLASS_LABELS.get(p.predicted_class, p.predicted_class)
        d['is_tumour'] = (p.predicted_class != 'notumor')
        d['image_url'] = f"/static/uploads/{p.image_filename}"
        d['preprocessed_url'] = f"/static/uploads/{p.preprocessed_filename}" if p.preprocessed_filename else f"/static/uploads/{p.image_filename}"
        d['heatmap_url'] = f"/static/heatmaps/{p.heatmap_filename}" if p.heatmap_filename else f"/static/uploads/{p.image_filename}"
        results.append(d)

    return jsonify({'history': results})

@app.route('/api/history/<int:record_id>', methods=['GET'])
def get_history_detail(record_id):
    pred = db_session.query(Prediction).get(record_id)
    if not pred:
        return jsonify({'error': 'Record not found'}), 404

    d = pred.to_dict()
    d['class_label'] = CLASS_LABELS.get(pred.predicted_class, pred.predicted_class)
    d['is_tumour'] = (pred.predicted_class != 'notumor')
    d['image_url'] = f"/static/uploads/{pred.image_filename}"
    d['preprocessed_url'] = f"/static/uploads/{pred.preprocessed_filename}" if pred.preprocessed_filename else f"/static/uploads/{pred.image_filename}"
    d['heatmap_url'] = f"/static/heatmaps/{pred.heatmap_filename}" if pred.heatmap_filename else f"/static/uploads/{pred.image_filename}"

    return jsonify({'record': d})

@app.route('/api/history/<int:record_id>/notes', methods=['PUT'])
def update_doctor_notes(record_id):
    pred = db_session.query(Prediction).get(record_id)
    if not pred:
        return jsonify({'error': 'Record not found'}), 404

    notes = request.json.get('doctor_notes', '').strip()
    pred.doctor_notes = notes
    db_session.commit()

    log_action(session.get('username', 'Doctor'), 'UPDATE_NOTES', f"Updated diagnosis notes for Patient ID {pred.patient_id}")
    return jsonify({'message': 'Notes updated successfully', 'record': pred.to_dict()})

@app.route('/api/history/<int:record_id>', methods=['DELETE'])
def delete_record(record_id):
    pred = db_session.query(Prediction).get(record_id)
    if not pred:
        return jsonify({'error': 'Record not found'}), 404

    db_session.delete(pred)
    db_session.commit()

    log_action(session.get('username', 'User'), 'DELETE_RECORD', f"Deleted diagnosis record #{record_id}")
    return jsonify({'message': 'Record deleted successfully'})

# ================= STATS & ANALYTICS =================

@app.route('/api/stats', methods=['GET'])
def get_stats():
    total_scans = db_session.query(Prediction).count()
    tumour_scans = db_session.query(Prediction).filter(Prediction.predicted_class != 'notumor').count()
    normal_scans = db_session.query(Prediction).filter(Prediction.predicted_class == 'notumor').count()

    class_counts = {}
    for c in CLASSES:
        class_counts[c] = db_session.query(Prediction).filter(Prediction.predicted_class == c).count()

    conf_rows = db_session.query(Prediction.confidence).all()
    avg_confidence = float(np.mean([r[0] for r in conf_rows])) * 100 if conf_rows else 95.5

    metrics_data = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, 'r') as f:
                metrics_data = json.load(f)
        except Exception as e:
            print(f"Error reading metrics JSON: {e}")

    return jsonify({
        'total_scans': total_scans,
        'tumour_scans': tumour_scans,
        'normal_scans': normal_scans,
        'tumour_rate': round((tumour_scans / total_scans * 100), 1) if total_scans > 0 else 0,
        'class_counts': class_counts,
        'avg_confidence': round(avg_confidence, 2),
        'model_metrics': metrics_data
    })

@app.route('/api/samples', methods=['GET'])
def get_samples():
    samples = [
        {
            'name': 'glioma',
            'title': 'Glioma Sample MRI',
            'category': 'Glioma Tumour',
            'thumb_url': '/static/samples/glioma_sample.jpg' if os.path.exists(os.path.join(SAMPLES_DIR, 'glioma_sample.jpg')) else ''
        },
        {
            'name': 'meningioma',
            'title': 'Meningioma Sample MRI',
            'category': 'Meningioma Tumour',
            'thumb_url': '/static/samples/meningioma_sample.jpg' if os.path.exists(os.path.join(SAMPLES_DIR, 'meningioma_sample.jpg')) else ''
        },
        {
            'name': 'notumor',
            'title': 'Normal Brain MRI',
            'category': 'No Tumour',
            'thumb_url': '/static/samples/notumor_sample.jpg' if os.path.exists(os.path.join(SAMPLES_DIR, 'notumor_sample.jpg')) else ''
        },
        {
            'name': 'pituitary',
            'title': 'Pituitary Sample MRI',
            'category': 'Pituitary Tumour',
            'thumb_url': '/static/samples/pituitary_sample.jpg' if os.path.exists(os.path.join(SAMPLES_DIR, 'pituitary_sample.jpg')) else ''
        }
    ]
    return jsonify({'samples': samples})

@app.route('/static/samples/<path:filename>')
def serve_samples(filename):
    return send_from_directory(SAMPLES_DIR, filename)

# ================= ADMIN ROUTES =================

@app.route('/api/admin/users', methods=['GET'])
def list_users():
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized. Admin access required.'}), 403

    users = db_session.query(User).all()
    return jsonify({'users': [u.to_dict() for u in users]})

@app.route('/api/admin/logs', methods=['GET'])
def list_logs():
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized. Admin access required.'}), 403

    logs = db_session.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(100).all()
    return jsonify({'logs': [l.to_dict() for l in logs]})

# ================= PRINTABLE MEDICAL REPORT =================

@app.route('/report/<int:record_id>')
def view_report(record_id):
    pred = db_session.query(Prediction).get(record_id)
    if not pred:
        return "Report not found", 404

    d = pred.to_dict()
    d['class_label'] = CLASS_LABELS.get(pred.predicted_class, pred.predicted_class)
    d['is_tumour'] = (pred.predicted_class != 'notumor')

    user = db_session.query(User).get(pred.user_id) if pred.user_id else None
    doctor_name = user.full_name if user else "Dr. Sarah Smith, MD"

    return render_template('report.html', record=d, doctor_name=doctor_name, now=datetime.utcnow().strftime('%B %d, %Y'))

# ================= SPA FRONTEND ROUTE =================

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    # Initialize DB & Model check on startup
    if not os.path.exists(MODEL_PATH):
        print("Initial boot: setting up database and training model...")
        from seed_data import setup_all
        setup_all()
    else:
        init_db()

    print("Starting Brain Tumour Detection System Server on http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
