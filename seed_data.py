import os
import json
import cv2
import numpy as np
from database import init_db, db_session, User, Prediction, log_action
from train_model import train_and_evaluate, create_synthetic_mri_scan, MODEL_PATH, BASE_DIR

SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')
UPLOADS_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
HEATMAPS_DIR = os.path.join(BASE_DIR, 'static', 'heatmaps')

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def setup_all():
    print("=== Brain Tumour Detection System Setup ===")
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(HEATMAPS_DIR, exist_ok=True)

    # 1. Database Init
    print("[1/4] Initializing Database Schema & Seed Accounts...")
    init_db()

    # 2. Check / Train Model
    if not os.path.exists(MODEL_PATH):
        print("[2/4] Model file brain_tumour_model.h5 not found. Training CNN model...")
        train_and_evaluate()
    else:
        print(f"[2/4] Model file found at {MODEL_PATH}")

    # 3. Generate Sample MRI Scans for quick UI demo testing
    print("[3/4] Generating Sample MRI Images for demonstration...")
    sample_files = {}
    for cls in CLASSES:
        sample_path = os.path.join(SAMPLES_DIR, f"{cls}_sample.jpg")
        img = create_synthetic_mri_scan(cls, seed=101)
        cv2.imwrite(sample_path, img)
        sample_files[cls] = sample_path

    # 4. Seed initial historical diagnosis records in DB
    print("[4/4] Seeding sample prediction history records...")
    session = db_session()
    try:
        count = session.query(Prediction).count()
        if count == 0:
            doctor = session.query(User).filter_by(username='doctor').first()
            user_id = doctor.id if doctor else 1

            sample_cases = [
                {
                    'patient_id': 'PAT-90821',
                    'patient_name': 'Eleanor Vance',
                    'patient_age': 46,
                    'patient_gender': 'Female',
                    'class': 'glioma',
                    'conf': 0.9452,
                    'notes': 'High-density infiltrative lesion observed in left temporal lobe. Recommended immediate contrast-enhanced MRI & biopsy consultation.'
                },
                {
                    'patient_id': 'PAT-90822',
                    'patient_name': 'Robert Chen',
                    'patient_age': 58,
                    'patient_gender': 'Male',
                    'class': 'meningioma',
                    'conf': 0.9610,
                    'notes': 'Extra-axial dural-based mass in parasagittal region with characteristic dural tail sign.'
                },
                {
                    'patient_id': 'PAT-90823',
                    'patient_name': 'Sarah Jenkins',
                    'patient_age': 32,
                    'patient_gender': 'Female',
                    'class': 'notumor',
                    'conf': 0.9880,
                    'notes': 'Symmetrical brain parenchyma. Ventricles & sulci within normal anatomical limits. No hyperintense focal mass.'
                },
                {
                    'patient_id': 'PAT-90824',
                    'patient_name': 'Marcus Brody',
                    'patient_age': 51,
                    'patient_gender': 'Male',
                    'class': 'pituitary',
                    'conf': 0.9234,
                    'notes': 'Sellar/suprasellar microadenoma enhancing lesion. Hormone level panel requested.'
                }
            ]

            for case in sample_cases:
                # Copy sample scan to uploads
                orig_filename = f"sample_{case['patient_id'].lower()}.jpg"
                orig_path = os.path.join(UPLOADS_DIR, orig_filename)
                
                scan_img = create_synthetic_mri_scan(case['class'], seed=hash(case['patient_id']) % 1000)
                cv2.imwrite(orig_path, scan_img)

                # Heatmap overlay sample
                heatmap_filename = f"heatmap_{case['patient_id'].lower()}.jpg"
                heatmap_path = os.path.join(HEATMAPS_DIR, heatmap_filename)
                
                # Synthetic heatmap
                hmap = cv2.applyColorMap(cv2.cvtColor(scan_img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
                superimposed = cv2.addWeighted(scan_img, 0.6, hmap, 0.4, 0)
                cv2.imwrite(heatmap_path, superimposed)

                # Create probabilities breakdown
                probs = {c: 0.01 for c in CLASSES}
                probs[case['class']] = case['conf']
                rem = (1.0 - case['conf']) / (len(CLASSES) - 1)
                for c in CLASSES:
                    if c != case['class']:
                        probs[c] = round(rem, 4)

                pred = Prediction(
                    user_id=user_id,
                    patient_id=case['patient_id'],
                    patient_name=case['patient_name'],
                    patient_age=case['patient_age'],
                    patient_gender=case['patient_gender'],
                    image_filename=orig_filename,
                    preprocessed_filename=orig_filename,
                    heatmap_filename=heatmap_filename,
                    predicted_class=case['class'],
                    confidence=case['conf'],
                    probabilities_json=json.dumps(probs),
                    doctor_notes=case['notes']
                )
                session.add(pred)

            session.commit()
            log_action('system', 'INITIAL_SEED', 'Seeded default database records and sample scans.')
            print("Successfully seeded sample records.")
    except Exception as e:
        session.rollback()
        print(f"Error seeding database records: {e}")
    finally:
        session.close()

    print("=== Setup Complete! ===")

if __name__ == '__main__':
    setup_all()
