# 🧠 NeuroScan AI - Full-Stack Brain Tumour Detection System

An AI-powered medical diagnostic web application that classifies Brain MRI scans into four categories (**Glioma**, **Meningioma**, **Pituitary Tumour**, or **No Tumour / Normal**) using OpenCV preprocessing, a TensorFlow/Keras Convolutional Neural Network (CNN), Grad-CAM heatmap feature visualization, an SQLite database for diagnostic history tracking, and a modern medical dashboard UI.

---

## 🌟 Key Features

- **Multi-Class CNN Classifier**: Classifies MRI scans across 4 distinct anatomical classes (`glioma`, `meningioma`, `pituitary`, `notumor`) with confidence scoring.
- **OpenCV Image Processing Pipeline**: Includes noise reduction via Gaussian Blur, CLAHE (Contrast Limited Adaptive Histogram Equalization) contrast enhancement, and brain contour skull-stripping.
- **Grad-CAM Visual Heatmap**: Superimposes class-activation heatmaps onto original MRI scans to pinpoint exact tumour focal regions for medical practitioners.
- **Pre-Loaded Sample MRI Selector**: Instant 1-click test loads for Glioma, Meningioma, Pituitary, and Normal scans.
- **Patient Diagnosis History**: SQLite database logging patient metadata, original scan, filtered scan, Grad-CAM heatmap, classification outcome, confidence meters, and doctor notes.
- **PDF Report Generation**: Printable medical diagnostic report page with demographics, multi-angle scan visualization, confidence distribution table, and doctor sign-off block.
- **Interactive Analytics Dashboard**: Visual breakdown of total scans, tumour type distribution (Chart.js Doughnut Chart), model accuracy, loss curves, and validation metrics.
- **Authentication & Role-Based Security**: Doctor and Administrator user roles with password hashing (Werkzeug) and system audit trail.

---

## 🏗️ Tech Stack

- **Frontend**: HTML5, Vanilla CSS3 (Custom Dark Medical Theme, Glassmorphism, Responsive Grid), JavaScript (ES6+ SPA architecture), Chart.js
- **Backend Framework**: Python Flask (REST API)
- **Database**: SQLite with SQLAlchemy ORM
- **Deep Learning Framework**: TensorFlow / Keras (CNN Classifier saved as `.h5`)
- **Computer Vision & Math**: OpenCV (`cv2`), NumPy, Pandas, Scikit-Learn, Matplotlib

---

## 📁 Project Directory Structure

```
Brain Tumour Detection System/
├── app.py                   # Main Flask backend application & REST API
├── database.py              # SQLite database models (User, Prediction, AuditLog)
├── preprocess.py            # OpenCV preprocessing pipeline & Grad-CAM visualizer
├── train_model.py           # Keras CNN model training & evaluation script
├── seed_data.py             # Setup script: dataset generation, model build, database seeding
├── brain_tumour_model.h5    # Trained Keras CNN model file
├── model_metrics.json       # Exported model evaluation metrics (Accuracy, Loss, CM)
├── requirements.txt         # Python package dependencies
├── schema.sql               # Database schema definition SQL
├── README.md                # System documentation & deployment guide
├── static/
│   ├── css/
│   │   └── style.css        # Modern medical dashboard UI stylesheet
│   ├── js/
│   │   └── main.js         # Single-Page Application controller
│   ├── uploads/             # Directory for uploaded patient MRI scans
│   ├── heatmaps/            # Generated Grad-CAM heatmap visualizations
│   └── images/              # Model performance plots (accuracy & loss curves)
├── templates/
│   ├── index.html           # Main SPA dashboard template
│   └── report.html          # Printable PDF medical diagnostic report template
└── samples/                 # Pre-packaged sample MRI images for quick demo testing
```

---

## 🚀 Quick Setup & Execution Guide

### Prerequisites
- Python 3.9+ installed on your system.

### Step 1: Install Dependencies
Open terminal in the project directory and install required Python packages:

```bash
pip install -r requirements.txt
```

### Step 2: Seed & Train Model
Run the setup script to initialize the SQLite database, generate sample MRI datasets, build and train the Keras `.h5` model, and populate demo records:

```bash
python seed_data.py
```

### Step 3: Run the Web Server
Launch the Flask development application:

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🔐 Default Credentials

| Role | Username | Password | Privileges |
| :--- | :--- | :--- | :--- |
| **Doctor** | `doctor` | `doctor123` | Upload MRIs, view analysis & Grad-CAM, add notes, export PDF reports |
| **Administrator** | `admin` | `admin123` | All Doctor privileges + User account management & Audit Logs |

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/auth/login` | `POST` | Authenticate user & start session |
| `/api/auth/me` | `GET` | Get current logged-in user profile |
| `/api/predict` | `POST` | Upload MRI / select sample, run OpenCV & Keras model, generate Grad-CAM |
| `/api/history` | `GET` | Retrieve paginated/filtered patient diagnosis records |
| `/api/history/<id>` | `DELETE` | Delete diagnosis record |
| `/api/history/<id>/notes` | `PUT` | Update clinical doctor notes |
| `/api/stats` | `GET` | Get system summary counters, class breakdown & accuracy curves |
| `/api/admin/users` | `GET` | List user accounts (Admin only) |
| `/api/admin/logs` | `GET` | List system audit log entries (Admin only) |
| `/report/<id>` | `GET` | View printable medical report page |

---

## 📊 Deep Learning Model Architecture

The deep learning classifier is built using TensorFlow/Keras with the following layer stack:
1. **Input Layer**: `(224, 224, 3)` normalized RGB image tensor.
2. **Convolutional Blocks**: 4 consecutive `Conv2D` layers (32, 64, 128, 256 filters) with ReLU activation, `BatchNormalization`, and `MaxPooling2D`.
3. **Pooling**: `GlobalAveragePooling2D` layer to reduce spatial feature dimensions while retaining activations.
4. **Classification Head**: Dense layer with 256 units, `Dropout(0.4)` regularization, and 4-unit `Softmax` output layer corresponding to `glioma`, `meningioma`, `notumor`, `pituitary`.
5. **Loss Function**: `categorical_crossentropy` optimized using Adam (`lr=0.0005`).

---

## 🌐 Deployment Instructions

### Production Deployment (Gunicorn & Nginx)
For Linux production server deployment:

1. Install Gunicorn:
   ```bash
   pip install gunicorn
   ```
2. Run application via Gunicorn:
   ```bash
   gunicorn --workers 4 --bind 0.0.0.0:5000 app:app
   ```
3. Configure Nginx reverse proxy to forward traffic from port 80/443 to `http://127.0.0.1:5000`.
