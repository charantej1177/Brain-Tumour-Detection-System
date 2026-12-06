-- Brain Tumour Detection System Database Schema (SQLite / PostgreSQL / MySQL)

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(120) UNIQUE NOT NULL,
    password_hash VARCHAR(256) NOT NULL,
    full_name VARCHAR(100) NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'doctor', -- 'doctor' or 'admin'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER FOREIGN KEY REFERENCES users(id) ON DELETE SET NULL,
    patient_id VARCHAR(50) NOT NULL,
    patient_name VARCHAR(100) NOT NULL,
    patient_age INTEGER,
    patient_gender VARCHAR(10),
    image_filename VARCHAR(255) NOT NULL,
    preprocessed_filename VARCHAR(255),
    heatmap_filename VARCHAR(255),
    predicted_class VARCHAR(50) NOT NULL, -- 'glioma', 'meningioma', 'notumor', 'pituitary'
    confidence FLOAT NOT NULL,
    probabilities_json TEXT NOT NULL,
    doctor_notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    username VARCHAR(50) NOT NULL,
    action VARCHAR(100) NOT NULL,
    details TEXT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indices for rapid querying
CREATE INDEX IF NOT EXISTS idx_predictions_patient_id ON predictions(patient_id);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_class ON predictions(predicted_class);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
