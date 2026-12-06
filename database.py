import os
import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, scoped_session
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, 'brain_tumour.db')

engine = create_engine(f'sqlite:///{DB_PATH}', connect_args={'check_same_thread': False})
db_session = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))

Base = declarative_base()
Base.query = db_session.query_property()

class User(Base):
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False)
    email = Column(String(120), unique=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    full_name = Column(String(100), nullable=False)
    role = Column(String(20), nullable=False, default='doctor') # 'doctor' or 'admin'
    created_at = Column(DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'full_name': self.full_name,
            'role': self.role,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S') if self.created_at else ''
        }

class Prediction(Base):
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    patient_id = Column(String(50), nullable=False)
    patient_name = Column(String(100), nullable=False)
    patient_age = Column(Integer, nullable=True)
    patient_gender = Column(String(10), nullable=True)
    image_filename = Column(String(255), nullable=False)
    preprocessed_filename = Column(String(255), nullable=True)
    heatmap_filename = Column(String(255), nullable=True)
    predicted_class = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    probabilities_json = Column(Text, nullable=False)
    doctor_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        probs = {}
        try:
            probs = json.loads(self.probabilities_json) if self.probabilities_json else {}
        except Exception:
            probs = {}

        return {
            'id': self.id,
            'user_id': self.user_id,
            'patient_id': self.patient_id,
            'patient_name': self.patient_name,
            'patient_age': self.patient_age,
            'patient_gender': self.patient_gender,
            'image_filename': self.image_filename,
            'preprocessed_filename': self.preprocessed_filename,
            'heatmap_filename': self.heatmap_filename,
            'predicted_class': self.predicted_class,
            'confidence': round(self.confidence, 4),
            'confidence_percent': round(self.confidence * 100, 2),
            'probabilities': probs,
            'doctor_notes': self.doctor_notes or '',
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S') if self.created_at else ''
        }

class AuditLog(Base):
    __tablename__ = 'audit_logs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=True)
    username = Column(String(50), nullable=False)
    action = Column(String(100), nullable=False)
    details = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'username': self.username,
            'action': self.action,
            'details': self.details or '',
            'timestamp': self.timestamp.strftime('%Y-%m-%d %H:%M:%S') if self.timestamp else ''
        }

def init_db():
    Base.metadata.create_all(bind=engine)
    
    # Create default admin and doctor if none exist
    session = db_session()
    try:
        admin = session.query(User).filter_by(username='admin').first()
        if not admin:
            admin_user = User(
                username='admin',
                email='admin@hospital.org',
                full_name='System Administrator',
                role='admin'
            )
            admin_user.set_password('admin123')
            session.add(admin_user)

        doctor = session.query(User).filter_by(username='doctor').first()
        if not doctor:
            doctor_user = User(
                username='doctor',
                email='dr.smith@hospital.org',
                full_name='Dr. Sarah Smith, MD (Neuro-Oncology)',
                role='doctor'
            )
            doctor_user.set_password('doctor123')
            session.add(doctor_user)

        session.commit()
    except Exception as e:
        session.rollback()
        print(f"Error seeding initial database users: {e}")
    finally:
        session.close()

def log_action(username, action, details='', user_id=None):
    session = db_session()
    try:
        log = AuditLog(user_id=user_id, username=username, action=action, details=details)
        session.add(log)
        session.commit()
    except Exception as e:
        session.rollback()
        print(f"Error logging audit action: {e}")
    finally:
        session.close()
