import os
from datetime import timedelta
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Application configuration"""

    # Secret key for session management
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'

    # MySQL Database Configuration
    # Format: mysql+pymysql://username:password@host:port/database
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        'mysql+pymysql://root:password@localhost:3306/hr_assessment_db'

    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ECHO = False

    # Session configuration
    PERMANENT_SESSION_LIFETIME = timedelta(hours=2)

    # ML Model paths
    MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml_model', 'model.pkl')
    VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'ml_model', 'vectorizer.pkl')