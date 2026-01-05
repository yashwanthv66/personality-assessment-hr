from datetime import datetime
from flask_login import UserMixin
from app import db, login_manager

# ... rest of the code stays the same

@login_manager.user_loader
def load_user(user_id):
    """Load user by ID for Flask-Login"""
    return User.query.get(int(user_id))

class User(db.Model, UserMixin):
    """User model for authentication and role management"""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='candidate')  # 'candidate' or 'hr'
    full_name = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    
    # Relationships
    responses = db.relationship('Response', backref='user', lazy='dynamic', cascade='all, delete-orphan')
    assessments = db.relationship('Assessment', backref='user', lazy='dynamic', cascade='all, delete-orphan')
    
    def __repr__(self):
        return f'<User {self.username}>'
    
    def is_hr(self):
        """Check if user has HR role"""
        return self.role == 'hr'

class Question(db.Model):
    """Assessment questions for personality evaluation"""
    __tablename__ = 'questions'
    
    id = db.Column(db.Integer, primary_key=True)
    question_text = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50), nullable=False)  # Communication, Teamwork, etc.
    order = db.Column(db.Integer, nullable=False, default=0)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    
    # Relationships
    responses = db.relationship('Response', backref='question', lazy='dynamic')
    
    def __repr__(self):
        return f'<Question {self.id}: {self.category}>'

class Response(db.Model):
    """User responses to assessment questions"""
    __tablename__ = 'responses'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    question_id = db.Column(db.Integer, db.ForeignKey('questions.id'), nullable=False, index=True)
    response_text = db.Column(db.Text, nullable=False)
    assessment_id = db.Column(db.Integer, db.ForeignKey('assessments.id'), nullable=True, index=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    
    def __repr__(self):
        return f'<Response {self.id} by User {self.user_id}>'

class Assessment(db.Model):
    """Assessment results with personality predictions"""
    __tablename__ = 'assessments'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Personality trait scores (0-100)
    communication_score = db.Column(db.Float, nullable=False)
    teamwork_score = db.Column(db.Float, nullable=False)
    leadership_score = db.Column(db.Float, nullable=False)
    problem_solving_score = db.Column(db.Float, nullable=False)
    emotional_stability_score = db.Column(db.Float, nullable=False)
    
    # Overall assessment
    overall_score = db.Column(db.Float, nullable=False)
    summary = db.Column(db.Text, nullable=True)
    
    completed_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    
    # Relationships
    responses = db.relationship('Response', backref='assessment', lazy='dynamic')
    
    def __repr__(self):
        return f'<Assessment {self.id} for User {self.user_id}>'
    
    def get_trait_label(self, score):
        """Convert numerical score to label"""
        if score >= 80:
            return 'Excellent'
        elif score >= 60:
            return 'Good'
        elif score >= 40:
            return 'Average'
        elif score >= 20:
            return 'Below Average'
        else:
            return 'Needs Improvement'

def create_default_questions():
    """Create default assessment questions if database is empty"""
    if Question.query.count() == 0:
        questions = [
            # Communication
            {
                'question_text': 'Describe a situation where you had to explain a complex concept to someone with no background knowledge. How did you approach it?',
                'category': 'Communication',
                'order': 1
            },
            {
                'question_text': 'Tell me about a time when you had to give difficult feedback to a colleague or team member. How did you handle it?',
                'category': 'Communication',
                'order': 2
            },
            # Teamwork
            {
                'question_text': 'Describe a successful team project you were part of. What was your role and how did you contribute?',
                'category': 'Teamwork',
                'order': 3
            },
            {
                'question_text': 'Tell me about a time when you had to work with a difficult team member. How did you handle the situation?',
                'category': 'Teamwork',
                'order': 4
            },
            # Leadership
            {
                'question_text': 'Describe a situation where you took the initiative to lead a project or team. What was the outcome?',
                'category': 'Leadership',
                'order': 5
            },
            {
                'question_text': 'Tell me about a time when you had to motivate others to achieve a common goal. What approach did you take?',
                'category': 'Leadership',
                'order': 6
            },
            # Problem-Solving
            {
                'question_text': 'Describe a complex problem you faced and how you approached solving it. What was the result?',
                'category': 'Problem-Solving',
                'order': 7
            },
            {
                'question_text': 'Tell me about a time when you had to make a difficult decision with incomplete information. How did you proceed?',
                'category': 'Problem-Solving',
                'order': 8
            },
            # Emotional Stability
            {
                'question_text': 'Describe a high-pressure situation you faced. How did you manage your stress and emotions?',
                'category': 'Emotional Stability',
                'order': 9
            },
            {
                'question_text': 'Tell me about a time when you received criticism or negative feedback. How did you react and what did you learn?',
                'category': 'Emotional Stability',
                'order': 10
            }
        ]
        
        for q_data in questions:
            question = Question(**q_data)
            db.session.add(question)
        
        db.session.commit()
        print("Default questions created successfully!")