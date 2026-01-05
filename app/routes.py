from flask import render_template, url_for, flash, redirect, request, jsonify
from flask_login import login_user, current_user, logout_user, login_required
from app import db, bcrypt
from app.models import User, Question, Response, Assessment
from app.ml_utils import PersonalityPredictor
import os

# ===============================
# ML MODEL INITIALIZATION (FIXED)
# ===============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "ml_model", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "ml_model", "vectorizer.pkl")

predictor = PersonalityPredictor(
    model_path=MODEL_PATH,
    vectorizer_path=VECTORIZER_PATH
)

print("DEBUG → Model loaded:", predictor.model is not None)
print("DEBUG → Vectorizer loaded:", predictor.vectorizer is not None)


# ===============================
# ROUTE REGISTRATION
# ===============================

def register_routes(app):

    @app.route('/')
    @app.route('/index')
    def index():
        return render_template('index.html')

    @app.route('/register', methods=['GET', 'POST'])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for('dashboard'))

        if request.method == 'POST':
            username = request.form.get('username')
            email = request.form.get('email')
            password = request.form.get('password')
            full_name = request.form.get('full_name')
            role = request.form.get('role', 'candidate')

            if not all([username, email, password, full_name]):
                flash('All fields are required!', 'danger')
                return redirect(url_for('register'))

            if User.query.filter_by(username=username).first():
                flash('Username already exists!', 'danger')
                return redirect(url_for('register'))

            if User.query.filter_by(email=email).first():
                flash('Email already registered!', 'danger')
                return redirect(url_for('register'))

            hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

            user = User(
                username=username,
                email=email,
                password_hash=hashed_password,
                full_name=full_name,
                role=role
            )

            db.session.add(user)
            db.session.commit()

            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))

        return render_template('register.html')

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for('dashboard'))

        if request.method == 'POST':
            username = request.form.get('username')
            password = request.form.get('password')

            user = User.query.filter_by(username=username).first()

            if user and bcrypt.check_password_hash(user.password_hash, password):
                login_user(user)
                flash(f'Welcome back, {user.full_name}!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid username or password.', 'danger')

        return render_template('login.html')

    @app.route('/logout')
    @login_required
    def logout():
        logout_user()
        flash('Logged out successfully.', 'info')
        return redirect(url_for('index'))

    @app.route('/dashboard')
    @login_required
    def dashboard():
        if current_user.is_hr():
            return redirect(url_for('hr_dashboard'))
        return redirect(url_for('candidate_dashboard'))

    @app.route('/candidate/dashboard')
    @login_required
    def candidate_dashboard():
        latest_assessment = Assessment.query.filter_by(
            user_id=current_user.id
        ).order_by(Assessment.completed_at.desc()).first()

        return render_template(
            'candidate_dashboard.html',
            latest_assessment=latest_assessment
        )

    @app.route('/assessment/start')
    @login_required
    def start_assessment():
        if current_user.is_hr():
            flash('HR users cannot take assessments.', 'warning')
            return redirect(url_for('hr_dashboard'))

        questions = Question.query.filter_by(is_active=True).order_by(Question.order).all()
        return render_template('assessment.html', questions=questions)

    @app.route('/assessment/submit', methods=['POST'])
    @login_required
    def submit_assessment():
        if current_user.is_hr():
            return jsonify({'error': 'HR users cannot submit assessments'}), 403

        try:
            data = request.get_json()
            responses = data.get('responses', [])

            if not responses:
                return jsonify({'error': 'No responses provided'}), 400

            response_texts = []
            response_objects = []

            for r in responses:
                text = r.get('response_text', '').strip()
                qid = r.get('question_id')

                if text:
                    response_texts.append(text)
                    response_objects.append(
                        Response(
                            user_id=current_user.id,
                            question_id=qid,
                            response_text=text
                        )
                    )

            if not response_texts:
                return jsonify({'error': 'Empty responses'}), 400

            # ===============================
            # ML PREDICTION (NOW WORKS)
            # ===============================
            scores = predictor.predict_personality(response_texts)
            summary = predictor.generate_summary(scores)

            assessment = Assessment(
                user_id=current_user.id,
                communication_score=scores.get('communication', 0),
                teamwork_score=scores.get('teamwork', 0),
                leadership_score=scores.get('leadership', 0),
                problem_solving_score=scores.get('problem_solving', 0),
                emotional_stability_score=scores.get('emotional_stability', 0),
                overall_score=scores.get('overall', 0),
                summary=summary
            )

            db.session.add(assessment)
            db.session.flush()

            for resp in response_objects:
                resp.assessment_id = assessment.id
                db.session.add(resp)

            db.session.commit()

            return jsonify({
                'success': True,
                'assessment_id': assessment.id
            })

        except Exception as e:
            db.session.rollback()
            print("Assessment error:", e)
            return jsonify({'error': str(e)}), 500

    @app.route('/assessment/results/<int:assessment_id>')
    @login_required
    def view_results(assessment_id):
        assessment = Assessment.query.get_or_404(assessment_id)

        if not current_user.is_hr() and assessment.user_id != current_user.id:
            flash('Unauthorized access.', 'danger')
            return redirect(url_for('dashboard'))

        return render_template('results.html', assessment=assessment)

    @app.route('/hr/dashboard')
    @login_required
    def hr_dashboard():
        if not current_user.is_hr():
            flash('Access denied.', 'danger')
            return redirect(url_for('candidate_dashboard'))

        candidates = db.session.query(User, Assessment)\
            .outerjoin(Assessment, User.id == Assessment.user_id)\
            .filter(User.role == 'candidate')\
            .order_by(Assessment.completed_at.desc())\
            .all()

        return render_template('hr_dashboard.html', candidates=candidates)


# ===============================
# REGISTER ROUTES
# ===============================

from flask import current_app as app
register_routes(app)
