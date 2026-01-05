import pickle
import os
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure NLTK resources (only downloads if missing)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class PersonalityPredictor:
    """
    Personality trait predictor that supports:
      - classifier models with predict_proba (one binary classifier per trait OR multi-output)
      - regressor models with predict (multi-output regression returning scores)
    """

    DEFAULT_TRAITS = [
        'communication',
        'teamwork',
        'leadership',
        'problem_solving',
        'emotional_stability'
    ]

    def __init__(self, model_path=None, vectorizer_path=None, trait_names=None):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        # Default paths point to app/ml_model/
        if model_path is None:
            model_path = os.path.join(BASE_DIR, 'ml_model', 'model.pkl')
        if vectorizer_path is None:
            vectorizer_path = os.path.join(BASE_DIR, 'ml_model', 'vectorizer.pkl')

        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.trait_names = trait_names or self.DEFAULT_TRAITS

        self.model = None
        self.vectorizer = None
        self.stop_words = set(stopwords.words('english'))
        self.is_classifier = False

        # Try loading
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            self.load_model()
        else:
            print(
                f"Model or vectorizer not found. Expected:\n  {self.model_path}\n  {self.vectorizer_path}"
            )

    def load_model(self):
        """Load model and vectorizer; determine whether it's classifier or regressor."""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)

            with open(self.vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)

            # Determine type
            self.is_classifier = hasattr(self.model, "predict_proba")
            print(
                "Model and vectorizer loaded successfully! (Classifier: "
                f"{self.is_classifier})"
            )
        except Exception as e:
            print(f"Error loading model/vectorizer: {e}")
            raise

    def preprocess_text(self, text):
        """Lowercase, remove non-alpha chars, tokenize, remove stopwords, join."""
        text = (text or "").lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        return " ".join(tokens)

    def predict_personality(self, responses):
        """
        responses: list of text responses
        returns: dict of trait -> score (0-100) and 'overall'
        """
        if self.model is None or self.vectorizer is None:
            raise Exception("Model not loaded. Please train the model first.")

        combined = " ".join(responses or [])
        processed = self.preprocess_text(combined)
        vec = self.vectorizer.transform([processed])

        scores = {}

        if self.is_classifier:
            # classifier path: try to robustly extract positive-class probabilities
            try:
                probs = self.model.predict_proba(vec)
            except Exception as e:
                # fallback if some custom models use a different interface
                raise RuntimeError(f"Classifier predict_proba failed: {e}")

            # sklearn multi-output classifiers often return a list of arrays (one per estimator)
            if isinstance(probs, list):
                # each item in list is array shape (n_samples, n_classes)
                positive_probs = []
                for p in probs:
                    # take positive class probability for sample 0
                    if p.ndim == 2 and p.shape[1] >= 2:
                        positive_probs.append(float(p[0, 1]))
                    else:
                        # fallback: if only one prob per sample, take first
                        positive_probs.append(float(p[0, 0]))
            else:
                arr = np.array(probs)
                # If arr is (n_samples, n_traits) -> assume already the positive probs
                if arr.ndim == 2 and arr.shape[0] >= 1:
                    # If number of columns matches number of traits, use them
                    if arr.shape[1] == len(self.trait_names):
                        positive_probs = arr[0].tolist()
                    # If flatten format with 2 columns per trait (like chained format), pick every second
                    elif arr.shape[1] >= 2 * len(self.trait_names):
                        positive_probs = [float(arr[0, i * 2 + 1]) for i in range(len(self.trait_names))]
                    else:
                        # fallback: take first row and normalize to 0-1
                        first_row = arr[0]
                        # try to map progressively
                        positive_probs = []
                        for i in range(len(self.trait_names)):
                            idx = min(i, len(first_row) - 1)
                            positive_probs.append(float(first_row[idx]))
                else:
                    raise RuntimeError("Unexpected predict_proba shape.")

            # clamp and scale
            for name, p in zip(self.trait_names, positive_probs):
                score = max(0.0, min(1.0, float(p))) * 100.0
                scores[name] = round(score, 2)

        else:
            # regressor path: expect predict returns shape (1, n_traits) or (n_traits,)
            try:
                pred = self.model.predict(vec)
            except Exception as e:
                raise RuntimeError(f"Regressor predict failed: {e}")

            arr = np.array(pred)
            if arr.ndim == 2 and arr.shape[0] >= 1:
                vals = arr[0]
            elif arr.ndim == 1:
                vals = arr
            else:
                vals = arr.flatten()

            # If values aren't in 0-100 range (e.g., model outputs 0-1), try to scale sensibly.
            # We'll assume values > 1 are already on 0-100 scale; otherwise multiply by 100.
            for i, name in enumerate(self.trait_names):
                if i < len(vals):
                    v = float(vals[i])
                    if 0.0 <= v <= 1.0:
                        score = v * 100.0
                    else:
                        # clamp to 0-100
                        score = max(0.0, min(100.0, v))
                else:
                    score = 0.0
                scores[name] = round(score, 2)

        # compute overall as mean of traits
        if scores:
            scores['overall'] = round(float(np.mean(list(scores.values()))), 2)
        else:
            scores['overall'] = 0.0

        return scores

    def generate_summary(self, scores):
        """Return a short human-friendly summary of strengths & improvements."""
        trait_labels = {
            'communication': 'Communication',
            'teamwork': 'Teamwork',
            'leadership': 'Leadership',
            'problem_solving': 'Problem-Solving',
            'emotional_stability': 'Emotional Stability'
        }

        def get_label(score):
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

        summary_parts = []

        # Exclude 'overall' from trait ranking
        trait_items = [(t, s) for t, s in scores.items() if t != 'overall']
        sorted_traits = sorted(trait_items, key=lambda x: x[1], reverse=True)

        strengths = [t for t, _ in sorted_traits[:2]]
        if strengths:
            names = [trait_labels.get(t, t.replace('_', ' ').title()) for t in strengths]
            summary_parts.append(f"Key Strengths: {', '.join(names)}.")

        # lowest trait
        if sorted_traits:
            worst_trait, worst_score = sorted_traits[-1]
            if worst_score < 60:
                worst_name = trait_labels.get(worst_trait, worst_trait.replace('_', ' ').title())
                summary_parts.append(f"Area for Development: {worst_name}.")
