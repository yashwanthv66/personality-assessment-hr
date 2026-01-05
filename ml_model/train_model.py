"""
ML Model Training Script

This script trains a personality assessment model using:
- TF-IDF for feature extraction
- Logistic Regression for classification

WHY THESE TECHNIQUES?
--------------------
1. TF-IDF (Term Frequency-Inverse Document Frequency):
   - Converts text to numerical vectors
   - Weights important words higher
   - Ignores common words (stopwords)
   - Simple, interpretable, and effective for text
   - Doesn't require large datasets

2. Logistic Regression:
   - Fast training and prediction
   - Works well with small to medium datasets
   - Provides probability scores (useful for confidence)
   - Interpretable coefficients (can see which words matter)
   - Handles multi-label classification well
   - Industry-standard for text classification

This approach is realistic for HR applications and explainable to stakeholders.
"""

"""
ML Model Training Script
"""

import pickle
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from training_data import get_training_data

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# ... rest of the code stays the same

def preprocess_text(text):
    """
    Preprocess text for ML model
    - Lowercase
    - Remove special characters
    - Tokenize
    - Remove stopwords
    """
    stop_words = set(stopwords.words('english'))
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords and short words
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Join tokens back
    cleaned_text = ' '.join(tokens)
    
    return cleaned_text

def train_model():
    """Train personality assessment model"""
    
    print("="*60)
    print("PERSONALITY ASSESSMENT MODEL TRAINING")
    print("="*60)
    
    # Load training data
    print("\n1. Loading training data...")
    X_raw, y = get_training_data()
    print(f"   Loaded {len(X_raw)} training samples")
    
    # Preprocess text
    print("\n2. Preprocessing text...")
    X = [preprocess_text(text) for text in X_raw]
    print("   Text preprocessing complete")
    
    # Convert labels to numpy array
    y = np.array(y)
    
    # Initialize TF-IDF Vectorizer
    print("\n3. Initializing TF-IDF Vectorizer...")
    print("   - max_features: 1000 (top 1000 important words)")
    print("   - min_df: 1 (minimum document frequency)")
    print("   - max_df: 0.8 (ignore words in >80% of documents)")
    print("   - ngram_range: (1,2) (unigrams and bigrams)")
    
    vectorizer = TfidfVectorizer(
        max_features=1000,
        min_df=1,
        max_df=0.8,
        ngram_range=(1, 2),  # Include both single words and two-word phrases
        strip_accents='unicode',
        lowercase=True
    )
    
    # Transform text to TF-IDF features
    print("\n4. Converting text to TF-IDF vectors...")
    X_tfidf = vectorizer.fit_transform(X)
    print(f"   TF-IDF matrix shape: {X_tfidf.shape}")
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Split data (80% train, 20% test)
    print("\n5. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples: {X_test.shape[0]}")
    
    # Train Logistic Regression model (multi-label)
    print("\n6. Training Logistic Regression model...")
    print("   - Multi-label classification (5 personality traits)")
    print("   - Solver: lbfgs (efficient for small datasets)")
    print("   - Max iterations: 1000")
    
    # Use OneVsRestClassifier for multi-label classification
    model = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000,
            solver='lbfgs',
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
    )
    
    model.fit(X_train, y_train)
    print("   Model training complete!")
    
    # Evaluate model
    print("\n7. Evaluating model performance...")
    y_pred = model.predict(X_test)
    
    trait_names = ['Communication', 'Teamwork', 'Leadership', 'Problem-Solving', 'Emotional Stability']
    
    print("\n   Per-Trait Accuracy:")
    for i, trait in enumerate(trait_names):
        trait_accuracy = accuracy_score(y_test[:, i], y_pred[:, i])
        print(f"   - {trait}: {trait_accuracy*100:.1f}%")
    
    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"\n   Overall Accuracy: {overall_accuracy*100:.1f}%")
    
    # Save model and vectorizer
    print("\n8. Saving model and vectorizer...")
    
    model_dir = os.path.dirname(__file__)
    model_path = os.path.join(model_dir, 'model.pkl')
    vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   Model saved to: {model_path}")
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"   Vectorizer saved to: {vectorizer_path}")
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE!")
    print("="*60)
    print("\nThe model is now ready to use in the Flask application.")
    print("It will predict personality traits from candidate responses.")
    
    return model, vectorizer

if __name__ == '__main__':
    train_model()