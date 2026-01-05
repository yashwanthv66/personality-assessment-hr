import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import numpy as np

os.makedirs('app/ml_model', exist_ok=True)

vectorizer = TfidfVectorizer(max_features=100)
dummy_texts = [
    'I am a good communicator and work well in teams',
    'I solve problems effectively and lead projects',
    'I handle stress well and adapt to changes'
]
vectorizer.fit(dummy_texts)

from sklearn.multiclass import OneVsRestClassifier
model = OneVsRestClassifier(RandomForestClassifier(n_estimators=10, random_state=42))
X_dummy = vectorizer.transform(dummy_texts)
y_dummy = np.random.randint(0, 2, size=(3, 10))
model.fit(X_dummy.toarray(), y_dummy)

with open('app/ml_model/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print('Vectorizer saved')

with open('app/ml_model/model.pkl', 'wb') as f:
    pickle.dump(model, f)
print('Model saved')

print('Done!')
