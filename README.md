# 🎯 Personality Assessment Virtual HR Assistant

A full-stack web application that uses Machine Learning and Natural Language Processing to assess candidate personality traits based on behavioral interview responses. Built with Flask, MySQL, and scikit-learn.

## 📋 Project Overview

This application allows candidates to complete personality assessments through behavioral questions, and uses ML algorithms to predict key personality traits. HR professionals can then review comprehensive personality profiles to make better hiring decisions.

### Key Features

- **User Authentication**: Secure registration and login system with role-based access (Candidate/HR)
- **Interactive Assessment**: 10 behavioral questions covering key personality dimensions
- **ML-Powered Analysis**: Real-time personality trait prediction using NLP and Logistic Regression
- **Detailed Results**: Comprehensive personality profiles with scores and visualizations
- **HR Dashboard**: Admin view to compare and review all candidate assessments
- **Responsive Design**: Clean, modern UI that works on all devices

### Personality Traits Evaluated

1. **Communication** - Ability to convey ideas clearly and listen effectively
2. **Teamwork** - Capacity to collaborate and work with others
3. **Leadership** - Ability to inspire, guide, and motivate
4. **Problem-Solving** - Analytical thinking and solution-finding
5. **Emotional Stability** - Resilience and emotional management under pressure

---

## 🛠️ Tech Stack

### Backend
- **Python 3.8+**
- **Flask 2.3.3** - Web framework
- **Flask-Login** - User session management
- **Flask-SQLAlchemy** - ORM for database operations
- **Flask-Bcrypt** - Password hashing
- **PyMySQL** - MySQL database connector

### Frontend
- **HTML5** - Structure
- **CSS3** - Styling with modern gradients and animations
- **Vanilla JavaScript** - Client-side interactivity
- **No framework dependencies** - Lightweight and fast

### Machine Learning
- **scikit-learn 1.3.0**
  - **TF-IDF Vectorizer** - Feature extraction from text
  - **Logistic Regression** - Multi-label classification
- **NLTK 3.8.1** - Text preprocessing (tokenization, stopwords)
- **NumPy** - Numerical operations
- **Pandas** - Data manipulation

### Database
- **MySQL 8.0+** - Primary database
- **SQLAlchemy ORM** - Database abstraction layer

---

## 🤖 Machine Learning Approach

### Why TF-IDF?

**TF-IDF (Term Frequency-Inverse Document Frequency)** was chosen for text vectorization because:

1. **Effective for Text**: Converts text to meaningful numerical features
2. **Weights Important Words**: Assigns higher weights to distinctive words
3. **Filters Common Words**: Automatically reduces impact of stopwords
4. **No Large Dataset Required**: Works well with small to medium training sets
5. **Interpretable**: Can see which words influence predictions
6. **Industry Standard**: Widely used in text classification tasks