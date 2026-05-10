"""
Cyberbullying Detection Model Training Script

This script preprocesses text data, trains a Naive Bayes classifier,
and saves the trained model and vectorizer for inference.
"""

import re
import joblib
import pandas as pd
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

# Load first dataset (toxic comments)
data1 = pd.read_csv("dataset/train.csv")
data1 = data1[['comment_text', 'toxic']]
data1.columns = ['text', 'label']

# Load second dataset (labeled tweets)
data2 = pd.read_csv("dataset/labeled_data.csv")
data2 = data2[['tweet', 'class']]

# Convert class labels: 2 -> 0 (non-cyberbullying), others -> 1 (cyberbullying)
data2['class'] = data2['class'].apply(lambda x: 0 if x == 2 else 1)
data2.columns = ['text', 'label']

# Combine both datasets
data = pd.concat([data1, data2], ignore_index=True)
print(f"Total rows: {len(data)}")

# Load English stopwords for text cleaning
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean and preprocess text data.

    Steps:
    - Convert to lowercase
    - Expand common contractions
    - Remove URLs
    - Remove non-alphabetic characters
    - Remove stopwords

    Args:
        text: Input text string

    Returns:
        Cleaned text string
    """
    text = str(text).lower()
    text = text.replace("you're", "you are")
    text = text.replace("youre", "you are")
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


# Apply text cleaning
data['text'] = data['text'].apply(clean_text)

# ============================================================================
# DATA SPLITTING
# ============================================================================

X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================================
# FEATURE EXTRACTION AND MODEL TRAINING
# ============================================================================

# Initialize TF-IDF vectorizer with unigrams and bigrams
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))

# Fit vectorizer on training data and transform both sets
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)
print("Model trained successfully!")

# ============================================================================
# MODEL EVALUATION
# ============================================================================

# Generate predictions on test set
y_pred = model.predict(X_test)

# Calculate and display accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

# Display detailed classification metrics
print(classification_report(y_test, y_pred))

# ============================================================================
# MODEL PERSISTENCE
# ============================================================================

# Save trained model and vectorizer for later use
joblib.dump(model, "model/cyberbullying_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")
print("Model saved successfully!")