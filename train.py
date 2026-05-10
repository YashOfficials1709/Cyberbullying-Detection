import pandas as pd
import re
import joblib

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


data1 = pd.read_csv("dataset/train.csv")

data1 = data1[['comment_text', 'toxic']]

data1.columns = ['text', 'label']

data2 = pd.read_csv("dataset/labeled_data.csv")

data2 = data2[['tweet', 'class']]



data2['class'] = data2['class'].apply(
    lambda x: 0 if x == 2 else 1
)

data2.columns = ['text', 'label']


data = pd.concat([data1, data2], ignore_index=True)

print("Total rows:", len(data))

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    text = text.replace("you're", "you are")
    text = text.replace("youre", "you are")

    text = re.sub(r'http\\S+', '', text)

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

data['text'] = data['text'].apply(clean_text)


X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X_train = vectorizer.fit_transform(X_train)

X_test = vectorizer.transform(X_test)



model = MultinomialNB()

model.fit(X_train, y_train)

print("Model trained successfully!")

y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print(classification_report(y_test, y_pred))


joblib.dump(model, "model/cyberbullying_model.pkl")

joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model saved successfully!")