import joblib

model = joblib.load("model/cyberbullying_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

text = input("Enter a comment: ")

text_vector = vectorizer.transform([text])

prediction = model.predict(text_vector)

if prediction[0] == 1:
    print("Cyberbullying detected.")
else:
    print("Normal Comment.")