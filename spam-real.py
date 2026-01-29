import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def check_sms(text):
    data = vectorizer.transform([text])
    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0].max()

    if prediction == 1:
        return "SPAM", round(prob * 100, 2)
    else:
        return "NOT SPAM", round(prob * 100, 2)
