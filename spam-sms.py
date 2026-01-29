import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading dataset...")

data = pd.read_csv(
    "data/spam-ham.csv",
    sep=",\t",          # comma + tab
    engine="python",
    header=None,
    names=["label", "message"]
)

# Clean
data["label"] = data["label"].astype(str).str.lower().str.strip()
data["message"] = data["message"].astype(str).str.strip()

# Keep only valid rows
data = data[data["label"].isin(["ham", "spam"])]

print("Total messages loaded:", len(data))

# Convert labels
data["label_num"] = data["label"].map({"ham": 0, "spam": 1})

X = data["message"]
y = data["label_num"]

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english", min_df=2)
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save model
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and Vectorizer saved successfully!")
