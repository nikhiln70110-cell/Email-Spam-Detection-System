
import pandas as pd
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    names=["label", "message"],
    encoding="latin-1"
)

# Convert labels
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

# Remove missing values
data.dropna(inplace=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["label"],
    test_size=0.2,
    random_state=42
)

# Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", ComplementNB())
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", accuracy * 100, "%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")
