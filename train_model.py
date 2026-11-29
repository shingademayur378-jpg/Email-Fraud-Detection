import pandas as pd

# Load dataset
df = pd.read_csv(
    "dataset/completeSpamAssassin.csv",
    encoding="latin1"
)

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Remove unnecessary column
df = df.loc[:, ~df.columns.str.contains("unnamed")]

# Remove missing values
df = df.dropna(subset=["body", "label"])

# Dataset information
print("Dataset Shape:", df.shape)

print("\nLabel Distribution:")
print(df["label"].value_counts())

print("\nFirst 5 Emails:")
print(df[["body", "label"]].head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Cleaning Completed!")




import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv(
    "dataset/completeSpamAssassin.csv",
    encoding="latin1"
)

# Clean columns
df.columns = df.columns.str.strip().str.lower()

# Remove unwanted column
df = df.loc[:, ~df.columns.str.contains("unnamed")]

# Remove missing values
df = df.dropna(subset=["body", "label"])

# Convert email text to string
df["body"] = df["body"].astype(str)

# Prepare features and labels
X = df["body"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Prediction
y_pred = model.predict(X_test_tfidf)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/email_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")


import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv(
    "dataset/completeSpamAssassin.csv",
    encoding="latin1"
)

# Clean columns
df.columns = df.columns.str.strip().str.lower()

# Remove unwanted column
df = df.loc[:, ~df.columns.str.contains("unnamed")]

# Remove missing values
df = df.dropna(subset=["body", "label"])

# Convert email text to string
df["body"] = df["body"].astype(str)

# Prepare features and labels
X = df["body"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Prediction
y_pred = model.predict(X_test_tfidf)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/email_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel Saved Successfully!")