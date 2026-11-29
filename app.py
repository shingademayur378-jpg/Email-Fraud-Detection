import streamlit as st
import joblib
import os

# Get project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model file paths
model_path = os.path.join(BASE_DIR, "model", "email_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl")

# Load trained model
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# Application title
st.title("Email Fraud Detection System")

st.write("Check whether an email is Spam or Genuine.")

# Email input
email = st.text_area("Enter Email Message")

# Check email button
if st.button("Check Email"):

    if email.strip():

        data = vectorizer.transform([email])

        result = model.predict(data)[0]

        if result == 1:
            st.error("Spam / Fraud Email")
        else:
            st.success("Genuine Email")

    else:
        st.warning("Please enter an email")