import streamlit as st
import pickle

# Load the trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Streamlit app title
st.title("Movie Review Sentiment Analysis")
st.write("Enter a movie review and find out if it's positive or negative!")

# Input text from user
user_input = st.text_area("Enter review here:")

# Predict button
if st.button("Predict"):
    if user_input.strip() != "":
        # Transform input and make prediction
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]
        st.success(f"Sentiment Prediction: **{prediction}**")
    else:
        st.warning("Please enter some text to predict!")