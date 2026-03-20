import pandas as pd
import re
from nltk.corpus import stopwords
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data.csv")

print(df.columns)
print(df.head())

# Use only 5000 rows (faster)
df = df.sample(5000)

# Convert labels
df['label'] = df['label'].map({0: 'negative', 1: 'positive'})

# Load stopwords ONCE
stop_words = set(stopwords.words('english'))

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]  # ✅ FIXED
    return " ".join(words)

# Clean text
df['cleaned'] = df['text'].apply(clean_text)

# Features and labels
X = df['cleaned']
y = df['label']

# Convert text to numbers
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# After training your model and vectorizer
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(model, open("model.pkl", "wb"))

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# User input
while True:
    text = input("Enter review: ")
    vec = vectorizer.transform([text])
    print("Prediction:", model.predict(vec))