from fastapi import FastAPI
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = [
    "win free money now",
    "claim your free prize",
    "free offer click now",
    "are we meeting today",
    "please send me the report",
    "see you at lunch"
]
labels = ["spam"] * 3 + ["normal"] * 3

vectorizer = CountVectorizer()
model = MultinomialNB()
model.fit(vectorizer.fit_transform(messages), labels)

app = FastAPI()

@app.get("/check")
def check(text: str):
    result = model.predict(vectorizer.transform([text]))[0]
    return {"result": str(result)}
