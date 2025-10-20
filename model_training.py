import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Sample data
X_clean = [
    "I love this product, it's amazing!",
    "Terrible experience, will not buy again.",
    "Absolutely fantastic service.",
    "Worst purchase I've ever made.",
    "Very satisfied with the quality.",
    "Not worth the money.",
    "Great value for the price.",
    "Disappointed and frustrated.",
    "Highly recommend to everyone.",
    "It broke after one use."
]
Y = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Positive, 0 = Negative

# Target categories
target_categories = {0: "Negative", 1: "Positive"}

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Train pipeline
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])
pipeline_lr.fit(X_clean, Y)

# Save model and categories
with open("logistic_model.pkl", "wb") as f:
    pickle.dump(pipeline_lr, f)

with open("target_categories.pkl", "wb") as f:
    pickle.dump(target_categories, f)