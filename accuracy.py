from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Sample data (replace this with your actual dataset)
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

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X_clean, Y, test_size=0.2, stratify=Y, random_state=42
)

# Logistic Regression pipeline
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

# Random Forest pipeline
pipeline_rf = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train models
pipeline_lr.fit(X_train, Y_train)
pipeline_rf.fit(X_train, Y_train)

# Predict
lr_pred = pipeline_lr.predict(X_test)
rf_pred = pipeline_rf.predict(X_test)

# Accuracy
print("Logistic Regression Accuracy:", accuracy_score(Y_test, lr_pred))
print("Random Forest Accuracy:", accuracy_score(Y_test, rf_pred))

# Detailed classification reports
print("\nLogistic Regression Classification Report:")
print(classification_report(Y_test, lr_pred))

print("\nRandom Forest Classification Report:")
print(classification_report(Y_test, rf_pred))