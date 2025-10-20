import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Sample data (replace with your actual data)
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
target_categories = {0: "Negative", 1: "Positive"}

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X_clean, Y, test_size=0.2, stratify=Y, random_state=42
)

# Pipelines
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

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

# Reports
print("Logistic Regression Report:")
print(classification_report(Y_test, lr_pred, target_names=target_categories.values()))

print("Random Forest Report:")
print(classification_report(Y_test, rf_pred, target_names=target_categories.values()))

# Choose best model
best_pred = lr_pred if accuracy_score(Y_test, lr_pred) > accuracy_score(Y_test, rf_pred) else rf_pred
best_model = "LR" if accuracy_score(Y_test, lr_pred) > accuracy_score(Y_test, rf_pred) else "RF"

# Confusion Matrix
cm = confusion_matrix(Y_test, best_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_categories.values(),
            yticklabels=target_categories.values())
plt.title(f"Confusion Matrix ({best_model})")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()