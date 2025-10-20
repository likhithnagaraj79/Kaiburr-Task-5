import re
import pickle

# Load model and categories
with open("logistic_model.pkl", "rb") as f:
    pipeline_lr = pickle.load(f)

with open("target_categories.pkl", "rb") as f:
    target_categories = pickle.load(f)

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Sample input
sample_text = ["This company reported false credit information and it's affecting my credit score."]
clean_text = preprocess_text(sample_text[0])
prediction = pipeline_lr.predict([clean_text])[0]

predicted_category = target_categories[prediction]
print("Predicted Category:", predicted_category)