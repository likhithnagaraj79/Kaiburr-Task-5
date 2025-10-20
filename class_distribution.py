import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('complaints.csv')

# Columns to focus on
TARGET_COLUMN = 'Product'
TEXT_COLUMN = 'Consumer complaint narrative'

# Keep 4 selected classes and map them to 0-3
target_categories = {
    'Credit reporting, credit repair services, or other personal consumer reports': 0,
    'Debt collection': 1,
    'Consumer Loan': 2,
    'Mortgage': 3
}

df_filtered = df[df[TARGET_COLUMN].isin(target_categories.keys())].copy()
df_filtered['target_label'] = df_filtered[TARGET_COLUMN].map(target_categories)

# Drop rows with missing complaint text
df_filtered.dropna(subset=[TEXT_COLUMN], inplace=True)

# Show shape and class distribution
print("Shape:", df_filtered.shape)
print(df_filtered['target_label'].value_counts())

# Plot
sns.countplot(x='target_label', data=df_filtered)
plt.title("Class Distribution")
plt.show()
