import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load the CSV files
true_news = pd.read_csv(r"E:\FakeNewsDetector\dataset\True.csv")
fake_news = pd.read_csv(r"E:\FakeNewsDetector\dataset\Fake.csv")

# Add labels: 0 = Real, 1 = Fake
true_news['label'] = 0
fake_news['label'] = 1

# Combine both datasets
df = pd.concat([true_news, fake_news], ignore_index=True)

# Make sure we have 'text' column
# If your CSV has 'title' or 'text', adjust this
if 'text' in df.columns:
    X = df['text']
elif 'title' in df.columns:
    X = df['title']
else:
    raise Exception("CSV must have 'text' or 'title' column")

y = df['label']

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vectorized = vectorizer.fit_transform(X)

# Train the model
model = LogisticRegression()
model.fit(X_vectorized, y)

# Save the model and vectorizer
joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("✅ Model trained and saved successfully")