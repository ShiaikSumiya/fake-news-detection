# ==============================
# Fake News Detection - Model Training
# Run this ONCE to train and save the model
# ==============================

import pandas as pd
import numpy as np
import re
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# CONFIG - Dataset path
# ==============================
# Default: same directory as this script (e.g., c:\Users\shaik\OneDrive\Desktop\fol)
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
FAKE_CSV  = os.path.join(BASE_PATH, 'Fake.csv')
TRUE_CSV  = os.path.join(BASE_PATH, 'True.csv')

# Allow overriding via env vars for alternate dataset location:
FAKE_CSV = os.environ.get('FAKE_CSV_PATH', FAKE_CSV)
TRUE_CSV = os.environ.get('TRUE_CSV_PATH', TRUE_CSV)

if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
    raise FileNotFoundError(
        f"Data files not found. Expected:\n"
        f"  Fake: {FAKE_CSV}\n"
        f"  True: {TRUE_CSV}\n"
        "Place Fake.csv and True.csv in the same folder as FakeNewsDetection.py, "
        "or set environment variables FAKE_CSV_PATH and TRUE_CSV_PATH."
    )

# ==============================
# Load & Prepare Data
# ==============================
print("📂 Loading dataset...")
fake_df = pd.read_csv(FAKE_CSV)
true_df = pd.read_csv(TRUE_CSV)

fake_df['label'] = 1   # Fake
true_df['label'] = 0   # Real

df = pd.concat([fake_df, true_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df = df[['text', 'label']].dropna()

print(f"✅ Dataset loaded: {df.shape[0]} samples")
print(df['label'].value_counts().rename({0: 'Real', 1: 'Fake'}))

# ==============================
# Text Preprocessing
# ==============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\n🔧 Cleaning text...")
df['text'] = df['text'].apply(clean_text)

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training: {len(X_train)} | Test: {len(X_test)}")

# ==============================
# TF-IDF Vectorizer
# ==============================
print("\n📊 Fitting TF-IDF vectorizer...")
tfidf = TfidfVectorizer(stop_words='english', max_df=0.7, max_features=50000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ==============================
# Train Models
# ==============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes":         MultinomialNB(),
    "Random Forest":       RandomForestClassifier(n_estimators=100, n_jobs=-1)
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc    = accuracy_score(y_test, y_pred)
    results[name] = acc
    trained_models[name] = model

    print(f"   Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real','Fake'], yticklabels=['Real','Fake'])
    plt.title(f'Confusion Matrix: {name}')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'confusion_{name.replace(" ","_")}.png', dpi=100)
    plt.close()

# ==============================
# Save Best Model + Vectorizer
# ==============================
best_name  = max(results, key=results.get)
best_model = trained_models[best_name]

print(f"\n🏆 Best model: {best_name} ({results[best_name]:.4f})")

os.makedirs('model', exist_ok=True)
with open('model/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('model/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
with open('model/model_name.txt', 'w') as f:
    f.write(best_name)

print("✅ Model saved to model/best_model.pkl")
print("✅ Vectorizer saved to model/tfidf_vectorizer.pkl")

# ==============================
# Accuracy Comparison Chart
# ==============================
plt.figure(figsize=(8, 5))
colors = ['#4CAF50' if n == best_name else '#90CAF9' for n in results]
bars   = plt.bar(results.keys(), results.values(), color=colors, edgecolor='white', linewidth=1.2)
for bar, acc in zip(bars, results.values()):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.title('Model Accuracy Comparison', fontsize=14)
plt.ylabel('Accuracy'); plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig('model/accuracy_comparison.png', dpi=100)
plt.close()
print("✅ Chart saved to model/accuracy_comparison.png")

print("\n🎉 Training complete! Now run: python app.py")