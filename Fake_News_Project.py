# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from scipy.sparse import hstack

print("🚀 Fake News Detection Project Started\n")

# ==============================
# 2. LOAD DATASET
# ==============================
df = pd.read_csv("C:/Users/LENOVO/Downloads/preprocessed_welfake.csv")

# Reduce size (for speed)
df = df.sample(30000, random_state=42)

print("✅ Dataset Loaded")
print("Shape:", df.shape)

# ==============================
# 3. CHECK MISSING VALUES
# ==============================
print("\n🔍 Missing Values:\n")
print(df.isnull().sum())

df.dropna(inplace=True)

# ==============================
# 4. SELECT FEATURES
# ==============================
X_text = df["combined_processed_text"]
y = df["label"]

# ==============================
# 5. TF-IDF
# ==============================
vectorizer = TfidfVectorizer(max_features=3000)
X_text_vec = vectorizer.fit_transform(X_text)

print("\n📊 TF-IDF Shape:", X_text_vec.shape)

# ==============================
# 6. EXTRA FEATURES
# ==============================
extra = df[[
    "sentiment_polarity",
    "punctuation_count",
    "uppercase_ratio",
    "text_len"
]].values

X = hstack([X_text_vec, extra])

print("📊 Final Shape:", X.shape)

# ==============================
# 7. SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Separate for Naive Bayes
X_train_text, X_test_text, y_train_text, y_test_text = train_test_split(
    X_text_vec, y, test_size=0.2, random_state=42
)

# ==============================
# 8. MODELS
# ==============================

# Logistic Regression
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_text, y_train_text)
nb_pred = nb.predict(X_test_text)
nb_acc = accuracy_score(y_test_text, nb_pred)

# Random Forest
rf = RandomForestClassifier(n_estimators=50)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# ==============================
# 9. COMPARISON TABLE
# ==============================
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Naive Bayes", "Random Forest"],
    "Accuracy": [lr_acc, nb_acc, rf_acc]
})

print("\n📊 MODEL COMPARISON TABLE\n")
print(results)

# ==============================
# 10. BAR CHART
# ==============================
plt.figure()
plt.bar(results["Model"], results["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.savefig("accuracy_bar_chart.png")

# ==============================
# 11. HISTOGRAM
# ==============================
plt.figure()
plt.hist([lr_pred, nb_pred, rf_pred], bins=3)
plt.title("Prediction Distribution")
plt.savefig("prediction_histogram.png")

# ==============================
# 12. CONFUSION MATRIX FUNCTION
# ==============================
def plot_cm(cm, title, filename):
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(filename)

# LR
cm_lr = confusion_matrix(y_test, lr_pred)
plot_cm(cm_lr, "Logistic Regression CM", "lr_cm.png")

# NB
cm_nb = confusion_matrix(y_test_text, nb_pred)
plot_cm(cm_nb, "Naive Bayes CM", "nb_cm.png")

# RF
cm_rf = confusion_matrix(y_test, rf_pred)
plot_cm(cm_rf, "Random Forest CM", "rf_cm.png")

# ==============================
# 13. PERFORMANCE (BEST MODEL)
# ==============================
print("\n🎯 Logistic Regression Performance")
print("Accuracy:", lr_acc)

print("\nClassification Report:\n")
print(classification_report(y_test, lr_pred))

print("\nConfusion Matrix:\n")
print(cm_lr)

# ==============================
# 14. TEST INPUT
# ==============================
news = ["Breaking: Government launches new scheme"]

news_vec = vectorizer.transform(news)
extra_input = np.array([[0.5, 5, 0.1, 100]])

final_input = hstack([news_vec, extra_input])

pred = lr.predict(final_input)

print("\n📰 News:", news[0])
print("🔍 Prediction:", "Fake" if pred[0]==0 else "Real")

print("\n🚀 Project Completed Successfully!")
