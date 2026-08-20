import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

# 1. Thoda Bada Dummy Dataset Create Karna
data = {
    'text': [
        "Win a free iPhone now! Click the link.",
        "Hey, are we still on for the project meeting today?",
        "URGENT: Your bank account is locked. Update info here.",
        "Can you send me the lecture notes from yesterday?",
        "Congratulations! You have been selected for a $1000 prize.",
        "Let's grab lunch at the cafeteria later.",
        "Cheap loans and fast cash! Apply immediately!",
        "Please review the attached document before the call.",
        "Exclusive offer just for you! Buy one get one free.",
        "Are you coming to the family dinner tonight?",
        "Claim your lottery winnings by calling this number.",
        "Don't forget to submit your assignment by 11 PM."
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham']
}

df = pd.DataFrame(data)

# 2. Split with 'stratify' to ensure both classes are in test set
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], 
    df['label'], 
    test_size=0.33, 
    random_state=42, 
    stratify=df['label'] # Yeh ensure karega ke spam/ham balance rahe
)

# 3. Pipelines Define Karna
pipelines = {
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", MultinomialNB())
    ]),
    "SVM": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", SVC(kernel="linear"))
    ])
}

# 4. Models ko Train aur Evaluate Karna
print("=== Spam Classifier Evaluation ===\n")
for name, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    
    print(f"--- Model: {name} ---")
    print(classification_report(y_test, predictions, zero_division=0))
    print("-" * 30)