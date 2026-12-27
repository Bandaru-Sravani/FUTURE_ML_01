import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from collections import Counter
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------
# 1. Load Dataset
# --------------------------------

df = pd.read_csv('customer_support_tickets.csv')

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)


# --------------------------------
# 2. Ticket Categories and Priorities
# --------------------------------

print("\nTicket Categories:")
print(df['Ticket Type'].value_counts())

print("\nTicket Priorities:")
print(df['Ticket Priority'].value_counts())


# --------------------------------
# 3. Text Cleaning
# --------------------------------

def clean_text(text):
    text = text.lower()
    text = text.replace('_', ' ')
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


df['Cleaned Description'] = (
    df['Ticket Description'].apply(clean_text)
)

print("\nCleaned Descriptions:")
print(
    df[['Ticket Description', 'Cleaned Description']].head()
)


# --------------------------------
# 4. Stopword Removal
# --------------------------------

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))


def remove_stopwords(text):
    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return ' '.join(words)


df['Cleaned Description'] = (
    df['Cleaned Description'].apply(remove_stopwords)
)


# --------------------------------
# 5. Remove Extra Words
# --------------------------------

extra_words = {
    'product', 'purchased', 'issue',
    'please', 'assist', 'im', 'ive'
}


def remove_extra_words(text):
    words = text.split()

    words = [
        word for word in words
        if word not in extra_words
    ]

    return ' '.join(words)


df['Cleaned Description'] = (
    df['Cleaned Description'].apply(remove_extra_words)
)


print("\nUpdated Cleaned Descriptions:")
print(
    df[['Ticket Description', 'Cleaned Description']].head(5)
)


# --------------------------------
# 6. Combine Subject and Description
# --------------------------------

df['Combined Text'] = (
    df['Ticket Subject'] + ' ' +
    df['Cleaned Description']
)

print("\nCombined Ticket Text:")
print(
    df[['Ticket Subject', 'Cleaned Description',
        'Combined Text']].head()
)


# --------------------------------
# 7. Category Prediction
# --------------------------------

X = df['Combined Text']
y = df['Ticket Type']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# TF-IDF Vectorization

tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


print("\nTraining Data Shape:")
print(X_train_tfidf.shape)

print("\nTesting Data Shape:")
print(X_test_tfidf.shape)


# --------------------------------
# 8. Naive Bayes Model
# --------------------------------

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nNaive Bayes Category Prediction")
print("Accuracy:", accuracy * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Naive Bayes Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(xticks_rotation=45)

plt.title("Naive Bayes Category Prediction")
plt.tight_layout()

plt.savefig(
    "category_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------
# 9. Logistic Regression Model
# --------------------------------

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_tfidf, y_train)

lr_pred = lr_model.predict(X_test_tfidf)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\nCombined Text Logistic Regression")
print("Accuracy:", lr_accuracy * 100)

print("\nClassification Report:")
print(classification_report(y_test, lr_pred))


# --------------------------------
# Support Vector Machine Model
# --------------------------------

svm_model = LinearSVC()

svm_model.fit(X_train_tfidf, y_train)

svm_pred = svm_model.predict(X_test_tfidf)

svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nSupport Vector Machine Accuracy:")
print(svm_accuracy * 100)

print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred))


# --------------------------------
# Improved TF-IDF with Unigrams and Bigrams
# --------------------------------

tfidf_improved = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)

X_train_improved = tfidf_improved.fit_transform(X_train)
X_test_improved = tfidf_improved.transform(X_test)


# Improved Linear SVM

svm_improved = LinearSVC(class_weight='balanced')

svm_improved.fit(X_train_improved, y_train)

improved_pred = svm_improved.predict(X_test_improved)

improved_accuracy = accuracy_score(y_test, improved_pred)

print("\nImproved SVM Category Prediction")
print("Accuracy:", improved_accuracy * 100)

print("\nImproved SVM Classification Report:")
print(classification_report(y_test, improved_pred))


# --------------------------------
# 10. Subject Only Model Comparison
# --------------------------------

X_subject = df['Ticket Subject']
y_category = df['Ticket Type']


X_train_sub, X_test_sub, y_train_sub, y_test_sub = train_test_split(
    X_subject,
    y_category,
    test_size=0.2,
    random_state=42,
    stratify=y_category
)


tfidf_subject = TfidfVectorizer()

X_train_subject = tfidf_subject.fit_transform(X_train_sub)
X_test_subject = tfidf_subject.transform(X_test_sub)


# Subject Only Naive Bayes

model_subject = MultinomialNB()

model_subject.fit(X_train_subject, y_train_sub)

subject_pred = model_subject.predict(X_test_subject)

print("\nSubject Only Naive Bayes Accuracy:")
print(accuracy_score(y_test_sub, subject_pred) * 100)


# Subject Only Logistic Regression

subject_lr_model = LogisticRegression(max_iter=1000)

subject_lr_model.fit(X_train_subject, y_train_sub)

subject_lr_pred = subject_lr_model.predict(X_test_subject)

print("\nSubject Only Logistic Regression Accuracy:")
print(accuracy_score(y_test_sub, subject_lr_pred) * 100)


# --------------------------------
# 11. Category and Priority Relationship
# --------------------------------

print("\nTicket Subject and Category Relationship:")

print(pd.crosstab(
    df['Ticket Subject'],
    df['Ticket Type']
))


print("\nTicket Category and Priority Relationship:")

print(pd.crosstab(
    df['Ticket Type'],
    df['Ticket Priority']
))


# --------------------------------
# 12. Ticket Priority Prediction
# --------------------------------

X_priority = df['Combined Text']
y_priority = df['Ticket Priority']


X_train_pri, X_test_pri, y_train_pri, y_test_pri = train_test_split(
    X_priority,
    y_priority,
    test_size=0.2,
    random_state=42,
    stratify=y_priority
)


tfidf_pri = TfidfVectorizer(max_features=5000)

X_train_pri_tfidf = tfidf_pri.fit_transform(X_train_pri)

X_test_pri_tfidf = tfidf_pri.transform(X_test_pri)


priority_model = LogisticRegression(max_iter=1000)

priority_model.fit(X_train_pri_tfidf, y_train_pri)

priority_pred = priority_model.predict(X_test_pri_tfidf)


print("\nTicket Priority Prediction")

print(
    "Accuracy:",
    accuracy_score(y_test_pri, priority_pred) * 100
)

print("\nPriority Classification Report:")

print(
    classification_report(y_test_pri, priority_pred)
)


# Priority Prediction Confusion Matrix

cm_pri = confusion_matrix(y_test_pri, priority_pred)

display_pri = ConfusionMatrixDisplay(
    confusion_matrix=cm_pri,
    display_labels=priority_model.classes_
)

display_pri.plot(xticks_rotation=45)

plt.title("Ticket Priority Prediction")

plt.tight_layout()

plt.savefig(
    "priority_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------
# 13. Subject and Priority Relationship
# --------------------------------

print("\nTicket Subject and Priority Relationship:")

print(pd.crosstab(
    df['Ticket Subject'],
    df['Ticket Priority']
))


# --------------------------------
# 14. Duplicate Ticket Descriptions
# --------------------------------

print("\nDuplicate Ticket Descriptions:")

print(df['Ticket Description'].duplicated().sum())


duplicate_data = df[
    df.duplicated(
        subset='Ticket Description',
        keep=False
    )
]


# Different Categories

category_conflicts = duplicate_data.groupby(
    'Ticket Description'
)['Ticket Type'].nunique()


print("\nDescriptions with Different Categories:")
print((category_conflicts > 1).sum())


# Different Priorities

priority_conflicts = duplicate_data.groupby(
    'Ticket Description'
)['Ticket Priority'].nunique()


print("\nDescriptions with Different Priorities:")
print((priority_conflicts > 1).sum())


# --------------------------------
# 15. Examples of Conflicting Categories
# --------------------------------

print("\nExamples of Duplicate Descriptions with Different Categories:")

conflicting_categories = category_conflicts[
    category_conflicts > 1
].index


print(
    df[df['Ticket Description'].isin(conflicting_categories)][
        ['Ticket Description', 'Ticket Type']
    ].head(10).to_string(index=False)
)


# --------------------------------
# 16. Examples of Conflicting Priorities
# --------------------------------

print("\nExamples of Duplicate Descriptions with Different Priorities:")

conflicting_priorities = priority_conflicts[
    priority_conflicts > 1
].index


print(
    df[df['Ticket Description'].isin(conflicting_priorities)][
        ['Ticket Description', 'Ticket Priority']
    ].head(10).to_string(index=False)
)


# --------------------------------
# 17. Check Cleaned Ticket Descriptions
# --------------------------------

print("\nChecking Cleaned Ticket Descriptions:")

print(
    df[['Ticket Description',
        'Cleaned Description',
        'Ticket Type',
        'Ticket Priority']]
    .head(10)
    .to_string(index=False)
)


# --------------------------------
# 18. Most Common Words
# --------------------------------

all_words = ' '.join(
    df['Cleaned Description']
).split()


word_counts = Counter(all_words)

print("\nMost Common Words:")
print(word_counts.most_common(20))


# --------------------------------
# 19. Check Empty Descriptions
# --------------------------------

empty_count = (
    df['Cleaned Description'].str.strip() == ''
).sum()


print("\nEmpty Cleaned Descriptions:")
print("Empty descriptions:", empty_count)

print("Total descriptions:", len(df))


# --------------------------------
# 20. Total and Unique Words
# --------------------------------

unique_words = set(all_words)

print("\nTotal Words:", len(all_words))

print("Unique Words:", len(unique_words))


# --------------------------------
# 21. Duplicate Description Analysis
# --------------------------------

print("\nChecking Duplicate Descriptions:")

duplicate_rows = df[
    df.duplicated(
        subset='Ticket Description',
        keep=False
    )
]


print("Total Duplicate Rows:", len(duplicate_rows))


print("\nDuplicate Description Sample:")

print(
    duplicate_rows[
        ['Ticket Description',
         'Ticket Type',
         'Ticket Priority']
    ].head(10).to_string(index=False)
)


# --------------------------------
# 22. Consistent Duplicate Groups
# --------------------------------

duplicate_groups = duplicate_data.groupby(
    'Ticket Description'
).agg({
    'Ticket Type': 'nunique',
    'Ticket Priority': 'nunique'
})


consistent_duplicates = duplicate_groups[
    (duplicate_groups['Ticket Type'] == 1) &
    (duplicate_groups['Ticket Priority'] == 1)
]


print("\nConsistent Duplicate Description Groups:")

print(len(consistent_duplicates))


# --------------------------------
# 23. Project Completion
# --------------------------------

print("\nTask 2 Execution Completed Successfully!")

print("\nGenerated Files:")
print("1. category_confusion_matrix.png")
print("2. priority_confusion_matrix.png")
