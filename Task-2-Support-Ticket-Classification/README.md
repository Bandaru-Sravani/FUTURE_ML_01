# Task 2: Support Ticket Classification and Prioritization

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to classify customer support tickets into different categories and predict their priority levels.

## Dataset
Customer Support Ticket Dataset (`customer_support_tickets.csv`).

## Technologies Used
- Python
- Pandas
- NLTK
- Scikit-learn
- Matplotlib

## Data Preprocessing
- Converted text to lowercase.
- Removed special characters.
- Removed English stopwords.
- Combined ticket subject and description.
- Applied TF-IDF vectorization.

## Machine Learning Models
- Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier (SVM)

## Results
- Best Ticket Category Classification Accuracy: 20.19%
- Ticket Priority Prediction Accuracy: 24.85%

The models have limited predictive performance on this dataset. Further improvements in data quality and feature engineering are needed.

## Project Files
- main.py
- customer_support_tickets.csv
- category_confusion_matrix.png
- priority_confusion_matrix.png

## Conclusion
This project demonstrates text preprocessing, feature extraction, machine learning model training, and evaluation for customer support ticket classification and prioritization.

### Dataset Availability

The dataset is not included in this repository. Users must download the dataset separately and place the anonymized CSV file in the project folder before running the Python program.
