@'
# Amazon Product Review Sentiment Analysis

An end-to-end Machine Learning and NLP project that analyzes Amazon customer reviews and predicts whether the sentiment is Positive or Negative.

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify customer reviews based on their textual content.

The workflow includes data preprocessing, sentiment labeling, text cleaning, TF-IDF feature extraction, model training, and evaluation.

## Features

- Interactive Streamlit web application
- Positive and Negative sentiment prediction
- Text preprocessing and cleaning
- TF-IDF vectorization
- Logistic Regression classification
- Model evaluation and performance visualization
- Confusion matrix and classification metrics

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib

## Machine Learning Workflow

1. Load the Amazon Fine Food Reviews dataset.
2. Explore and clean the dataset.
3. Create sentiment labels:
   - Ratings 4–5: Positive
   - Ratings 1–2: Negative
   - Rating 3: Excluded
4. Clean and preprocess review text.
5. Convert text into numerical features using TF-IDF.
6. Split the dataset into training and testing sets.
7. Train a Logistic Regression model.
8. Evaluate the model using accuracy, precision, recall, F1-score, and a confusion matrix.
9. Deploy the trained model through a Streamlit interface.

## Project Structure

```text
Amazon/
├── app.py
├── amazon_review_sentiment_model.joblib
├── Amazon_Review_Sentiment_Analysis.ipynb
├── requirements.txt
├── README.md
└── .gitignore