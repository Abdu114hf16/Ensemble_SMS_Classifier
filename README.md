# SMS Spam Classification — Phase 2: Ensemble Methods

A continuation of the Naive Bayes SMS Spam Classifier, this project applies three ensemble methods to the same dataset and pipeline, then compares their performance against the Naive Bayes baseline.

## Problem Statement

Manually filtering spam SMS messages is slow and inconsistent. In Phase 1, a Multinomial Naive Bayes model was trained to classify SMS messages as spam or ham. In this phase, we explore whether ensemble methods can improve on that baseline.

## Models Compared

| Model | Type |
|---|---|
| Multinomial Naive Bayes | Probabilistic baseline |
| BaggingClassifier | Bootstrap Aggregation |
| RandomForestClassifier | Bagging + Feature Randomness |
| AdaBoostClassifier | Boosting |

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Naive Bayes** | 0.989 | 0.972 | 0.941 | 0.956 |
| **Random Forest** | 0.980 | 1.000 | 0.849 | 0.918 |
| **Bagging** | 0.976 | 0.918 | 0.903 | 0.910 |
| **AdaBoost** | 0.927 | 0.957 | 0.476 | 0.635 |

**Naive Bayes** is the most well-rounded model, leading in Accuracy, Recall, and F1 Score. **Random Forest** achieves perfect Precision (1.000) — every message it flagged as spam was truly spam — but at the cost of missing more spam than Naive Bayes. **AdaBoost** struggled significantly on this sparse text dataset, missing over half of all actual spam messages.

## Dataset

- File: `SMSSpamCollection`
- Source: [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- Two columns: `label` (ham/spam → 0/1) and `sms_message`

## Repository Structure

```
Spam_&_Ensembles.ipynb   — Full pipeline and evaluation notebook
SMSSpamCollection        — Dataset file
README.md                — This file
```

## How To Run

1. Create and activate a Python virtual environment
2. Install dependencies:

```bash
pip install pandas scikit-learn
```

3. Open and run all cells in `Spam_&_Ensembles.ipynb`

## Pipeline

1. Load and label the dataset
2. Split into training/testing sets (75/25, `random_state=1`)
3. Vectorize text using Bag of Words (`CountVectorizer`)
4. Train each model on the training matrix
5. Predict on the test matrix
6. Evaluate using Accuracy, Precision, Recall, and F1 Score

For the full step-by-step implementation, code, and analysis, open `Spam_&_Ensembles.ipynb`.

## Acknowledgement

This project was completed as part of the Udacity Supervised Learning Course, extending the Naive Bayes classifier exercise into a multi-model ensemble comparison.

**Author:** Abdullah Alshammari  
**Email:** abdullah_tecch@gmail.com
