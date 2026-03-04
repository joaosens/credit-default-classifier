# Credit Risk Default Prediction

## Overview

This project predicts the probability of loan default using structured financial data.
The objective is to support credit approval decisions by ranking applicants according to risk.

The focus of this project was not only model training, but also feature engineering, validation strategy, and deployment using a reproducible pipeline.


---

## Data

![data](HomeCreditRisk/assets/data.PNG)

Main dataset:

application_train.csv


Auxiliary datasets used for feature enrichment:

bureau.csv

previous_application.csv

installments_payments.csv


Since auxiliary datasets contain multiple rows per client, customer-level aggregations were applied before merging.


---

## Feature Engineering

The goal was to incorporate behavioral and exposure-based signals.

Examples of engineered features:

Previous application count

Refusal ratio

Average installment delay

Late payment frequency

Total credit exposure

Active credit ratio

Overdue indicators


All external datasets were grouped by SK_ID_CURR and merged into the main dataset.


---

## Modeling

### Baseline

Logistic Regression was used as a linear baseline.

![ROCCurveLogistic](HomeCreditRisk/assets/ROCCurveLogistic.png)

### Final Model

HistGradientBoostingClassifier was selected due to improved ranking performance (ROC-AUC).

![ROCCurveHGB](HomeCreditRisk/assets/ROCCurveHGB.png)
![ROCModels](HomeCreditRisk/assets/ROCModels.PNG)

The performance improvement over the linear baseline was modest (~1%), but consistent across validation folds. Even small improvements in ranking performance can lead to significant financial impact at scale.

![FeaturesImportance](HomeCreditRisk/assets/FeaturesImportance.png)

---

## Validation

Stratified K-Fold cross-validation

Metric: ROC-AUC


The model showed low variance across folds, suggesting stable generalization and no strong overfitting behavior.


---

## Decision Threshold

Instead of using a fixed 0.5 cutoff, a cost-sensitive threshold was considered.

The operating threshold can be adjusted depending on:

Cost of default

Expected profit from approved loans


This allows the model to be adapted to different business policies.


---

## Deployment

The trained pipeline is serialized using joblib.

The project includes:

Modular feature engineering

Training script

Prediction script

REST API built with FastAPI

Docker container for reproducibility


### Run locally:

`docker build -t credit-risk-model .`
`docker run -p 8000:8000 credit-risk-model`

### API documentation:

http://localhost:8000/docs


---

### Tech Stack

Python

Pandas

Scikit-learn

FastAPI

Docker
