# 🏠 House Price Prediction using Linear Regression

**Machine Learning Project** | Real Estate Price Estimator

This project predicts the **sale price of a house** based on key features like living area, number of bedrooms, and bathrooms using **Linear Regression**.

---

## 📌 Project Overview

Predicting house prices is a classic **regression problem** in machine learning. This project demonstrates a complete end-to-end ML pipeline — from data preprocessing to building a user-friendly web application.

### Key Features
- Simple and interpretable **Linear Regression** model
- Data cleaning and preprocessing
- Model training and evaluation
- Interactive web interface using **Streamlit**
- Easy to understand and extend

---

## 🎯 Objectives

- Understand how different house features affect price
- Build and evaluate a Linear Regression model
- Deploy the model as an interactive web app
- Provide accurate price predictions for new houses

---

## 📊 Dataset

- **Source**: Kaggle House Prices Dataset ( Ames Housing )
- **Files**: `train.csv` and `test.csv` (inside `data/` folder)
- **Target Variable**: `SalePrice` (in USD)

**Selected Features**:
- `GrLivArea` → Above ground living area (sq ft)
- `BedroomAbvGr` → Number of bedrooms
- `FullBath` → Number of full bathrooms

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/abhaycoderr/House-Price-Prediction.git
cd House-Price-Prediction


Install Dependencies:
pip install -r requirements.txt


Train the Model:
python linear_regression_model.py



Run the Web Application
streamlit run app.py




📈 Model Performance
(Results from training)

Model: Linear Regression
R² Score: ~0.65 – 0.70 (on test set)
Mean Absolute Error (MAE): ~$35,000 – $40,000
Root Mean Squared Error (RMSE): ~$50,000+

Note: Performance can be improved by adding more features (like location, garage area, year built, etc.).