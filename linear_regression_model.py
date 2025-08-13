
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib # Required for saving/loading the model




print("--- Starting Data Loading ---")
try:
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    print("Data loaded successfully from 'data/train.csv' and 'data/test.csv'.")
except FileNotFoundError:
    print("Error: Data files not found.")
    print("Please ensure 'train.csv' and 'test.csv' are in the 'data' folder")
    print("inside your main project directory.")
    import sys
    sys.exit(1)

# print("\n--- Training Data (First 5 Rows) ---")
# print(train_df.head())
# print("\n--- Training Data Shape ---")
# print(f"Rows: {train_df.shape[0]}, Columns: {train_df.shape[1]}")
# print("\n--- Test Data (First 5 Rows) ---")
# print(test_df.head())
# print("\n--- Test Data Shape ---")
# print(f"Rows: {test_df.shape[0]}, Columns: {test_df.shape[1]}")

print("\n" + "="*70 + "\n")




print("--- Feature Selection & Data Preprocessing ---")

features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

X = train_df[features]
y = train_df[target]

print("\n--- Missing values in selected features (X) and target (y) before cleaning ---")
print(X.isnull().sum())
print(y.isnull().sum())

initial_rows = X.shape[0]
data_for_model = pd.concat([X, y], axis=1).dropna()
X_cleaned = data_for_model[features]
y_cleaned = data_for_model[target]
rows_after_cleaning = X_cleaned.shape[0]

if initial_rows > rows_after_cleaning:
    print(f"\nDropped {initial_rows - rows_after_cleaning} rows due to missing values in selected features/target.")
else:
    print("\nNo missing values found in selected features/target, or none dropped after check.")

print(f"Cleaned data shape for model training: X={X_cleaned.shape}, y={y_cleaned.shape}")

# Visualizations (optional for script, but kept for completeness if you run interactively)
# plt.figure(figsize=(15, 5))
# plt.subplot(1, 3, 1)
# sns.scatterplot(x='GrLivArea', y='SalePrice', data=data_for_model)
# plt.title('SalePrice vs. GrLivArea')
# plt.xlabel('GrLivArea (Square Footage)')
# plt.ylabel('SalePrice')
# plt.grid(True, linestyle='--', alpha=0.6)
# plt.subplot(1, 3, 2)
# sns.boxplot(x='BedroomAbvGr', y='SalePrice', data=data_for_model)
# plt.title('SalePrice vs. Bedrooms')
# plt.xlabel('Number of Bedrooms')
# plt.ylabel('SalePrice')
# plt.grid(True, linestyle='--', alpha=0.6)
# plt.subplot(1, 3, 3)
# sns.boxplot(x='FullBath', y='SalePrice', data=data_for_model)
# plt.title('SalePrice vs. Full Bathrooms')
# plt.xlabel('Number of Full Bathrooms')
# plt.ylabel('SalePrice')
# plt.grid(True, linestyle='--', alpha=0.6)
# plt.tight_layout()
# plt.show() # Uncomment to display plots when running the script

print("\n" + "="*70 + "\n")




print("--- Data Splitting ---")
X_train, X_test, y_train, y_test = train_test_split(X_cleaned, y_cleaned, test_size=0.2, random_state=42)
print(f"Training set size: {len(X_train)} samples for features, {len(y_train)} for target.")
print(f"Testing set size: {len(X_test)} samples for features, {len(y_test)} for target.")
print("\n" + "="*70 + "\n")




print("--- Model Training ---")
model = LinearRegression()
model.fit(X_train, y_train)
print("Linear Regression model trained successfully!")

print(f"\nModel Coefficients (Weights for features):")
for feature, coef in zip(features, model.coef_):
    print(f"  {feature}: {coef:,.2f}")
print(f"\nModel Intercept: ${model.intercept_:,.2f}")



model_filename = 'linear_regression_model.pkl'
joblib.dump(model, model_filename) # Saves the 'model' object to a file
print(f"\nTrained model saved to {model_filename}")

print("\n" + "="*70 + "\n")


print("--- Model Evaluation ---")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Mean Squared Error (MSE): ${mse:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (R2): {r2:.4f}")



print("\n" + "="*70 + "\n")




print("--- Making New Predictions (Example) ---")

new_house_features_1 = pd.DataFrame([[2000, 3, 2]], columns=features)
predicted_price_1 = model.predict(new_house_features_1)[0]
print(f"Predicted price for Example House 1 (2000 sq ft, 3 Bed, 2 Bath): ${predicted_price_1:,.2f}")

print("\n--- Model Training Script Finished ---")