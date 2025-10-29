# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
# Sample dataset (Area vs Price)
data = {
    'Area': [1000, 1500, 2000, 2500, 3000, 3500, 4000],
    'Price': [100, 150, 200, 250, 280, 310, 330]
}
df = pd.DataFrame(data)
# Features and Target
X = df[['Area']]
y = df['Price']
# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- Linear Regression ---
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred_linear = lin_reg.predict(X_test)
# --- Ridge Regression ---
ridge_reg = Ridge(alpha=1.0)
ridge_reg.fit(X_train, y_train)
y_pred_ridge = ridge_reg.predict(X_test)
# --- Polynomial Regression ---
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_poly, y, test_size=0.3, random_state=42)
poly_reg = LinearRegression()
poly_reg.fit(X_train_p, y_train_p)
y_pred_poly = poly_reg.predict(X_test_p)
# --- Model Evaluation ---
print("Linear Regression R²:", r2_score(y_test, y_pred_linear))
print("Ridge Regression R²:", r2_score(y_test, y_pred_ridge))
print("Polynomial Regression R²:", r2_score(y_test_p, y_pred_poly))
print("Linear Regression MSE:", mean_squared_error(y_test, y_pred_linear))
print("Ridge Regression MSE:", mean_squared_error(y_test, y_pred_ridge))
print("Polynomial Regression MSE:", mean_squared_error(y_test_p, y_pred_poly))
# --- Visualization ---
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, lin_reg.predict(X), color='red', label='Linear Regression')
plt.plot(X, ridge_reg.predict(X), color='green', label='Ridge Regression')
# Polynomial curve
X_sorted = np.sort(X.values, axis=0)
plt.plot(X_sorted, poly_reg.predict(poly.transform(X_sorted)), color='orange', label='Polynomial Regression')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price (in Lakhs)')
plt.title('House Price Prediction using Regression Models')
plt.legend()
plt.show()
