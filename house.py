# ==============================================
# 🏡 Real-World House Price Predictor (ML Project)
# Author: Sania Ali
# ==============================================

# ---- Import Required Libraries ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ---- Style Settings ----
sns.set(style="whitegrid", palette="coolwarm", font_scale=1.1)

# ---- Load Dataset ----
df = pd.read_csv("train.csv")

print("✅ Dataset Loaded Successfully!")
print(f"Total Records: {df.shape[0]} | Columns: {df.shape[1]}")
print("\n🔍 First 5 Rows of Data:")
print(df.head())

# ---- Basic Info ----
print("\n📊 Missing Values Check:")
print(df.isnull().sum().sort_values(ascending=False).head(10))

# ---- Keep Relevant Columns ----
data = df[['GrLivArea', 'OverallQual', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt', 'SalePrice']].dropna()

# ---- Visualization ----
plt.figure(figsize=(8,5))
sns.histplot(data['SalePrice'], kde=True, color='teal', bins=30)
plt.title("Distribution of House Prices", fontsize=14, weight='bold')
plt.xlabel("Sale Price ($)")
plt.show()

# ---- Feature Selection ----
X = data[['GrLivArea', 'OverallQual', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']]
y = data['SalePrice']

# ---- Split Data ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---- Scale Features ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- Train Model ----
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ---- Test Prediction ----
y_pred = model.predict(X_test_scaled)

# ---- Evaluate Model ----
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n📈 MODEL PERFORMANCE")
print("-"*45)
print(f"R² Score (Accuracy): {r2*100:.2f}%")
print(f"Mean Squared Error : {mse:.2f}")
print(f"Root Mean Square Error : {rmse:.2f}")
print("-"*45)

# ---- Actual vs Predicted Plot ----
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred, color='purple')
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Actual vs Predicted House Prices", fontsize=14, weight='bold')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
plt.show()

# ---- Feature Importance ----
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

plt.figure(figsize=(10,5))
sns.barplot(x="Coefficient", y="Feature", data=importance, palette="viridis")
plt.title("Feature Importance (Linear Regression Coefficients)", fontsize=14, weight='bold')
plt.show()

# ---- User Input Prediction ----
print("\n🏠 Enter Your House Details for Price Prediction:")

gr_liv = float(input("Above Ground Living Area (sq ft): "))
qual = float(input("Overall Quality (1–10): "))
garage = float(input("Garage Size (Cars): "))
bsmt = float(input("Basement Area (sq ft): "))
bath = float(input("Full Bathrooms: "))
year = float(input("Year Built: "))

# ---- Prepare Input ----
user_input = np.array([[gr_liv, qual, garage, bsmt, bath, year]])
user_input_scaled = scaler.transform(user_input)

# ---- Predict ----
predicted_price = model.predict(user_input_scaled)[0]

print(f"\n💰 Estimated House Price: ${predicted_price:,.2f}")
print("✅ Prediction Complete!")
