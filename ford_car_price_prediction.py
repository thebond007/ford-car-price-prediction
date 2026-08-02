# ==========================================
# Ford Car Price Prediction using Linear Regression
# ==========================================

# -----------------------------
# Step 0 : Import Libraries
# -----------------------------

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -----------------------------
# Step 1 : Load Dataset
# -----------------------------

df = pd.read_csv("ford.csv")

# -----------------------------
# Step 2 : Basic Information
# -----------------------------
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
# -----------------------------
# Step 3 : Remove Duplicates
# -----------------------------
print("Duplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates after removing:", df.duplicated().sum())

# -----------------------------
# Step 4 : Data Cleaning
# Remove extra spaces from text columns
# -----------------------------
df["model"] = df["model"].str.strip()
df["transmission"] = df["transmission"].str.strip()
df["fuelType"] = df["fuelType"].str.strip()

# -----------------------------
# Step 5 : Exploratory Data Analysis (EDA)
# -----------------------------

# Distribution of Prices
plt.figure(figsize=(8,5))
sns.histplot(df["price"], bins=30, kde=True)
plt.title("Price Distribution")
plt.show()

# Boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["price"])
plt.title("Price Boxplot")
plt.show()

# Scatter Plot
plt.figure(figsize=(8,5))
plt.scatter(df["mileage"], df["price"])
plt.xlabel("Mileage")
plt.ylabel("Price")
plt.title("Mileage vs Price")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Step 6 : Features & Target
# -----------------------------
X = df.drop("price", axis=1)
y = df["price"]

print(X.head())
print(y.head())

print(X.dtypes)

# -----------------------------
# Step 7 : Check Categorical Columns
# -----------------------------
print("Unique Models:", df["model"].nunique())
print("Unique Transmission:", df["transmission"].nunique())
print("Unique Fuel Types:", df["fuelType"].nunique())

print(df["model"].unique())
print(df["transmission"].unique())
print(df["fuelType"].unique())

# -----------------------------
# Step 8 : One Hot Encoding
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(),
            ["model", "transmission", "fuelType"]
        )
    ],
    remainder="passthrough"
)

X = preprocessor.fit_transform(X)

print(type(X))
print(X.shape)

# -----------------------------
# Step 9 : Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

# -----------------------------
# Step 10 : Create Model
# -----------------------------
model = LinearRegression()

# -----------------------------
# Step 11 : Train Model
# -----------------------------
model.fit(X_train, y_train)

print("Model trained successfully!")

# -----------------------------
# Step 12 : Prediction
# -----------------------------
y_pred = model.predict(X_test)

print("First 10 Predictions")
print(y_pred[:10])

# -----------------------------
# Step 13 : Compare Results
# -----------------------------
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))

# -----------------------------
# Step 14 : Evaluate the Model
# -----------------------------

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Evaluation Metrics
mae = mean_absolute_error (y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evoluation")
print("---------------------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R² Score:", r2)

# -----------------------------
# Step 15 : Visualization
# -----------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")

plt.show()

