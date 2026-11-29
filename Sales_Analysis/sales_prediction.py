import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Advertising.csv")

# Display first five rows
print("First Five Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)
# Remove unnecessary index column if present
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

print("\nDataset After Cleaning:")
print(df.shape)
# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Average sales
print("\nAverage Sales:")
print(df["Sales"].mean())

# Maximum sales
print("\nMaximum Sales:")
print(df["Sales"].max())

# Minimum sales
print("\nMinimum Sales:")
print(df["Sales"].min())

# Correlation
print("\nCorrelation:")
print(df.corr(numeric_only=True))
# TV Advertising vs Sales

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="TV",
    y="Sales"
)

plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising Spend")
plt.ylabel("Sales")

plt.savefig("graphs/tv_sales.png")

plt.show()
# Correlation Heatmap

plt.figure(figsize=(8, 5))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Advertising and Sales Correlation")

plt.savefig("graphs/correlation_heatmap.png")

plt.show()

# Advertising Platform Comparison

advertising = ["TV", "Radio", "Newspaper"]

for column in advertising:

    plt.figure(figsize=(7, 4))

    sns.regplot(
        data=df,
        x=column,
        y="Sales"
    )

    plt.title(column + " Advertising vs Sales")

    plt.xlabel(column + " Advertising Spend")

    plt.ylabel("Sales")

    plt.tight_layout()

    plt.savefig("graphs/" + column.lower() + "_sales.png")

    plt.show()
    # Machine Learning

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Input features
X = df[["TV", "Radio", "Newspaper"]]

# Target variable
y = df["Sales"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")
# Sales Prediction

y_pred = model.predict(X_test)

result = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nSales Prediction Results:")
print(result.head(10))
# Model Evaluation

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

