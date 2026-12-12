import pandas as pd

#step 1: Load dataset
df = pd.read_csv("Sample - Superstore.csv", encoding="cp1252")

# Display first 5 rows
print(df.head())

# Display dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Display total sales
print("Total Sales:", df["Sales"].sum())

#step 2: convert dates
# Convert Order Date into datetime format
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Convert Ship Date into datetime format
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

# Check date data types
print(df[["Order Date", "Ship Date"]].dtypes)

#Step 3 :Extract year and month
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month

# Display updated dataset
print(df[["Order Date", "Year", "Month", "Sales"]].head())

# Group sales based on year and month
monthly_sales = df.groupby(["Year", "Month"])["Sales"].sum()

# Display monthly sales
print("\nMonthly Sales:")
print(monthly_sales)

# Step 4: Sales Graph Visualization
import matplotlib.pyplot as plt

# Create line graph
monthly_sales.plot(kind="line", figsize=(12, 5))

# Add graph title
plt.title("Monthly Sales Analysis")

# Add labels
plt.xlabel("Year and Month")
plt.ylabel("Total Sales")

# Display grid
plt.grid(True)

# Display graph
plt.show()

# STEP 5: Prepare Data for Machine Learning

# Convert monthly sales into DataFrame
sales_data = monthly_sales.reset_index()

# Create date column
sales_data["Date"] = pd.to_datetime(
    sales_data["Year"].astype(str) + "-" +
    sales_data["Month"].astype(str) + "-01"
)

# Sort data by date
sales_data = sales_data.sort_values("Date")

# Create time feature
sales_data["Time"] = range(len(sales_data))

# Display prepared data
print("\nPrepared Sales Data:")
print(sales_data.head())

print("\nTotal Monthly Records:", len(sales_data))

# STEP 6: Linear Regression Model

from sklearn.linear_model import LinearRegression

# Input feature
X = sales_data[["Time"]]

# Target variable
y = sales_data["Sales"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict sales
sales_data["Predicted Sales"] = model.predict(X)

# Display results
print("\nActual vs Predicted Sales:")
print(sales_data[["Date", "Sales", "Predicted Sales"]].head())

print("\nModel Training Completed Successfully!")

# STEP 7: Evaluate Model Performance

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Calculate errors
mae = mean_absolute_error(y, sales_data["Predicted Sales"])

mse = mean_squared_error(y, sales_data["Predicted Sales"])

rmse = np.sqrt(mse)

print("\nModel Evaluation Results:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)

# STEP 8: Actual vs Predicted Sales Graph

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.plot(sales_data["Date"], sales_data["Sales"],
         label="Actual Sales", marker="o")

plt.plot(sales_data["Date"], sales_data["Predicted Sales"],
         label="Predicted Sales", marker="o")

plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Date")
plt.ylabel("Sales ($)")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 9: Future Sales Forecasting

# Create future 6 months data
future_data = pd.DataFrame({
    "Time": range(len(sales_data), len(sales_data) + 6)
})

# Generate future dates
future_data["Date"] = pd.date_range(
    start=sales_data["Date"].max() + pd.DateOffset(months=1),
    periods=6,
    freq="MS"
)

# Predict future sales
future_data["Predicted Sales"] = model.predict(
    future_data[["Time"]]
)

# Display future predictions
print("\nFuture Sales Forecast:")
print(future_data[["Date", "Predicted Sales"]])

# STEP 10: Future Sales Forecast Graph

plt.figure(figsize=(12, 6))

# Historical actual sales
plt.plot(
    sales_data["Date"],
    sales_data["Sales"],
    label="Historical Sales",
    marker="o"
)

# Future predicted sales
plt.plot(
    [sales_data["Date"].iloc[-1]] + future_data["Date"].tolist(),
    [sales_data["Sales"].iloc[-1]] + future_data["Predicted Sales"].tolist(),
    label="Future Forecast",
    marker="o",
    linestyle="--"
)

plt.title("Future Sales Forecast - Next 6 Months")
plt.xlabel("Date")
plt.ylabel("Sales ($)")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 11: Training and Testing the Model

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Split data based on time
train_data = sales_data.iloc[:36]
test_data = sales_data.iloc[36:]

# Training features and target
X_train = train_data[["Time"]]
y_train = train_data["Sales"]

# Testing features and target
X_test = test_data[["Time"]]
y_test = test_data["Sales"]

# Create a new model
improved_model = LinearRegression()

# Train the model
improved_model.fit(X_train, y_train)

# Predict test data
test_predictions = improved_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)

print("\nTraining Records:", len(train_data))
print("Testing Records:", len(test_data))

print("\nTesting Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

print("\nActual vs Test Predictions:")
print(pd.DataFrame({
    "Date": test_data["Date"].values,
    "Actual Sales": y_test.values,
    "Predicted Sales": test_predictions
}))

# STEP 12: Testing Data Visualization

plt.figure(figsize=(12, 6))

plt.plot(
    test_data["Date"],
    y_test,
    label="Actual Sales",
    marker="o"
)

plt.plot(
    test_data["Date"],
    test_predictions,
    label="Predicted Sales",
    marker="o"
)

plt.title("Actual vs Predicted Sales - Testing Data")
plt.xlabel("Date")
plt.ylabel("Sales ($)")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 13: Improved Model with Monthly Seasonality

# Convert Month into separate numerical features
X = pd.get_dummies(
    sales_data[["Time", "Month"]],
    columns=["Month"],
    drop_first=True
)

y = sales_data["Sales"]

# Split data: first 36 months for training, last 12 for testing
X_train = X.iloc[:36]
X_test = X.iloc[36:]

y_train = y.iloc[:36]
y_test = y.iloc[36:]

# Create and train improved model
seasonal_model = LinearRegression()
seasonal_model.fit(X_train, y_train)

# Predict testing data
seasonal_predictions = seasonal_model.predict(X_test)

# Evaluate improved model
mae = mean_absolute_error(y_test, seasonal_predictions)
rmse = np.sqrt(mean_squared_error(y_test, seasonal_predictions))

print("\nImproved Model Results:")
print("MAE:", mae)
print("RMSE:", rmse)

print("\nActual vs Improved Predictions:")
print(pd.DataFrame({
    "Date": test_data["Date"].values,
    "Actual Sales": y_test.values,
    "Predicted Sales": seasonal_predictions
}))

# STEP 14: Improved Model Visualization

plt.figure(figsize=(12, 6))

plt.plot(
    test_data["Date"],
    y_test,
    label="Actual Sales",
    marker="o"
)

plt.plot(
    test_data["Date"],
    seasonal_predictions,
    label="Improved Predicted Sales",
    marker="o"
)

plt.title("Actual vs Improved Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Sales ($)")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()


# STEP 15: Final Future Sales Forecast

# Train the improved model using all 48 months
seasonal_model.fit(X, y)

# Create future dates for the next 6 months
future_dates = pd.date_range(
    start="2018-01-01",
    periods=6,
    freq="MS"
)

# Prepare future data
future_data = pd.DataFrame({
    "Date": future_dates,
    "Time": range(48, 54),
    "Month": future_dates.month
})

# Create month features
future_X = pd.get_dummies(
    future_data[["Time", "Month"]],
    columns=["Month"],
    drop_first=True
)

# Match future columns with training columns
future_X = future_X.reindex(
    columns=X.columns,
    fill_value=0
)

# Predict future sales
future_data["Predicted Sales"] = seasonal_model.predict(future_X)

print("\nFinal Improved Model - Future Sales Forecast:")
print(future_data[["Date", "Predicted Sales"]])

# STEP 16: Visualize Final Future Forecast

plt.figure(figsize=(12, 6))

plt.plot(
    sales_data["Date"],
    sales_data["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.plot(
    future_data["Date"],
    future_data["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="Future Forecast"
)

plt.title("Improved Sales Forecast - Next 6 Months")
plt.xlabel("Date")
plt.ylabel("Sales ($)")
plt.legend()
plt.grid(True)

plt.show()

# STEP 17: Save Final Results

# Save forecast data
future_data.to_csv("Future_Sales_Forecast.csv", index=False)

# Save forecast graph
plt.savefig("Future_Sales_Forecast.png", dpi=300, bbox_inches="tight")

print("Forecast CSV and Graph Saved Successfully!")
