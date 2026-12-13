import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print("Libraries imported successfully!")
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"

df = pd.read_csv(url)

print("Dataset loaded successfully!")

print(df.head())
print("Dataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nStatistical summary:")
print(df.describe())
cdf = df[['ENGINESIZE', 'CO2EMISSIONS']]

print(cdf.head())
plt.figure(figsize=(8, 5))

plt.scatter(
    cdf['ENGINESIZE'],
    cdf['CO2EMISSIONS'],
    color='blue'
)

plt.xlabel("Engine Size")
plt.ylabel("CO2 Emissions")
plt.title("Engine Size vs CO2 Emissions")

plt.show()
# Select input and output variables
X = cdf[['ENGINESIZE']]
y = cdf['CO2EMISSIONS']

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)-