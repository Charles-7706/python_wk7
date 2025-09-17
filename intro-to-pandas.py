import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load Iris dataset from sklearn
iris = load_iris(as_frame=True)
df = iris.frame  # convert to DataFrame

# Display first few rows
print("First 5 rows:")
print(df.head())

# Check data types and missing values
print("\nData Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (no missing values in Iris, but example code for real datasets)
df = df.dropna()  # or df.fillna(method='ffill')

# Basic statistics
print("\nBasic statistics:")
print(df.describe())

# Group by species and calculate mean of numerical columns
grouped = df.groupby("target").mean()
print("\nMean values grouped by species:")
print(grouped)

# Map target codes to species names for clarity
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

# Example pattern: Which species has the largest petal length?
max_species = df.groupby("species")["petal length (cm)"].mean().idxmax()
print(f"\nSpecies with the largest average petal length: {max_species}")

df["cumulative_petal_length"] = df["petal length (cm)"].cumsum()

# line graph
plt.figure(figsize=(8,5))
plt.plot(df.index, df["cumulative_petal_length"], label="Cumulative Petal Length", color="blue")
plt.title("Line Chart: Cumulative Petal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Petal Length (cm)")
plt.legend()
plt.show()

# bar graph
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean", palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# histogram
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=20, color="orange", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# scatter plot
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

try:
    df = pd.read_csv("my_dataset.csv")
except FileNotFoundError:
    print("Error: File not found. Please check the filename or path.")
except pd.errors.ParserError:
    print("Error: Could not parse the CSV file. Please check formatting.")
