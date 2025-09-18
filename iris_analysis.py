# Iris Data Analysis and Visualization Assignment
# Author: Maryam
# Objective: Load, explore, analyze, and visualize the Iris dataset using pandas and matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Explore the dataset
print("🔍 First 5 rows of the dataset:")
print(df.head())

print("\n📋 Dataset info:")
print(df.info())

print("\n❓ Missing values check:")
print(df.isnull().sum())

# Basic statistical analysis
print("\n📊 Statistical summary:")
print(df.describe())

print("\n📈 Average petal length per species:")
print(df.groupby('species')['petal length (cm)'].mean())

# Visualizations

# 1. Line chart – Average petal length per species
df.groupby('species')['petal length (cm)'].mean().plot(kind='line', marker='o')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.grid(True)
plt.show()

# 2. Bar chart – Average sepal width per species
df.groupby('species')['sepal width (cm)'].mean().plot(kind='bar', color='skyblue')
plt.title('Average Sepal Width per Species')
plt.xlabel('Species')
plt.ylabel('Sepal Width (cm)')
plt.show()

# 3. Histogram – Distribution of petal length
df['petal length (cm)'].plot(kind='hist', bins=20, color='orange')
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.show()

# 4. Scatter plot – Sepal length vs petal length
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

# Summary of findings
print("\n📝 Summary:")
print("The Iris dataset reveals clear differences in petal length and sepal width across species.")
print("Visualizations confirm that petal length is a strong distinguishing feature.")
print("Scatter plots show clustering patterns that support species classification.")