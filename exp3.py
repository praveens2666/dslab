import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Titanic-Dataset.csv")

print("shape : ",df.shape)

num_df = df.select_dtypes(include=np.number)
print("Numerical columns",num_df.columns.to_list())

corr = num_df.corr()
print("Correalation matrix : ")
print(corr)

plt.figure(figsize=(8,6))
sns.heatmap(corr,annot=True,cmap="coolwarm")
plt.title("Correaltio Heat map")
plt.show()

cov  = num_df.cov()
print("Covariance Matrix : ")
print(cov)

plt.figure(figsize=(8,6))
sns.heatmap(cov,annot=False,cmap="coolwarm")
plt.title("Covariance Heat map")
plt.show()


if "Survived" in num_df.columns:
    print("Correlation with target variable (Survived) : ")
    print(corr["Survived"].sort_values(ascending=False))