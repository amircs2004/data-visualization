import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn  as sns
from sklearn.datasets import load_iris


iris = load_iris()
df = pd.DataFrame(iris.data , columns=iris.feature_names)
df['species'] = iris.target
species = {0:'setosa', 1:'versicolor', 2:'virginica'}
df['species_name'] = df['species'].map(species)
sns.pairplot(df , hue = 'species_name' , palette='Set1', diag_kind='kde')
plt.show()
"""""
iris = load_iris()
df = pd.DataFrame(iris.data , columns=iris.feature_names)
df['species'] = iris.target
species = {0:'setosa', 1:'versicolor', 2:'virginica'}
df['species_name'] = df['species'].map(species)
plt.figure(figsize=(10 , 6))
sns.scatterplot(data = df ,x = 'sepal length (cm)' ,y = 'sepal width (cm)' ,hue = 'species_name' ,palette = 'Set1' , s = 100 )
plt.show()
#3)pairwise 


""
iris = load_iris()
#dataset keys <=>

df = pd.DataFrame(iris.data , columns=iris.feature_names)
df['frame'] = iris.target
"""""
"""""
#1)explore dataset
print(df.head())
print(df.isna().sum())
print(df['sepal length (cm)'].mean())
print(df['sepal width (cm)'].std())
print(df['petal width (cm)'].max())
#2)visualize dataset
#histogram


sepal_length = df['sepal length (cm)']
plt.figure(figsize=(8, 5))
sepal_length.hist(bins=15) 
plt.title('Distribution of Sepal Length (cm)')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.75)
plt.show()

#box plot 
plt.figure(figsize=(8, 6))
sns.boxplot( x = 'sepal width (cm)' , y = 'petal width (cm)', data=df , palette='pastel')
plt.title('box plot')
plt.xlabel('sepal width (cm)')
plt.ylabel('petal width (cm)')
plt.show()
"""
#3)scatter plot
"""""
print(df.head())
x  = iris.data
y = iris.target
print("\nShape of features (X):" , x.shape)
print("Shape of target (y):", y.shape)

"""""