import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# TASK 1: IRIS DATASET CLUSTERING
# ==========================================
print("=== 1. IRIS DATASET CLUSTERING ===")
iris_df = pd.read_csv('iris.csv')
X_iris = iris_df.drop(columns=['Species'])
y_iris = iris_df['Species']

# Scale features for distance calculations
scaler = StandardScaler()
X_iris_scaled = scaler.fit_transform(X_iris)

# Fit K-Means
kmeans_iris = KMeans(n_clusters=3, random_state=42)
iris_labels = kmeans_iris.fit_predict(X_iris_scaled)

print("Iris Silhouette Score:", silhouette_score(X_iris_scaled, iris_labels))

# Plot Iris Clusters
plt.figure(figsize=(6, 4))
plt.scatter(X_iris_scaled[:, 0], X_iris_scaled[:, 1], c=iris_labels, cmap='viridis', s=50)
plt.scatter(kmeans_iris.cluster_centers_[:, 0], kmeans_iris.cluster_centers_[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means Clustering on Iris Dataset')
plt.xlabel('Sepal Length (Scaled)')
plt.ylabel('Sepal Width (Scaled)')
plt.legend()
plt.show()

# ==========================================
# TASK 2: HOUSING DATASET CLUSTERING
# ==========================================
print("\n=== 2. HOUSING DATASET CLUSTERING ===")
housing_df = pd.read_csv('housing_dataset.csv').dropna()
X_housing = housing_df[['latitude', 'longitude', 'house_value']]

# Scale features
X_housing_scaled = scaler.fit_transform(X_housing)

# Fit K-Means
kmeans_housing = KMeans(n_clusters=3, random_state=42)
housing_df['Cluster'] = kmeans_housing.fit_predict(X_housing_scaled)

print("Housing Silhouette Score:", silhouette_score(X_housing_scaled, housing_df['Cluster']))

# Plot Housing Geographical Clusters
plt.figure(figsize=(6, 4))
sns.scatterplot(data=housing_df, x='longitude', y='latitude', hue='Cluster', palette='Set1')
plt.title('K-Means Geographical Clustering on Housing Data')
plt.show()
