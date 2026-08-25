import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load Data
df = pd.read_csv('iris.csv')

# 2. Select Features (drop target label 'Species')
X = df.drop(columns=['Species'])

# 3. Standardize Features (Crucial for distance calculations)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit K-Means Model (k=3 for 3 iris species)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)
labels = kmeans.labels_

# 5. Evaluate & Visualize
sil_score = silhouette_score(X_scaled, labels)
print('Silhouette Score:', sil_score)

# Plot Clusters
plt.scatter(
    X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis', s=50
)  #[cite: 3, 4, 5]
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c='red',
    s=200,
    marker='X',
    label='Centroids',
)  #[cite: 3]
plt.xlabel('SepalLengthCm (Scaled)')
plt.ylabel('SepalWidthCm (Scaled)')
plt.title('K-Means Distance Clustering on Iris Dataset')
plt.legend()
plt.show()
