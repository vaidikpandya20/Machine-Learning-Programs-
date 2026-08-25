import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load Data
df = pd.read_csv('housing_dataset.csv')

# 2. Preprocess & Select Features
df = df.dropna()  # Drop rows with missing values
X = df[['latitude', 'longitude', 'house_value']]

# 3. Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit K-Means Model (e.g., k=3 geographical/value regions)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)
df['Cluster'] = kmeans.labels_

# 5. Evaluate & Visualize
print('Silhouette Score:', silhouette_score(X_scaled, kmeans.labels_))

# Plot Geographical Clusters
sns.scatterplot(
    data=df, x='longitude', y='latitude', hue='Cluster', palette='Set1'
)
plt.title('K-Means Geographical Clustering of Housing Data')
plt.show()
