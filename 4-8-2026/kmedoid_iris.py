import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load Dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target


# 2. Pure K-Medoids Implementation
def fit_kmedoids(X, k=3, max_iter=100, random_state=42):
  np.random.seed(random_state)

  # Pick initial random medoids from dataset
  medoid_indices = np.random.choice(len(X), size=k, replace=False)
  medoids = X[medoid_indices]

  for _ in range(max_iter):
    # Calculate Euclidean distance from every point to every medoid
    distances = np.linalg.norm(X[:, np.newaxis] - medoids, axis=2)
    labels = np.argmin(distances, axis=1)

    # Update medoids (find actual point that minimizes intra-cluster distance)
    new_medoids = np.copy(medoids)
    for i in range(k):
      cluster_points = X[labels == i]
      if len(cluster_points) > 0:
        dist_matrix = np.linalg.norm(
            cluster_points[:, np.newaxis] - cluster_points, axis=2
        )
        best_idx = np.argmin(dist_matrix.sum(axis=1))
        new_medoids[i] = cluster_points[best_idx]

    # Stop if medoids stop moving
    if np.array_equal(medoids, new_medoids):
      break
    medoids = new_medoids

  return labels, medoids


# 3. Run Algorithm
labels, medoids = fit_kmedoids(X, k=3)

# 4. Print Performance Metrics
print('=== K-Medoids Performance ===')
print('Confusion Matrix:')
print(confusion_matrix(y, labels))
print('\nClassification Report:')
print(classification_report(y, labels, zero_division=0))

# 5. Visualize Clusters & Medoid Centers
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    s=50,
    cmap='viridis',
    label='Data Points',
)
plt.scatter(
    medoids[:, 0],
    medoids[:, 1],
    c='red',
    s=200,
    marker='X',
    label='Actual Medoids',
)
plt.title('K-Medoids Clustering on Iris Dataset')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.legend()
plt.show()
