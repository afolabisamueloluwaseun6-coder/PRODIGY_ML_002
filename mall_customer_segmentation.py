import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Load the dataset
df = pd.read_csv(r'C:\Users\Admin\Desktop\task 2\Mall_Customers.csv')

# Display basic info
print(df.head())
print(df.info())

# Select features for clustering: Annual Income and Spending Score
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal number of clusters using Elbow Method
inertia = []
silhouette_scores = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot Elbow Method and Silhouette Scores, save to file
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal K')

plt.subplot(1, 2, 2)
plt.plot(K, silhouette_scores, 'bo-')
plt.xlabel('Number of Clusters')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores for Different K')
plt.savefig('elbow_silhouette.png')
plt.close()
print("Elbow and silhouette plots saved to 'elbow_silhouette.png'")

# Fit KMeans with optimal number of clusters (e.g., 5 based on elbow plot)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Visualize clusters, save to file
plt.figure(figsize=(8, 6))
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'], c=df['Cluster'], cmap='viridis')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title(f'Customer Segments (K={optimal_k})')
plt.colorbar(label='Cluster')
plt.savefig('customer_segments.png')
plt.close()
print("Cluster visualization saved to 'customer_segments.png'")

# Analyze clusters
cluster_summary = df.groupby('Cluster')[features + ['Age', 'Gender']].agg({
    'Annual Income (k$)': ['mean', 'count'],
    'Spending Score (1-100)': ['mean'],
    'Age': ['mean'],
    'Gender': lambda x: x.value_counts().idxmax()
})
print(cluster_summary)

# Save results
df.to_csv('Mall_Customers_Clustered.csv', index=False)
print("Clustering complete. Results saved to 'Mall_Customers_Clustered.csv'")