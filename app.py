import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# 1. Load dataset (keep patientrisk.csv in the same folder as this script)
data = pd.read_csv("patientrisk.csv")
print("Data head:\n", data.head())

# 2. Preprocess
data = data.dropna()  # drop missing values
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# 3. PCA for dimensionality reduction
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)

# 4. KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_data)
print("KMeans silhouette score:", silhouette_score(scaled_data, kmeans_labels))

# 5. Agglomerative Clustering
agg = AgglomerativeClustering(n_clusters=3)
agg_labels = agg.fit_predict(scaled_data)
print("Agglomerative silhouette score:", silhouette_score(scaled_data, agg_labels))

# 6. Autoencoder for feature learning
input_dim = scaled_data.shape[1]
encoding_dim = 3

input_layer = Input(shape=(input_dim,))
encoded = Dense(encoding_dim, activation='relu')(input_layer)
decoded = Dense(input_dim, activation='sigmoid')(encoded)

autoencoder = Model(input_layer, decoded)
encoder = Model(input_layer, encoded)

autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(scaled_data, scaled_data, epochs=50, batch_size=16, verbose=0)

encoded_data = encoder.predict(scaled_data)

# Cluster encoded data with KMeans
kmeans_encoded = KMeans(n_clusters=3, random_state=42)
kmeans_encoded_labels = kmeans_encoded.fit_predict(encoded_data)
print("Autoencoder + KMeans silhouette score:", silhouette_score(encoded_data, kmeans_encoded_labels))

# 7. Visualization
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(reduced_data[:,0], reduced_data[:,1], c=kmeans_labels, cmap='viridis')
plt.title("KMeans Clusters (PCA Reduced)")

plt.subplot(1,2,2)
plt.scatter(reduced_data[:,0], reduced_data[:,1], c=agg_labels, cmap='plasma')
plt.title("Agglomerative Clusters (PCA Reduced)")

plt.show()
