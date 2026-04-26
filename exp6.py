import pandas as pd

from sklearn.cluster import AgglomerativeClustering,KMeans
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

df = pd.read_csv("final_preprocessed_data.csv")

if "label" in df.columns:
    X = df.drop("label",axis=1)
else:
    X = df.copy()

scaler = StandardScaler()
X_Scaled = X.values

kmeans = KMeans(n_clusters=3,random_state=42)
k_labels = kmeans.fit_predict(X_Scaled)

print("\nKmeans Clustering")
print("Silhouette score :",silhouette_score(X_Scaled,k_labels))
print("Davies Bouldin Score: ",davies_bouldin_score(X_Scaled,k_labels))
print("Calinski Harabasz Score: ",calinski_harabasz_score(X_Scaled,k_labels))

aglo = AgglomerativeClustering(n_clusters=3)
a_labels = aglo.fit_predict(X_Scaled)

print("\nAgglomerative Clustering")
print("Silhouette score :",silhouette_score(X_Scaled,a_labels))
print("Davies Bouldin Score: ",davies_bouldin_score(X_Scaled,a_labels))
print("Calinski Harabasz Score: ",calinski_harabasz_score(X_Scaled,a_labels))

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_Scaled)

plt.figure(figsize=(10,8))
plt.scatter(X_pca[:,0],X_pca[:,1],c=k_labels)
plt.title("K means Clustering")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

plt.figure(figsize=(10,8))
plt.scatter(X_pca[:,0],X_pca[:,1],c=a_labels)
plt.title("Agglomerative Clustering")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

if silhouette_score(X_Scaled,k_labels) > silhouette_score(X_Scaled,a_labels):
    print("K means is better")
else:
    print("Agglomerative is better")