# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 13:47:18 2026

@author: Neal

You need to complete the code below to cluster the selected Iris dataset after 
it has been rescaled as X_scaled, using both KMeans and DBSCAN with different settings as required. 

You will analyze the results to answer the questions provided in the answer book.

Note:
1. Set the n_init parameter of KMeans to 20 for stable results,
     and random_state to 0 to ensure reproducibility.
2. Use default parameters for both KMeans and DBSCAN, except for the specified settings as above.
"""

 
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ["MKL_NUM_THREADS"] = "1" 
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X, y = iris.data[:,[1,3]], iris.target # only use petal width and length

scaler = StandardScaler() # norm standard, eliminate range impact
X_scaled = scaler.fit_transform(X)

# k-means
k_values = (2, 3, 4, 5, 6, 7, 8, 9, 10)
# dbscan
eps_values = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
min_samples_values = (3, 5, 7, 9)


# %%
#TODO ++insert your code below++ for answering Q2
print("=" * 70)
print("KMeans results")
print("=" * 70)
77
kmeans_results = []   # will hold tuples: (k, inertia, silhouette)

for k in k_values:
     # build model
     km = KMeans(n_clusters=k, n_init=20, random_state=0) # 20 try, leave smallest inertia(SSW)
     
     # fit_predict() trains the model AND returns the cluster id of each point.
     labels = km.fit_predict(X_scaled)
     inertia = km.inertia_ # smallest SSW

     # silhoutte_score = (B(i) - a(i))/max(a(i),b(i)), a(i) means average ditance between i and other points in the same cluster  , b(i) means average distance between i and outher nodes in nearest cluster 
     # silihouette_score is between -1 and 1, the closer to 1, the better the clustering result
     sil = silhouette_score(X_scaled, labels)
     kmeans_results.append((k, inertia, sil))
     print(f"k={k:2d} | inertia={inertia:8.4f} | silhouette={sil:.4f}")

best_kmeans = max(kmeans_results, key=lambda item: item[2]) # smallest SSW among 20 
print(f"\nBest KMeans by silhouette: k={best_kmeans[0]}, "
      f"silhouette={best_kmeans[2]:.4f}")
inertias = [row[1] for row in kmeans_results]
print(f"Inertia sequence: {[round(v, 4) for v in inertias]}")
print(f"Q2-2: best number of clusters (highest silhouette) = {best_kmeans[0]}")

# DBSCAN results
print("\n" + "=" * 70)
print("DBSCAN results")
print("=" * 70)


def np_is_nan(value):
    """Small helper: return True when value is a NaN float.

    NaN is the only value that is not equal to itself, so `value != value`
    is True exactly when value is NaN.
    """
    return value != value

dbscan_results = []
# tuples: (eps, min_samples, n_clusters, n_noise, silhouette)

for eps in eps_values:
    for min_samples in min_samples_values:
          # model and fit
          db = DBSCAN(eps=eps, min_samples=min_samples)
          labels = db.fit_predict(X_scaled)
          
          unique_labels = set(labels)
          n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0) # -1 means noise, we sum owithout noise
          
          # Number of examples labelled as noise.
          n_noise = list(labels).count(-1)
          
          # Silhouette is only mathematically defined when at least two valid
          # clusters exist AND not every point belongs to one cluster.
          # Otherwise we record NaN (not a number) and exclude it from ranking.
          if n_clusters >= 2:
               sil = silhouette_score(X_scaled, labels)
          else:
               sil = float('nan')

          dbscan_results.append((eps, min_samples, n_clusters, n_noise, sil))
          sil_text = "NaN" if np_is_nan(sil) else f"{sil:.4f}"
          print(f"eps={eps:.1f} | min_samples={min_samples} | "
              f"clusters={n_clusters} | noise={n_noise:3d} | "
              f"silhouette={sil_text}")

# ----------------------------------------------------------------------
# Find the DBSCAN setting with the highest silhouette score.
# We filter out NaN entries first because max() cannot compare NaN values.
# ----------------------------------------------------------------------
valid_dbscan = [row for row in dbscan_results if not np_is_nan(row[4])] # row[4] is sili

if valid_dbscan:
    # Each row is (eps, min_samples, n_clusters, n_noise, silhouette); index 4
    # is the silhouette, so this picks the best-scoring configuration.
    best_dbscan = max(valid_dbscan, key=lambda item: item[4])
    best_eps, best_min_samples, best_clusters, best_noise, best_sil = best_dbscan
    print("\nBest DBSCAN by silhouette:")
    print(f"eps={best_eps}, min_samples={best_min_samples}, "
          f"clusters={best_clusters}, noise={best_noise}, "
          f"silhouette={best_sil:.4f}")


    # Report the requested answer-book values explicitly.
    print(f"Q2-3: best eps = {best_eps}")
    print(f"Q2-4: best min_samples = {best_min_samples}")
    print(f"Q2-5: number of valid clusters = {best_clusters}")
    print(f"Q2-6: number of noise examples = {best_noise}")
else:
    print("No DBSCAN configuration produced at least two clusters.")



    
         
# %%
