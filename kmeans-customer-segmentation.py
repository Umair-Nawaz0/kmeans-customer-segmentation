# %% [28]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

# %% [29]
df = pd.read_csv("data/Mall_Customers.csv")
df

# %% [30]
df.isnull().sum()

# %% [31]
ohe = OneHotEncoder(sparse_output=False,drop="first")
encoded_array = ohe.fit_transform(df[["Gender"]])
encoded_df = pd.DataFrame(encoded_array,columns=ohe.get_feature_names_out())
df = pd.concat([df,encoded_df],axis=1)
df.drop("Gender",axis=1,inplace=True)
df

# %% [32]
df.drop("CustomerID",axis=1,inplace=True)
df

# %% [33]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_data)
scaled_df

# %% [markdown]
# # PCA = 2 components

# %% [34]
pca = PCA(n_components=2)
final_data = pca.fit_transform(scaled_df)
final_df = pd.DataFrame(final_data)
final_df

# %% [35]
pca.explained_variance_ratio_

# %% [36]
wcss = []
for k in range(1,16):
    model = KMeans(n_clusters=k,init="k-means++",random_state=42)
    model.fit(final_data)
    wcss.append(model.inertia_)
print("Done")
wcss

# %% [37]
plt.plot(range(1,16),wcss,marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# %% [38]
final_model = KMeans(n_clusters=4,init="k-means++",random_state=42)

# %% [39]
labels = final_model.fit_predict(final_data)

# Centroids
centroids = final_model.cluster_centers_

plt.figure(figsize=(9,7))

# Customer Points
plt.scatter(
    final_data[:,0],
    final_data[:,1],
    c=labels
)

# Centroid Points
plt.scatter(
    centroids[:,0],
    centroids[:,1],
    s=300,
    marker='X'
)

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.title("2D PCA K-Means Clusters with Centroids")

plt.show()

# %% [markdown]
# # PCA = 3 components

# %% [40]
pca = PCA(n_components=3)
final_data = pca.fit_transform(scaled_df)
final_df = pd.DataFrame(final_data)
final_df

# %% [41]
pca.explained_variance_ratio_

# %% [42]
wcss = []
for k in range(1,16):
    model = KMeans(n_clusters=k,init="k-means++",random_state=42)
    model.fit(final_data)
    wcss.append(model.inertia_)
print("Done")
wcss

# %% [43]
plt.plot(range(1,16),wcss,marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# %% [47]
final_model = KMeans(n_clusters=4,init="k-means++",random_state=42)

# %% [49]
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10,7))

ax = fig.add_subplot(111, projection='3d')

labels = final_model.fit_predict(final_data)

# Centroids
centroids = final_model.cluster_centers_

# Customer Points
ax.scatter(
    final_data[:,0],
    final_data[:,1],
    final_data[:,2],
    c=labels
)

# Centroids
ax.scatter(
    centroids[:,0],
    centroids[:,1],
    centroids[:,2],
    s=400,
    marker='X'
)

ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_zlabel("PCA 3")

plt.title("3D PCA K-Means Clusters with Centroids")

plt.show()

# %% [ ]
