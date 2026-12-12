# %% [markdown]
# # Customer Segmentation Using K-Means Clustering
#
# Segment 200 mall customers by **Annual Income** and **Spending Score** with K-Means,
# choosing the number of clusters with both the elbow method and silhouette scores, and
# naming each segment only after checking its actual average profile.
#
# > **What changed from the original PDF analysis** (the exact transcription of that
# > version is preserved in this repository's git history): the original one-hot encoded
# > Gender, standardized it together with Age/Income/Spending, clustered on 2 PCA
# > components that kept only ~60% of the variance, picked K = 4 from the elbow plot
# > alone, and named four cohorts without ever computing per-cluster averages — so the
# > names were never checked against the data. This version clusters the two scaled
# > features the segmentation question is actually about (income vs. spending), selects
# > K with elbow + silhouette, and validates every segment name against cluster
# > averages. Age and Gender are used to *profile* the segments, not to form them:
# > a standardized binary Gender column would otherwise pull clusters apart by gender
# > as strongly as by income, and PCA on two interpretable features would only discard
# > information and make the axes unreadable.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# %%
df = pd.read_csv("data/Mall_Customers.csv")
df.head()

# %%
print(df.shape)
df.isnull().sum()

# %%
df.describe(include="all")

# %% [markdown]
# ## Features: scale income and spending
#
# K-Means uses Euclidean distance, so the two clustering features are standardized
# first; otherwise the feature with the larger numeric range would dominate.

# %%
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pd.DataFrame(X_scaled, columns=features).head()

# %% [markdown]
# ## Choosing K: elbow (WCSS) + silhouette
#
# The elbow plot alone is subjective, so K is chosen where the WCSS curve bends
# **and** the silhouette score (how well separated the clusters are, -1 to 1) peaks.

# %%
rows = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)
    rows.append({
        "K": k,
        "WCSS (inertia)": round(model.inertia_, 1),
        "Silhouette": round(silhouette_score(X_scaled, labels), 3) if k > 1 else None,
    })

k_table = pd.DataFrame(rows).set_index("K")
k_table

# %%
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(k_table.index, k_table["WCSS (inertia)"], marker="o", color="tab:blue", label="WCSS")
ax1.set_xlabel("Number of clusters (K)")
ax1.set_ylabel("WCSS (inertia)", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax1.twinx()
ax2.plot(k_table.index[1:], k_table["Silhouette"][1:], marker="s", color="tab:orange", label="Silhouette")
ax2.set_ylabel("Silhouette score", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")

plt.title("Choosing K: elbow (WCSS) and silhouette")
fig.tight_layout()
plt.show()

# %% [markdown]
# The silhouette score peaks at **K = 5** (0.555, vs. 0.494 at K = 4), and K = 5 is
# also where the WCSS curve bends (WCSS drops 400 → 270 → 158 → 109 → 66, then
# flattens). K = 4 merges the low-income/high-spending customers into one large
# middle cluster; K = 5 separates them. **K = 5** is used below.

# %%
K = 5
final_model = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42)
df["Cluster"] = final_model.fit_predict(X_scaled)

print("Silhouette score (K=5):", round(silhouette_score(X_scaled, df["Cluster"]), 3))
print("Cluster sizes:")
print(df["Cluster"].value_counts().sort_index())

# %%
# Plot in original units so the axes stay interpretable; centroids are
# inverse-transformed back from scaled space.
centroids = scaler.inverse_transform(final_model.cluster_centers_)

plt.figure(figsize=(9, 7))
plt.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"], c=df["Cluster"], cmap="tab10")
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, marker="X", color="black", label="Centroids")
for i, (income, spending) in enumerate(centroids):
    plt.annotate(str(i), (income, spending), textcoords="offset points", xytext=(8, 8), fontsize=12)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("K-Means customer segments (K = 5)")
plt.legend()
plt.show()

# %% [markdown]
# ## Validate the segment names against cluster averages
#
# No segment gets a name until its average Age, Income, Spending Score and gender
# mix have been computed. (K-Means label numbers are arbitrary and can differ
# between library versions — the profiles below are what define each segment.)

# %%
profile = df.groupby("Cluster").agg(
    Customers=("CustomerID", "size"),
    **{
        "Avg Age": ("Age", "mean"),
        "Avg Annual Income (k$)": ("Annual Income (k$)", "mean"),
        "Avg Spending Score": ("Spending Score (1-100)", "mean"),
        "% Female": ("Gender", lambda s: 100 * (s == "Female").mean()),
    },
).round(1)
profile

# %% [markdown]
# Reading the profile table (averages, original units):
#
# | Cluster | n | Avg age | Avg income (k$) | Avg spending | Segment |
# | :---: | :---: | :---: | :---: | :---: | :--- |
# | 0 | 81 | 42.7 | 55.3 | 49.5 | **Average / standard** — middle income, middle spending |
# | 1 | 39 | 32.7 | 86.5 | 82.1 | **Target VIPs** — high income, high spending |
# | 2 | 22 | 25.3 | 25.7 | 79.4 | **Young enthusiastic spenders** — low income, high spending, youngest group |
# | 3 | 35 | 41.1 | 88.2 | 17.1 | **Cautious affluent** — highest income, low spending |
# | 4 | 23 | 45.2 | 26.3 | 20.9 | **Budget-conscious** — low income, low spending, oldest group |
#
# Unlike the original four named cohorts, each name here is backed by the computed
# averages above — e.g. "young" is only used for cluster 2 because its average age
# (25.3) really is the lowest, and "cautious affluent" fits cluster 3 because it has
# the highest average income but near-lowest spending.

# %%
segment_names = {
    0: "Average / standard",
    1: "Target VIPs (high income, high spending)",
    2: "Young enthusiastic spenders (low income, high spending)",
    3: "Cautious affluent (high income, low spending)",
    4: "Budget-conscious (low income, low spending)",
}
df["Segment"] = df["Cluster"].map(segment_names)
df["Segment"].value_counts()

# %% [markdown]
# ## Limitations
#
# - Only 200 customers from one mall dataset, clustered on two features; Age and
#   Gender describe the segments but do not form them, so segments are purely
#   income/spending based.
# - K-Means assumes roughly spherical, similarly sized clusters and is sensitive to
#   the chosen features/scaling; the silhouette score of 0.555 indicates moderately
#   separated, not perfectly distinct, segments.
# - Spending Score is a constructed 1-100 score from the dataset, not observed
#   revenue, so segment value in money terms cannot be read off directly.
# - Cluster label numbers are arbitrary; always re-check the profile table before
#   reusing the segment names after re-running with different settings/versions.
