# Customer Segmentation Using K-Means Clustering

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Data%20Viz-11557c.svg)](https://matplotlib.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

One-size-fits-all marketing wastes budget on customers who will never respond the
same way. This project segments 200 mall customers into **5 groups** by annual
income and spending behaviour using K-Means clustering, so each group can be
targeted differently (VIP offers for high-income high-spenders, value deals for
budget-conscious shoppers, and so on). Every segment name is validated against the
cluster's computed average profile before it is used.

## Dataset

[Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
from Kaggle — 200 rows, 5 columns (`CustomerID`, `Gender`, `Age`,
`Annual Income (k$)`, `Spending Score (1-100)`). The CSV is committed at
[`data/Mall_Customers.csv`](data/Mall_Customers.csv); see
[`data/README.md`](data/README.md) for source and license notes. To get it fresh,
download it from the Kaggle link above and place it at `data/Mall_Customers.csv`.

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/kmeans-customer-segmentation.git
cd kmeans-customer-segmentation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook kmeans-customer-segmentation.ipynb   # executed notebook
# or run the identical code as a script:
python kmeans-customer-segmentation.py
```

## Methodology

1. **Features:** `Annual Income (k$)` and `Spending Score (1-100)`, standardized
   with `StandardScaler` (K-Means is distance-based, so scale matters). Age and
   Gender are used afterwards to *profile* segments, not to form them — a
   standardized binary Gender column would otherwise split clusters by gender as
   strongly as by income.
2. **Choosing K:** elbow method (WCSS for K = 1–10) **and** silhouette scores
   (K = 2–10). Silhouette peaks at K = 5 (0.555) and the WCSS curve bends there
   too, so **K = 5**.
3. **Fit:** `KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)`
   on the scaled features; plots are drawn in original units with centroids
   inverse-transformed back.
4. **Name segments from data:** per-cluster averages of Age, Income, Spending
   Score and % Female are computed first; names are assigned only where the
   averages support them.

### What was fixed vs. the original analysis

The original version (exported as
[`kmeans_customer_segmentation.pdf`](kmeans_customer_segmentation.pdf); its exact
code transcription is preserved in this repo's git history) one-hot encoded Gender,
standardized it together with the continuous features, clustered on 2 PCA
components keeping only ~60% of the variance (3D run: ~83%), chose K = 4 from the
elbow plot alone with no cluster-quality metric, and named four cohorts without
ever computing per-cluster averages — so no name was ever checked against the data.
This version clusters the scaled original features (PCA on two interpretable
features would only discard information), selects K with elbow + silhouette, and
validates every name against cluster averages.

## Results

Choosing K (scaled income + spending):

| K | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WCSS | 400.0 | 269.7 | 157.7 | 108.9 | **65.6** | 55.1 | 44.9 | 37.2 | 32.4 | 30.0 |
| Silhouette | — | 0.321 | 0.467 | 0.494 | **0.555** | 0.540 | 0.528 | 0.455 | 0.457 | 0.443 |

Segments at K = 5 (silhouette **0.555**; label numbers are arbitrary and can differ
between library versions — the profiles define the segments):

| Cluster | Customers | Avg age | Avg income (k$) | Avg spending | % Female | Segment | Suggested strategy |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 0 | 81 | 42.7 | 55.3 | 49.5 | 59.3 | **Average / standard** | Everyday offers, loyalty basics |
| 1 | 39 | 32.7 | 86.5 | 82.1 | 53.8 | **Target VIPs** (high income, high spending) | Exclusive launches, VIP loyalty |
| 2 | 22 | 25.3 | 25.7 | 79.4 | 59.1 | **Young enthusiastic spenders** (low income, high spending) | Trend-driven sales, social commerce |
| 3 | 35 | 41.1 | 88.2 | 17.1 | 45.7 | **Cautious affluent** (high income, low spending) | Value/quality messaging, premium promos |
| 4 | 23 | 45.2 | 26.3 | 20.9 | 60.9 | **Budget-conscious** (low income, low spending) | Bulk deals, everyday discounts |

**Before vs. after:** before — K = 4 on 2 PCA components (~60% variance), no
silhouette score, four segment names unverified against any cluster averages.
After — K = 5 chosen by elbow + silhouette (0.555 vs. 0.494 at K = 4 on the same
features), clustered on the interpretable scaled features, five segments each
backed by the profile table above (e.g. "young" only for the cluster whose average
age really is lowest, 25.3; K = 4 had merged those low-income high-spenders into
the large middle cluster).

## Limitations

- Only 200 customers from a single mall dataset, clustered on two features; Age
  and Gender describe segments but do not form them.
- K-Means assumes roughly spherical, similarly sized clusters and is sensitive to
  feature choice/scaling; a silhouette of 0.555 means moderately separated, not
  perfectly distinct, segments.
- Spending Score is a constructed 1–100 score, not observed revenue, so segment
  value in money terms cannot be read off directly.
- Cluster label numbers are arbitrary — re-check the profile table before reusing
  segment names after re-running with different settings or library versions.

## Files

- [`kmeans-customer-segmentation.ipynb`](kmeans-customer-segmentation.ipynb) — executed notebook
- [`kmeans-customer-segmentation.py`](kmeans-customer-segmentation.py) — same code as a script
- [`data/Mall_Customers.csv`](data/Mall_Customers.csv) — dataset (see `data/README.md`)
- [`kmeans_customer_segmentation.pdf`](kmeans_customer_segmentation.pdf) — original analysis export

## License

[MIT](LICENSE) © 2026 Sardar Umair Nawaz Khan. Dataset terms are as listed on its
Kaggle page (see `data/README.md`).

## Author

**Sardar Umair Nawaz Khan** — GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
