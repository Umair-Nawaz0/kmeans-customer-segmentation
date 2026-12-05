# Customer Segmentation Using K-Means Clustering & PCA

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Data%20Viz-11557c.svg)](https://matplotlib.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
One-size-fits-all marketing campaigns yield poor return on investment and fail to engage diverse customer segments. Retailers lack automated tools to uncover natural spending clusters without manual data labeling. This project provides an unsupervised machine learning clustering model to automatically segment shoppers into high-conversion cohorts.

### How It Solves It
Standardizes customer demographic and financial features via `StandardScaler`, compresses multidimensional relationships using Principal Component Analysis (PCA), and identifies optimal cluster density ($K = 4$) using the Elbow Method with K-Means++ centroid initialization.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Preprocessed 200 consumer profiles analyzing Gender (one-hot encoded), Age, Annual Income, and Spending Scores.
  - Evaluated Within-Cluster Sum of Squares (WCSS) across $K = 1 \dots 15$, pinpointing $K = 4$ as the optimal elbow point.
  - Decomposed features into orthogonal 2D and 3D PCA spaces to visualize cluster separability and centroid locations.
- **What It Does**:
  - Ingests unlabelled customer purchasing data and assigns each shopper to an actionable behavioral cluster (e.g., Affluent Spenders, Budget Conscious, or Young High-Velocity Shoppers).
  - Enables marketing teams to deploy targeted discounts and personalized VIP campaigns to maximize Customer Lifetime Value (LTV).

---

## Identified Customer Clusters ($K = 4$)

| Cluster Cohort | Profile Characteristics | Recommended Business Strategy |
| :---: | :--- | :--- |
| **Cluster 1: Target VIPs** | High Annual Income + High Spending Score | Exclusive product launches, VIP loyalty programs |
| **Cluster 2: Cautious Affluent** | High Annual Income + Low Spending Score | Value propositions, quality assurance, premium promotions |
| **Cluster 3: Young Spenders** | Lower Annual Income + High Spending Score | Trend-driven sales, social commerce discounts |
| **Cluster 4: Standard Budget** | Moderate/Low Income + Balanced Spending | Bulk deals, everyday discount promotions |

> These cohort names are an interpretation. The analysis does not compute per-cluster averages of Age, Income or Spending Score, so which numeric K-Means label corresponds to which profile has not been checked against the data.

### Results from the analysis

| | 2D PCA run | 3D PCA run |
| :--- | :---: | :---: |
| Variance explained per component | 33.69%, 26.23% | 33.69%, 26.23%, 23.26% |
| Total variance retained | 59.92% | 83.18% |
| WCSS for K = 1 / 2 / 3 / 4 / 5 | 479.4 / 272.2 / 193.2 / 126.3 / 107.2 | 665.5 / 454.3 / 342.9 / 272.8 / 236.7 |

K-Means (`k-means++`, `random_state=42`) is fit on the PCA projections with K = 4 in both runs. Values are taken from the printed outputs in the PDF report.

```mermaid
flowchart LR
    Shoppers["Shopper Records<br/>(Age, Income, Spending)"] --> PCA["Standardization &<br/>PCA Dimensionality Reduction"]
    PCA --> Elbow["Elbow Method WCSS<br/>(Optimal K = 4)"]
    Elbow --> Segments["4 Distinct Cohorts<br/>(VIPs, Cautious, Young, Budget)"]
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/kmeans-customer-segmentation.git
cd kmeans-customer-segmentation

# Install dependencies
pip install -r requirements.txt
```

### Dataset

The analysis uses the [Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) from Kaggle (`Mall_Customers.csv`, 200 rows: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`). It is not included in this repository; download it from Kaggle and place it next to your notebook.

### Files

The repository contains the exported analysis, [`kmeans_customer_segmentation.pdf`](kmeans_customer_segmentation.pdf), with the full code, the elbow plots and the 2D/3D cluster visualizations. The source notebook itself is not included.

### Known limitations

- The 2D clustering runs on two principal components that keep only about 60% of the variance; clustering the four standardized features directly (or the 3D projection, about 83%) would discard less information.
- The one-hot `Gender` column is standardized and clustered together with the continuous features, so gender has as much influence on the distances as income or spending score.
- K = 4 is chosen visually from the elbow plot; no silhouette score or other cluster-quality metric is reported.

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
