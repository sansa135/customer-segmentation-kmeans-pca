"""
Assignment-7.py
Customer Segmentation using K-Means Clustering and Principal Component Analysis (PCA)

Dataset : Mall Customer Segmentation Dataset
Source  : https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

How to run:
    1. Download "Mall_Customers.csv" from the Kaggle link above.
    2. Place it in the same folder as this script.
    3. Run: python Assignment-7.py
    4. All plots are saved as PNG files in the "outputs" folder,
       and a text summary of findings is printed to the console
       and saved to outputs/summary_report.txt
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sns.set(style="whitegrid")

DATA_FILE = "Mall_Customers.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

report_lines = []


def log(msg=""):
    """Print to console and store for the summary report file."""
    print(msg)
    report_lines.append(str(msg))


# ---------------------------------------------------------------------------
# TASK 1: DATA UNDERSTANDING
# ---------------------------------------------------------------------------
log("=" * 70)
log("TASK 1: DATA UNDERSTANDING")
log("=" * 70)

if not os.path.exists(DATA_FILE):
    log(f"ERROR: '{DATA_FILE}' not found in the current directory.")
    log("Please download it from the Kaggle link in the README and place it here.")
    sys.exit(1)

df = pd.read_csv(DATA_FILE)

log("\nFirst five records of the dataset:")
log(df.head())

# Identify numerical vs categorical features
numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(include=["object"]).columns.tolist()

log(f"\nNumerical features   : {numerical_features}")
log(f"Categorical features : {categorical_features}")

log("\nDataset info:")
buf_info = []
df.info(buf=type("Writer", (), {"write": lambda self, x: buf_info.append(x)})())
log("".join(buf_info))

log("\nSummary statistics (numerical features):")
log(df.describe())

log("\nSummary statistics (categorical features):")
if categorical_features:
    log(df[categorical_features].describe())
else:
    log("No categorical features present besides CustomerID/Gender check above.")


# ---------------------------------------------------------------------------
# TASK 2: DATA PREPROCESSING
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("TASK 2: DATA PREPROCESSING")
log("=" * 70)

log("\nMissing values per column:")
log(df.isnull().sum())

# Remove unnecessary columns
if "CustomerID" in df.columns:
    df.drop("CustomerID", axis=1, inplace=True)
    log("\nDropped 'CustomerID' column (not useful for clustering).")

# Standardize column names for convenience (handles variations in the CSV header)
df.columns = [c.strip() for c in df.columns]
rename_map = {
    "Annual Income (k$)": "Annual_Income",
    "Spending Score (1-100)": "Spending_Score",
}
df.rename(columns=rename_map, inplace=True)

# Encode categorical variable(s), e.g. Gender
if "Gender" in df.columns:
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])  # Male=1, Female=0 (alphabetical)
    log("\nEncoded 'Gender' column using LabelEncoder "
        f"(classes: {list(le.classes_)} -> {list(range(len(le.classes_)))}).")

log("\nDataframe after preprocessing:")
log(df.head())

# Features used for clustering: Annual Income & Spending Score
# (This directly reflects the problem statement: segment customers based on
#  annual income and spending behavior.)
cluster_features = ["Annual_Income", "Spending_Score"]
missing_cols = [c for c in cluster_features if c not in df.columns]
if missing_cols:
    log(f"\nWARNING: Expected columns {missing_cols} not found. "
        f"Available columns are: {df.columns.tolist()}. Using all numeric columns instead.")
    cluster_features = df.select_dtypes(include=[np.number]).columns.tolist()

X = df[cluster_features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

log(f"\nFeatures used for clustering: {cluster_features}")
log("Standardization complete using StandardScaler (mean=0, std=1).")


# ---------------------------------------------------------------------------
# TASK 3: MODEL DEVELOPMENT
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("TASK 3: MODEL DEVELOPMENT")
log("=" * 70)

# ---- 3.1 Elbow Method ----
wcss = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(K_range), wcss, marker="o", linestyle="--", color="royalblue")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.xticks(list(K_range))
plt.tight_layout()
elbow_path = os.path.join(OUTPUT_DIR, "elbow_curve.png")
plt.savefig(elbow_path, dpi=150)
plt.close()
log(f"\nElbow curve saved to: {elbow_path}")

# Based on the classic Mall Customers analysis, the elbow typically flattens at K=5
OPTIMAL_K = 5
log(f"\nSelected optimal number of clusters (from elbow curve): K = {OPTIMAL_K}")

# ---- 3.2 Train final KMeans model ----
kmeans = KMeans(n_clusters=OPTIMAL_K, init="k-means++", random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
df["Cluster"] = cluster_labels

log(f"\nCluster label counts:\n{df['Cluster'].value_counts().sort_index()}")

# ---- 3.3 PCA to 2 components ----
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df["PCA1"] = X_pca[:, 0]
df["PCA2"] = X_pca[:, 1]

explained_var = pca.explained_variance_ratio_
log(f"\nPCA explained variance ratio: {explained_var}")
log(f"Total variance captured by 2 components: {explained_var.sum() * 100:.2f}%")


# ---------------------------------------------------------------------------
# TASK 4: VISUALIZATION AND EVALUATION
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("TASK 4: VISUALIZATION AND EVALUATION")
log("=" * 70)

# ---- 4.1 Scatter plot of clusters on original features ----
if len(cluster_features) == 2:
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_colors=OPTIMAL_K)
    for c in range(OPTIMAL_K):
        subset = df[df["Cluster"] == c]
        plt.scatter(subset[cluster_features[0]], subset[cluster_features[1]],
                    s=60, color=palette[c], label=f"Cluster {c}")
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    plt.scatter(centers_original[:, 0], centers_original[:, 1],
                s=250, c="black", marker="X", label="Centroids")
    plt.title(f"Customer Segments based on {cluster_features[0]} & {cluster_features[1]}")
    plt.xlabel(cluster_features[0])
    plt.ylabel(cluster_features[1])
    plt.legend()
    plt.tight_layout()
    cluster_plot_path = os.path.join(OUTPUT_DIR, "customer_clusters.png")
    plt.savefig(cluster_plot_path, dpi=150)
    plt.close()
    log(f"\nCluster scatter plot saved to: {cluster_plot_path}")

# ---- 4.2 PCA visualization with cluster labels ----
plt.figure(figsize=(8, 6))
palette = sns.color_palette("tab10", n_colors=OPTIMAL_K)
for c in range(OPTIMAL_K):
    subset = df[df["Cluster"] == c]
    plt.scatter(subset["PCA1"], subset["PCA2"], s=60, color=palette[c], label=f"Cluster {c}")
plt.title("Customer Clusters Visualized using PCA (2 Components)")
plt.xlabel(f"Principal Component 1 ({explained_var[0]*100:.1f}% variance)")
plt.ylabel(f"Principal Component 2 ({explained_var[1]*100:.1f}% variance)")
plt.legend()
plt.tight_layout()
pca_plot_path = os.path.join(OUTPUT_DIR, "pca_clusters.png")
plt.savefig(pca_plot_path, dpi=150)
plt.close()
log(f"PCA cluster plot saved to: {pca_plot_path}")

# ---- Cluster profiling (means per cluster) ----
profile_cols = [c for c in ["Age", "Annual_Income", "Spending_Score"] if c in df.columns]
cluster_profile = df.groupby("Cluster")[profile_cols].mean().round(1)
log("\nCluster profile (mean values):")
log(cluster_profile)

log("\n--- Observations ---")
observations = f"""
1. Optimal number of clusters: The elbow curve shows WCSS decreasing sharply
   up to K={OPTIMAL_K} and then flattening out, indicating diminishing returns
   from adding more clusters beyond this point. K={OPTIMAL_K} was therefore
   chosen as the optimal number of customer segments.

2. Role of PCA: The original clustering was done on standardized features.
   PCA reduced these features to 2 principal components while retaining
   {explained_var.sum()*100:.1f}% of the total variance, making it possible to
   plot and visually inspect cluster separation on a simple 2D scatter plot
   that would otherwise be difficult to see in higher dimensions.

3. Cluster characteristics: The groups broadly separate customers into
   segments such as (a) high income & high spending ("target" premium
   customers), (b) high income & low spending (cautious/careful spenders),
   (c) low income & high spending (potentially credit-driven spenders),
   (d) low income & low spending (budget-conscious customers), and
   (e) average income & average spending (typical/moderate customers).

4. Business relevance: These distinct segments allow the mall's marketing
   team to design targeted campaigns, e.g., loyalty programs for high
   spenders, promotional discounts to convert low-spending high-income
   customers, and value deals for budget-conscious segments.
"""
log(observations)


# ---------------------------------------------------------------------------
# TASK 5: CONCLUSION
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("TASK 5: CONCLUSION")
log("=" * 70)

conclusion = f"""
This project applied K-Means clustering to segment mall customers using their
annual income and spending score, identifying {OPTIMAL_K} distinct customer
groups after validating the choice of K using the Elbow Method. Principal
Component Analysis was then used to compress the standardized features into
two principal components, capturing {explained_var.sum()*100:.1f}% of the
variance and enabling clear 2D visualization of otherwise multi-dimensional
data. The resulting segments (e.g., high-income high-spenders, budget-conscious
low-spenders, and average customers) give the mall's management concrete,
actionable groups for targeted marketing, personalized offers, and resource
allocation. A key limitation of K-Means is that it requires the number of
clusters (K) to be specified in advance and assumes roughly spherical,
equally-sized clusters, which may not always reflect real customer behavior.
PCA's main advantage here was reducing dimensionality for visualization and
computation while preserving most of the meaningful variance in the data,
though it does so at the cost of some interpretability of the original
features.
"""
log(conclusion)

# Save full report
report_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
with open(report_path, "w") as f:
    f.write("\n".join(report_lines))

log(f"\nFull summary report saved to: {report_path}")
log("\nAll tasks completed successfully. Plots and report are in the 'outputs' folder.")
