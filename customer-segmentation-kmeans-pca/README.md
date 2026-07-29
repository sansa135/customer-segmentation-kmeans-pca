# Customer Segmentation using K-Means Clustering and PCA

A shopping mall wants to divide its customers into groups based on annual income and spending
behavior, so its management can run targeted marketing campaigns. This project builds a
K-Means clustering model to segment customers and applies Principal Component Analysis (PCA)
to visualize the clusters in two dimensions.

## Dataset

Mall Customer Segmentation Dataset (Kaggle):
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

`Mall_Customers.csv` — 200 records with columns:
- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

## Project Structure

```
customer-segmentation-kmeans-pca/
├── Customer_Segmentation_KMeans_PCA.ipynb   # Main analysis notebook (all tasks)
├── Mall_Customers.csv                        # Dataset
├── requirements.txt                          # Python dependencies
├── elbow_curve.png                            # Elbow method plot
├── cluster_scatter.png                        # Income vs Spending Score clusters
├── pca_clusters.png                           # PCA 2D cluster visualization
└── README.md
```

## Tasks Covered

1. **Data Understanding** — load data, inspect features, summary statistics.
2. **Data Preprocessing** — missing value check, drop `CustomerID`, encode `Gender`,
   standardize numerical features with `StandardScaler`.
3. **Model Development** — Elbow Method to pick optimal K, train K-Means, assign cluster
   labels, apply PCA to reduce features to 2 components.
4. **Visualization & Evaluation** — elbow curve, cluster scatter plot, PCA visualization,
   and written observations.
5. **Conclusion** — key findings, business applications, a K-Means limitation, and a PCA
   advantage.

## How to Run

```bash
git clone <your-repo-url>
cd customer-segmentation-kmeans-pca
pip install -r requirements.txt
jupyter notebook Customer_Segmentation_KMeans_PCA.ipynb
```

## Key Results

- Optimal number of clusters (via Elbow Method): **K = 5**
- Features used for clustering: `Age`, `Annual Income (k$)`, `Spending Score (1-100)`
  (standardized)
- PCA reduces the standardized features to 2 principal components for visualization

## Tech Stack

- Python
- pandas, numpy
- scikit-learn (`KMeans`, `PCA`, `StandardScaler`, `LabelEncoder`)
- matplotlib, seaborn

## License

For educational/assignment purposes.
