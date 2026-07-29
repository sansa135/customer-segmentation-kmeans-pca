# Customer Segmentation using K-Means Clustering and PCA

## Objective
A shopping mall wants to divide its customers into distinct groups based on
their **annual income** and **spending behavior** so that the management team
can design targeted marketing campaigns. This project builds a **K-Means
clustering** model to segment customers and applies **Principal Component
Analysis (PCA)** to visualize those clusters in two dimensions.

## Dataset
- **Name:** Mall Customer Segmentation Dataset
- **Source (Kaggle):** https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
- **Note:** The dataset is **not included** in this repository. Please
  download `Mall_Customers.csv` from the Kaggle link above and place it in
  the same folder as `Assignment-7.py` before running the script.
- **Features:** `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`,
  `Spending Score (1-100)`

## Libraries Used
- `pandas` – data loading and manipulation
- `numpy` – numerical operations
- `matplotlib` – plotting (Elbow curve, cluster scatter plots)
- `seaborn` – styled visualizations
- `scikit-learn` – `StandardScaler`, `LabelEncoder`, `KMeans`, `PCA`

Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Methodology
1. **Data Understanding**
   - Loaded the dataset with Pandas and inspected the first five records.
   - Identified numerical features (`Age`, `Annual Income`, `Spending Score`)
     and the categorical feature (`Gender`).
   - Reviewed dataset info and summary statistics.

2. **Data Preprocessing**
   - Checked for missing values (none found in the standard dataset).
   - Dropped the `CustomerID` column since it carries no clustering signal.
   - Encoded the categorical `Gender` column using `LabelEncoder`.
   - Standardized `Annual Income` and `Spending Score` using `StandardScaler`
     so that both features contribute equally to distance calculations.

3. **Model Development**
   - Used the **Elbow Method** (WCSS vs. K, for K = 1 to 10) to identify the
     optimal number of clusters.
   - Selected **K = 5** based on where the elbow curve flattens.
   - Trained the final `KMeans` model and assigned a cluster label to every
     customer.
   - Applied **PCA** to reduce the standardized features to 2 principal
     components for visualization.

4. **Visualization and Evaluation**
   - Plotted the Elbow Curve.
   - Plotted a scatter chart of customers colored by cluster on the original
     `Annual Income` vs. `Spending Score` axes, with centroids marked.
   - Plotted the same clusters projected onto the 2 PCA components.
   - Generated cluster profiles (mean Age, Income, Spending Score per
     cluster) to characterize each segment.

5. **Conclusion**
   - Summarized key findings, business applications, one limitation of
     K-Means, and one advantage of PCA.

## Results
Running `Assignment-7.py` produces the following in the `outputs/` folder:
- `elbow_curve.png` – WCSS vs. number of clusters (K)
- `customer_clusters.png` – customer segments plotted on Annual Income vs.
  Spending Score, with centroids
- `pca_clusters.png` – customer segments visualized on the 2 PCA components
- `summary_report.txt` – full console output, including dataset info,
  summary statistics, cluster profiles, observations, and conclusion

Typical segments identified (K = 5):
| Segment | Income | Spending | Description |
|---|---|---|---|
| Cluster A | High | High | Premium "target" customers |
| Cluster B | High | Low | Cautious, high-earning spenders |
| Cluster C | Low | High | Credit-driven / impulsive spenders |
| Cluster D | Low | Low | Budget-conscious customers |
| Cluster E | Average | Average | Typical, moderate customers |

## Conclusion
K-Means clustering combined with PCA successfully segmented mall customers
into 5 meaningful groups based on income and spending behavior. These
segments give the mall's marketing team concrete, actionable customer
profiles for designing personalized promotions, loyalty programs, and
resource allocation strategies. One limitation of K-Means is that the number
of clusters (K) must be chosen in advance and it assumes roughly spherical,
similarly-sized clusters, which may not always match real-world customer
behavior. PCA's key advantage is that it reduces high-dimensional, correlated
features into a small number of components while retaining most of the
variance, making it easy to visualize and interpret cluster separation in
two dimensions.

## How to Run
```bash
python Assignment-7.py
```
Ensure `Mall_Customers.csv` (downloaded from the Kaggle link above) is in
the same directory as the script.
