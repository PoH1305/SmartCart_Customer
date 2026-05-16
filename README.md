# SmartCart Customer Segmentation

> *Know your customers. Group them smarter.*

A machine learning project that segments customers based on their demographic and purchasing behavior using clustering algorithms. Built on the `smartcart_customers.csv` dataset.

Retailers often struggle to understand the diverse needs of their customer base. SmartCart tackles this by applying unsupervised learning to real customer data — uncovering hidden groups based on spending habits, income, lifestyle, and demographics. The result: actionable customer profiles that can drive targeted marketing, personalized offers, and smarter business decisions.

---

## Overview

This project analyzes customer data to identify distinct groups using unsupervised learning. The pipeline covers data cleaning, feature engineering, dimensionality reduction, and clustering — helping understand customer profiles based on income, spending habits, age, and lifestyle.

---

## Project Structure

```
smartcart/
├── smartcart.ipynb          # Main notebook
└── smartcart_customers.csv  # Dataset (required)
```

---

## Requirements

Install dependencies before running the notebook:

```bash
pip install pandas matplotlib seaborn scikit-learn kneed
```

| Library | Purpose |
|--------|---------|
| `pandas` | Data manipulation |
| `matplotlib` / `seaborn` | Visualization |
| `scikit-learn` | Preprocessing, PCA, clustering, metrics |
| `kneed` | Elbow point detection for optimal K |

---

## Pipeline

### 1. Data Preprocessing
- Loads `smartcart_customers.csv`
- Fills missing `Income` values with the **median**

### 2. Feature Engineering
- Drops `ID` (not useful for modeling)
- Derives `Age` from `Year_Birth`
- Derives `Days_Customer` from `Dt_Customer` (days since joining)
- Aggregates individual product spend columns into a single `tot_Spending` feature
- Combines `Kidhome` and `Teenhome` into a single `Child` column
- Simplifies `Education` into three categories: `UnderGraduate`, `Graduate`, `PostGraduate`
- Simplifies `Marital_Status` into two categories: `Partner`, `Alone`

### 3. Outlier Detection & Removal
- Pairplot visualization for key features: `Income`, `Recency`, `Response`, `Age`, `tot_Spending`, `Child`
- Removes customers with `Income > 600,000` or `Age > 90`

### 4. Correlation Analysis
- Generates a heatmap of feature correlations on the cleaned dataset

### 5. Encoding
- One-Hot Encodes categorical columns: `Education`, `Marital_Status`
- Drops original categorical columns after encoding

### 6. Scaling
- Applies `StandardScaler` to normalize all features

### 7. Dimensionality Reduction (PCA)
- Reduces features to **4 principal components**
- Visualizes clusters in 2D and 3D PCA space

### 8. Optimal K Selection
- **Elbow Method** — plots WCSS over k=1–10, uses `KneeLocator` to find the elbow
- **Silhouette Score** — plots scores over k=2–10
- Combined dual-axis graph for visual comparison

### 9. Clustering
- **KMeans** — fitted with 3 clusters
- **Agglomerative Clustering** — fitted with 4 clusters using Ward linkage *(final model)*
- 3D scatter plots for both

### 10. Cluster Analysis
- Assigns cluster labels back to the cleaned dataframe
- Scatter plot of `Income` vs `tot_Spending` colored by cluster
- Summary table of mean feature values per cluster

---

## Usage

1. Place `smartcart_customers.csv` in the same directory as the notebook
2. Run all cells top to bottom in Jupyter Notebook or JupyterLab

```bash
jupyter notebook smartcart.ipynb
```

---

## Output

- Pairplot of key features
- Correlation heatmap
- Elbow + Silhouette combined graph
- 3D cluster visualizations (KMeans and Agglomerative)
- Income vs Spending scatter plot by cluster
- Per-cluster mean feature summary table
