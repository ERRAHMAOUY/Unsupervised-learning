# 🔎 Unsupervised Learning Task: K-means and Mean Shift on the Glass Dataset

Clustering analysis in **Python** (scikit-learn) on the **glass** dataset from OpenML. The project compares two clustering algorithms, **K-means** and **Mean Shift**, and studies how the number of clusters and the bandwidth affect the clustering error (MSE).

- **Author:** Brahim Er-Rahmaouy
- **Environment:** Google Colab / Jupyter Notebook
- **Language:** Python 3

---

## 📌 Objectives

1. Load the *glass* dataset with `fetch_openml`.
2. Run **K-means** for K = 2, …, 10 and plot the Mean Squared Error (MSE) for each K to look for an "elbow".
3. Run **Mean Shift** with several bandwidths and plot both the MSE and the number of discovered clusters for each bandwidth.

---

## 🗂️ Dataset

The *glass* dataset (OpenML) contains physical and chemical measurements of glass samples (refractive index and oxide contents). It is loaded directly from OpenML, so **no local file is needed**:

```python
from sklearn.datasets import fetch_openml

glass = fetch_openml('glass')
glassX = glass.data     # features
glassy = glass.target   # glass type (not used for clustering)
```

> OpenML has several active versions of this dataset; scikit-learn returns version 1 by default.

---

## 📁 Repository structure

```
Unsupervised-Learning-Task/
├── Unsupervised_learning_task__second_call_.pdf   # Exported report
├── Unsupervised_learning_task.ipynb               # Notebook with the code
└── README.md
```

---

## ⚙️ Requirements

- Python ≥ 3.8
- Packages:

```bash
pip install numpy scikit-learn matplotlib
```

The notebook also contains Colab-specific cells (mounting Google Drive, installing TeX Live/pandoc and exporting to PDF with `nbconvert`). They are only needed to generate the PDF and can be skipped when running locally.

---

## ▶️ How to run

```bash
git clone https://github.com/ERRAHMAOUY/Unsupervised-Learning-Task.git
cd Unsupervised-Learning-Task
jupyter notebook
```

Open the notebook and run all cells, or upload it to [Google Colab](https://colab.research.google.com/).

---

## 🔍 Methodology and results

### 1. K-means (K = 2 to 10)

For each K, a `KMeans(n_clusters=k, random_state=42)` model is fitted and the MSE between every sample and the centroid of its cluster is computed:

```python
mse = mean_squared_error(glassX, kmeans.cluster_centers_[kmeans.labels_])
```

The MSE decreases monotonically as K grows (approximate values read from the plot):

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|----|
| MSE | 0.43 | 0.31 | 0.26 | 0.21 | 0.17 | 0.15 | 0.14 | 0.13 | 0.12 |

The curve drops quickly up to K ≈ 3 and flattens progressively from K ≈ 6–7, so the "elbow" is not sharp. A value of K between 3 and 6 is a reasonable choice.

### 2. Mean Shift (different bandwidths)

`MeanShift(bandwidth=...)` is run for bandwidths 0.1, 0.5, 1.0 and 2.0:

| Bandwidth | MSE | Clusters (approx.) |
|-----------|-----|--------------------|
| 0.1 | 4.13 × 10⁻⁶ | ~210 |
| 0.5 | 0.0166 | ~70 |
| 1.0 | 0.0507 | ~35 |
| 2.0 | 0.1282 | ~17 |

- A **small bandwidth** creates almost one cluster per sample (MSE ≈ 0, which is a degenerate solution).
- A **larger bandwidth** merges points into fewer clusters, so the MSE increases.
- Unlike K-means, Mean Shift does not need the number of clusters in advance, but the result depends strongly on the bandwidth.

---

## ✅ Conclusions

- In K-means, increasing K always lowers the MSE, so the best K must be chosen by looking at where the improvement levels off (elbow), not at the minimum error.
- In Mean Shift, bandwidth and number of clusters are inversely related, and the MSE is only meaningful when compared at a similar number of clusters.
- None of the bandwidths tested gives a small number of clusters comparable with the K-means range (2–10) except, approximately, larger ones; a wider bandwidth grid (e.g. 2–10, or using `estimate_bandwidth`) would be needed to compare both methods fairly.

---

## 👤 Author

**Brahim Er-Rahmaouy**: [@ERRAHMAOUY](https://github.com/ERRAHMAOUY)
