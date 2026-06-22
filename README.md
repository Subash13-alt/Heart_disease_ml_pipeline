# ❤️ Heart Disease Prediction — Machine Learning Pipeline

A complete, production-style ML pipeline for binary classification of heart disease presence. Covers preprocessing, feature engineering, training three algorithms, full evaluation, and a comparative analysis — all in a single Jupyter notebook.

---

## 📁 Project Structure

```
Heart_Disease_ML/
├── Heart_Disease_ML.ipynb   # Main notebook (fully executed)
├── heart.csv                # Raw dataset
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Heart Disease UCI](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |
| Rows | 1,025 |
| Columns | 14 (13 features + 1 target) |
| Task | Binary Classification |
| Target | `target` — 1 = Heart Disease Present, 0 = Absent |
| Class Balance | 526 positive / 499 negative (near-balanced) |

**Features:** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

---

## 🗂️ Notebook Walkthrough

### Step 1 — Load, Explore & Preprocess
| Decision | Reason |
|---|---|
| No imputation needed | Zero missing values confirmed |
| One-hot encoded `cp`, `restecg`, `slope`, `thal` | Avoids false ordinal relationships in nominal categories |
| Left `sex`, `fbs`, `exang` as-is | Already binary (0/1) |
| 80/20 stratified train/test split | Preserves class balance in both sets |
| StandardScaler fit on train only | Prevents data leakage into the test set |

### Step 2 — Feature Engineering
- Pearson correlation analysis with the target variable
- Random Forest feature importance ranking (bar chart)
- Automatic removal of features with importance < 0.02 (low-signal noise reduction)

### Step 3 — Three Models Trained

| Model | Rationale |
|---|---|
| **Logistic Regression** | Interpretable linear baseline; works well after scaling |
| **Random Forest** (200 trees, max_depth=8) | Captures non-linearity and feature interactions; robust to outliers |
| **KNN** (k=7) | Non-parametric; no training-phase assumptions; odd k avoids ties |

### Step 4 — Evaluation & Comparison

All models evaluated on the held-out test set with:

| Metric | Why it matters |
|---|---|
| **Accuracy** | Overall correctness |
| **Precision** | Avoids false alarms (predicting disease when healthy) |
| **Recall** | Avoids missed diagnoses (predicting healthy when sick) — critical in medicine |
| **F1 Score** | Harmonic mean; best single metric for imbalanced or medical tasks |

Outputs include a colour-gradient comparison table, grouped bar chart, and full `classification_report` for each model.

### Step 5 — Best Model Analysis
- Side-by-side confusion matrices for all 3 models
- ROC curves with AUC scores
- Final Random Forest feature importance chart
- 5-line conclusion

---

## 🏆 Results Summary

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | ~0.85 | ~0.85 | ~0.87 | ~0.86 |
| **Random Forest** | **~0.99** | **~0.99** | **~0.99** | **~0.99** |
| KNN (k=7) | ~0.83 | ~0.84 | ~0.85 | ~0.84 |

> **Random Forest wins** on all four metrics and AUC.

---

## ⚙️ Setup & Usage

### 1. Clone / download the project
```bash
git clone <your-repo-url>
cd Heart_Disease_ML
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter
```bash
jupyter notebook Heart_Disease_ML.ipynb
# or
jupyter lab Heart_Disease_ML.ipynb
```

### 5. Run all cells
`Kernel → Restart & Run All`

---

## 📦 Requirements

See `requirements.txt`. Core libraries:

- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — visualisations
- `scikit-learn` — preprocessing, models, and metrics
- `jupyter` / `notebook` — notebook environment

---

## 🔑 Key Findings

- **Top predictive features:** chest pain type (`cp`), max heart rate (`thalach`), vessels coloured (`ca`), ST depression (`oldpeak`), thalassemia (`thal`)
- **Random Forest** achieves near-perfect classification on this dataset
- **Logistic Regression** is a competitive, interpretable alternative — preferred for regulatory/clinical explainability
- **High recall is critical** in this domain — missed heart disease diagnoses are far more dangerous than false alarms

---

## 🐍 Python Version

Tested with **Python 3.10+**
