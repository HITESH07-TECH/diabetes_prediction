# Diabetes Prediction with Explainable AI (XAI)

A diabetes risk prediction system built on the Pima Indians Diabetes Database (768 records).
Combines a Random Forest classifier with SHAP and LIME explanations, served via a Streamlit web app.

---

## Project Structure

```
diabetes_xai_project/ ← git root
├── streamlit_app.py # Streamlit web app
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│ ├── diabetes_raw.csv # Raw Pima Indians dataset
│ ├── train_data.csv # Training split (used by LIME background)
│ ├── val_data.csv
│ ├── test_data.csv
│ └── scaler.pkl # Fitted RobustScaler
├── models/
│ ├── best_model.pkl # Trained Random Forest (loaded by app)
│ ├── random_forest.pkl
│ ├── logistic_regression.pkl
│ ├── naive_bayes.pkl
│ ├── svm.pkl
│ ├── k_nearest_neighbors.pkl
│ ├── xgboost.pkl
│ ├── voting_ensemble.pkl
│ ├── stacking_ensemble.pkl
│ ├── evaluation_results.pkl
│ ├── model_metadata.pkl
│ └── threshold.pkl
├── notebooks/
│ ├── 01_data_preprocessing.ipynb
│ ├── 02_eda.ipynb
│ ├── 03_model_training.ipynb
│ ├── 04_model_evaluation.ipynb
│ └── 05_xai_explanations.ipynb
├── utils/
│ ├── data_utils.py # Feature engineering and preprocessing
│ ├── model_utils.py # Model training and evaluation helpers
│ ├── xai_utils.py # SHAP and LIME explanation utilities
│ └── visualization_utils.py # Plotting helpers
└── graphs/ # Exported plots from notebooks
```

---

## Setup

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd diabetes_xai_project

# 2. Create and activate virtual environment
python3 -m venv .venv # macOS / Linux
python -m venv .venv # Windows

source .venv/bin/activate # macOS / Linux
.venv\Scripts\activate # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Deactivate when done
deactivate
```

---

## Running the Streamlit App

**macOS / Linux**
```bash
streamlit run streamlit_app.py
```

**Windows**
```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

Enter patient measurements and click **Predict** to get:
- Diabetes probability with confidence score
- **SHAP** waterfall plot + feature contribution table
- **LIME** bar chart + feature contribution table

---

## Running the Notebooks

**macOS / Linux**
```bash
.venv/bin/python -m ipykernel install --user --name=diabetes_venv
.venv/bin/jupyter notebook
```

**Windows**
```bash
.venv\Scripts\python -m ipykernel install --user --name=diabetes_venv
.venv\Scripts\jupyter notebook
```

Run in numerical order (01 → 05) — each notebook depends on outputs from the previous one.

| Notebook | Description |
|---|---|
| `01_data_preprocessing` | Load raw data, handle missing values, engineer features, fit and save scaler |
| `02_eda` | Visualise distributions, correlations, and class balance |
| `03_model_training` | Train Random Forest and other classifiers, save best model |
| `04_model_evaluation` | Accuracy, precision, recall, ROC-AUC, confusion matrix |
| `05_xai_explanations` | Global SHAP summary, individual SHAP waterfall, LIME explanations |

> **Note:** If you edit any file in `utils/`, restart the notebook kernel before re-running cells.

---

## Model

- **Algorithm:** Random Forest classifier
- **Dataset:** Pima Indians Diabetes Database (768 samples, 8 raw features)
- **Engineered features:** `Glucose_BMI`, `Age_Risk`, `Insulin_Glucose_Ratio` (total: 11 features)
- **Preprocessing:** RobustScaler (fitted on training data, saved to `data/scaler.pkl`)
- **Validation accuracy:** 87.9%

---

## XAI Techniques

| Method | Scope | What it shows |
|---|---|---|
| SHAP (TreeExplainer) | Per-prediction | How much each feature pushed the prediction up or down relative to the base rate |
| LIME (LimeTabularExplainer) | Per-prediction | Local linear approximation — which feature ranges drove this specific prediction |
| Feature importance | Global | Overall feature ranking from the Random Forest |
| Partial dependence plots | Global | How the predicted probability changes as a single feature varies |

---

> Research prototype — not intended for clinical diagnosis.
