# Module 2 — Workforce Analytics & Prediction
## Intelligent HR Analytics Platform

### Features
- **Attrition Prediction** — Random Forest classifier, 91% accuracy, risk levels (critical/high/medium/low)
- **Performance Forecasting** — Gradient Boosting Regressor, R²=0.63, department-wise projections
- **Skill Gap Analysis** — per-department missing skills, org-wide top gaps
- **Workforce Demand Forecasting** — 3-year hiring projections per department
- **Interactive Dashboard** — 5-tab UI with charts, tables, KPI cards, dept filter

---

### Setup

```bash
python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

# Step 1 — Generate synthetic dataset (or replace with real IBM HR CSV)
python generate_data.py

# Step 2 — Train ML models (saves to models/)
python train_models.py

# Step 3 — Run the app
python app.py
# Open http://localhost:5001
```

---

### Project Structure

```
module2/
├── app.py               # Flask API (5 endpoints)
├── analytics.py         # All analytics logic
├── train_models.py      # ML training script
├── generate_data.py     # Synthetic data generator
├── requirements.txt
├── data/
│   └── employees.json   # 500 employee records
├── models/
│   ├── attrition_model.pkl
│   ├── performance_model.pkl
│   ├── encoders.pkl
│   └── metrics.json
└── templates/
    └── index.html       # 5-tab dashboard
```

---

### ML Models

| Model | Algorithm | Target | Accuracy |
|-------|-----------|--------|----------|
| Attrition | Random Forest (200 trees) | Binary (left/stay) | 91% acc, F1=0.73 |
| Performance | Gradient Boosting | Score 1.0–5.0 | MAE=0.36, R²=0.63 |

### Top Attrition Features (SHAP-style importance)
1. Years at Company (33%)
2. Num Companies Worked (21%)
3. Years in Role (10%)
4. Promotions (8%)
5. Job Satisfaction (5%)

---

### Real Dataset
Replace `data/employees.json` with the IBM HR Analytics dataset from Kaggle:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

Map columns in `train_models.py` accordingly.

---

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| /api/overview | GET | KPIs, dept headcount, age dist |
| /api/attrition?dept=X | GET | Risk scores, risk distribution |
| /api/performance?dept=X | GET | Predicted scores, dept averages |
| /api/skill-gap | GET | Missing skills by dept |
| /api/forecast | GET | 3-year hiring projections |

---

### Integration
- Module 1 feeds parsed candidate profiles into employee onboarding
- Module 3 reads attrition/performance predictions → explains them with SHAP/LIME
- Module 4 uses all analytics as context for the RAG HR assistant
