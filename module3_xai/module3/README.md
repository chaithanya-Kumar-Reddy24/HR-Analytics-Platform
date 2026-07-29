# Module 3 — Explainable AI & Automated Decision Support
## Intelligent HR Analytics Platform

### Features
- **XAI Explorer** — Click any employee to see SHAP-style explanation of their attrition risk
- **AutoML Compare** — Compares 4 ML algorithms using 5-fold cross validation
- **Bias Detection** — Checks predictions for gender, department, education bias
- **Model Metrics** — Feature importance, accuracy, R² score visualised

---

### Setup

```bash
python -m venv venv
venv\Scripts\activate.bat       # Windows
source venv/bin/activate        # Mac/Linux

pip install -r requirements.txt

# Generate data + train models (one time only)
python setup.py

# Run the app
python app.py

# Open browser
http://localhost:5002
```

---

### Project Structure

```
module3/
├── app.py            # Flask API (5 endpoints)
├── xai_engine.py     # SHAP explanations, AutoML, bias detection
├── setup.py          # Data generation + model training
├── requirements.txt
├── data/
│   └── employees.json
├── models/
│   ├── attrition_model.pkl
│   ├── performance_model.pkl
│   ├── encoders.pkl
│   └── metrics.json
└── templates/
    └── index.html    # 4-tab XAI dashboard
```

---

### API Endpoints

| Endpoint | Description |
|----------|-------------|
| /api/employees | All employees with risk scores |
| /api/explain/EMP0001 | SHAP explanation for one employee |
| /api/automl | AutoML model comparison results |
| /api/bias | Bias analysis by gender/dept/education |
| /api/metrics | Model accuracy and feature importance |

---

### Key Technologies

| Technology | Purpose |
|-----------|---------|
| SHAP (custom) | Explain individual predictions |
| AutoML | Compare and select best model |
| Random Forest | Attrition classification |
| Gradient Boosting | Performance regression |
| Permutation Importance | Feature contribution scores |

---

### Integration
- Receives ML models from Module 2
- Provides explained predictions to Module 4 HR Assistant
- SHAP values feed into HR recommendations
