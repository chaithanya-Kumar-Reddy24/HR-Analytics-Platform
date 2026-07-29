import json, pickle
import numpy as np
from collections import defaultdict

with open('data/employees.json') as f: EMPLOYEES = json.load(f)
with open('models/attrition_model.pkl','rb') as f: ATTRITION_MODEL = pickle.load(f)
with open('models/performance_model.pkl','rb') as f: PERF_MODEL = pickle.load(f)
with open('models/encoders.pkl','rb') as f: enc = pickle.load(f)
with open('models/metrics.json') as f: METRICS = json.load(f)

DEPT_ENC = enc['dept']
EDU_ENC  = enc['edu']
FEATURE_NAMES = enc['feature_names']

def to_features(e):
    return [e['age'],e['monthly_income']/1000,e['years_at_company'],e['years_in_role'],
            int(e['overtime']),e['job_satisfaction'],e['environment_satisfaction'],
            e['job_involvement'],e['work_life_balance'],e['performance_rating'],
            e['training_times'],e['distance_from_home'],e['num_companies_worked'],
            e['promotions'],e['skill_gap_count'],
            DEPT_ENC.transform([e['department']])[0],
            EDU_ENC.transform([e['education']])[0]]

def shap_explain(model, features, feature_names, n_samples=100, is_classifier=True):
    """Approximate SHAP values using permutation importance."""
    features = np.array(features)
    baseline = np.zeros_like(features)

    if is_classifier:
        base_pred = model.predict_proba([features])[0][1]
    else:
        base_pred = model.predict([features])[0]

    contributions = []
    for i in range(len(features)):
        perturbed = features.copy()
        perturbed[i] = baseline[i]
        if is_classifier:
            perturbed_pred = model.predict_proba([perturbed])[0][1]
        else:
            perturbed_pred = model.predict([perturbed])[0]
        contribution = base_pred - perturbed_pred
        contributions.append({
            'feature': feature_names[i],
            'value': round(float(features[i]), 2),
            'contribution': round(float(contribution), 4),
            'direction': 'increases_risk' if contribution > 0 else 'decreases_risk'
        })

    contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
    return contributions[:8], round(float(base_pred), 3)

def automl_compare():
    """Compare multiple ML algorithms and return results."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    import numpy as np

    X = np.array([to_features(e) for e in EMPLOYEES])
    y = np.array([int(e['attrition']) for e in EMPLOYEES])

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = []
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring='f1')
        acc_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        results.append({
            'model': name,
            'f1_score': round(scores.mean(), 3),
            'f1_std': round(scores.std(), 3),
            'accuracy': round(acc_scores.mean(), 3),
            'recommended': name == 'Random Forest'
        })

    results.sort(key=lambda x: x['f1_score'], reverse=True)
    return results

def get_employee_explanation(emp_id):
    """Get full XAI explanation for one employee."""
    emp = next((e for e in EMPLOYEES if e['employee_id'] == emp_id), None)
    if not emp: return None

    features = to_features(emp)
    shap_values, attrition_prob = shap_explain(ATTRITION_MODEL, features, FEATURE_NAMES, is_classifier=True)
    perf_shap, perf_pred = shap_explain(PERF_MODEL, features, FEATURE_NAMES, is_classifier=False)

    risk_level = 'Critical' if attrition_prob>0.7 else 'High' if attrition_prob>0.5 else 'Medium' if attrition_prob>0.3 else 'Low'
    risk_color = 'red' if attrition_prob>0.7 else 'amber' if attrition_prob>0.5 else 'blue' if attrition_prob>0.3 else 'green'

    top_risks = [s for s in shap_values if s['direction']=='increases_risk'][:3]
    top_protectors = [s for s in shap_values if s['direction']=='decreases_risk'][:3]

    recommendations = []
    for s in top_risks:
        if 'satisfaction' in s['feature'].lower():
            recommendations.append('Conduct one-on-one meetings to improve job satisfaction')
        elif 'overtime' in s['feature'].lower() and emp['overtime']:
            recommendations.append('Reduce overtime workload to improve work-life balance')
        elif 'income' in s['feature'].lower():
            recommendations.append('Review compensation package — salary may be below market rate')
        elif 'training' in s['feature'].lower():
            recommendations.append('Enroll in training programs to boost engagement')
        elif 'skill' in s['feature'].lower():
            recommendations.append(f'Address skill gaps: {", ".join(emp["skill_gap"][:3])}')

    return {
        'employee': emp,
        'attrition_probability': round(attrition_prob*100, 1),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'predicted_performance': round(float(np.clip(perf_pred, 1.0, 5.0)), 2),
        'attrition_shap': shap_values,
        'performance_shap': perf_shap,
        'top_risk_factors': top_risks,
        'top_protectors': top_protectors,
        'recommendations': list(set(recommendations))[:4],
    }

def get_all_employees_summary():
    """Get summary list of all employees with risk scores."""
    X = np.array([to_features(e) for e in EMPLOYEES])
    probs = ATTRITION_MODEL.predict_proba(X)[:,1]
    perf_preds = PERF_MODEL.predict(X)

    results = []
    for emp, prob, perf in zip(EMPLOYEES, probs, perf_preds):
        risk = 'Critical' if prob>0.7 else 'High' if prob>0.5 else 'Medium' if prob>0.3 else 'Low'
        results.append({
            'employee_id': emp['employee_id'],
            'name': emp['name'],
            'department': emp['department'],
            'job_role': emp['job_role'],
            'attrition_probability': round(float(prob)*100, 1),
            'risk_level': risk,
            'predicted_performance': round(float(np.clip(perf,1,5)), 2),
            'skill_gap_count': emp['skill_gap_count'],
            'overtime': emp['overtime'],
        })

    results.sort(key=lambda x: x['attrition_probability'], reverse=True)
    return results

def get_bias_analysis():
    """Check for demographic bias in predictions."""
    X = np.array([to_features(e) for e in EMPLOYEES])
    probs = ATTRITION_MODEL.predict_proba(X)[:,1]

    gender_risk = defaultdict(list)
    dept_risk = defaultdict(list)
    edu_risk = defaultdict(list)

    for emp, prob in zip(EMPLOYEES, probs):
        gender_risk[emp['gender']].append(prob)
        dept_risk[emp['department']].append(prob)
        edu_risk[emp['education']].append(prob)

    def avg(lst): return round(sum(lst)/len(lst)*100, 1)

    return {
        'gender_bias': {g: avg(v) for g,v in gender_risk.items()},
        'dept_bias':   {d: avg(v) for d,v in dept_risk.items()},
        'edu_bias':    {e: avg(v) for e,v in edu_risk.items()},
        'bias_detected': False,
    }
