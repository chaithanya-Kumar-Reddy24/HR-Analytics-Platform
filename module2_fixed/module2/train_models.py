"""
Train and save ML models for attrition prediction and performance forecasting.
Run once: python train_models.py
"""
import json, pickle, os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

def load_data():
    with open('data/employees.json') as f:
        return json.load(f)

def encode_features(employees):
    dept_enc   = LabelEncoder().fit(['Engineering','Sales','HR','Finance','Marketing','Operations','IT Support'])
    edu_enc    = LabelEncoder().fit(['High School','Bachelor','Master','PhD'])
    gender_enc = LabelEncoder().fit(['Male','Female','Non-binary'])

    features, attrition_labels, perf_labels = [], [], []
    for e in employees:
        feat = [
            e['age'],
            e['monthly_income'] / 1000,
            e['years_at_company'],
            e['years_in_role'],
            int(e['overtime']),
            e['job_satisfaction'],
            e['environment_satisfaction'],
            e['job_involvement'],
            e['work_life_balance'],
            e['performance_rating'],
            e['training_times'],
            e['distance_from_home'],
            e['num_companies_worked'],
            e['promotions'],
            e['skill_gap_count'],
            dept_enc.transform([e['department']])[0],
            edu_enc.transform([e['education']])[0],
        ]
        features.append(feat)
        attrition_labels.append(int(e['attrition']))
        perf_labels.append(e['performance_score'])

    return np.array(features), np.array(attrition_labels), np.array(perf_labels), {
        'dept': dept_enc, 'edu': edu_enc, 'gender': gender_enc
    }

FEATURE_NAMES = [
    'Age', 'Monthly Income (K)', 'Years at Company', 'Years in Role',
    'Overtime', 'Job Satisfaction', 'Env Satisfaction', 'Job Involvement',
    'Work-Life Balance', 'Performance Rating', 'Training Times',
    'Distance from Home', 'Num Companies', 'Promotions', 'Skill Gap Count',
    'Department', 'Education'
]

def train():
    employees = load_data()
    X, y_attr, y_perf, encoders = encode_features(employees)
    X_tr, X_te, ya_tr, ya_te, yp_tr, yp_te = train_test_split(
        X, y_attr, y_perf, test_size=0.2, random_state=42, stratify=y_attr
    )

    # --- Attrition classifier ---
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        class_weight='balanced', random_state=42
    )
    clf.fit(X_tr, ya_tr)
    y_pred = clf.predict(X_te)
    cv_scores = cross_val_score(clf, X, y_attr, cv=5, scoring='f1')
    print("=== Attrition Model ===")
    print(classification_report(ya_te, y_pred))
    print(f"CV F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Feature importances
    importances = dict(zip(FEATURE_NAMES, clf.feature_importances_.tolist()))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:8]
    print("Top features:", top_features)

    # --- Performance regressor ---
    reg = GradientBoostingRegressor(
        n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
    )
    reg.fit(X_tr, yp_tr)
    yp_pred = reg.predict(X_te)
    mae = mean_absolute_error(yp_te, yp_pred)
    r2  = r2_score(yp_te, yp_pred)
    print(f"\n=== Performance Model ===")
    print(f"MAE: {mae:.3f}  R²: {r2:.3f}")

    # Save everything
    os.makedirs('models', exist_ok=True)
    with open('models/attrition_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    with open('models/performance_model.pkl', 'wb') as f:
        pickle.dump(reg, f)
    with open('models/encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)

    metrics = {
        'attrition': {
            'cv_f1': round(cv_scores.mean(), 3),
            'cv_f1_std': round(cv_scores.std(), 3),
            'feature_importances': importances,
            'top_features': top_features
        },
        'performance': {
            'mae': round(mae, 3),
            'r2': round(r2, 3)
        }
    }
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("\nModels saved to models/")
    return metrics

if __name__ == '__main__':
    train()
