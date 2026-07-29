import json, pickle
import numpy as np
from collections import Counter, defaultdict

# Load data + models once
with open('data/employees.json') as f:
    EMPLOYEES = json.load(f)

with open('models/attrition_model.pkl','rb') as f:
    ATTRITION_MODEL = pickle.load(f)

with open('models/performance_model.pkl','rb') as f:
    PERF_MODEL = pickle.load(f)

with open('models/encoders.pkl','rb') as f:
    ENCODERS = pickle.load(f)

with open('models/metrics.json') as f:
    MODEL_METRICS = json.load(f)

DEPT_ENC   = ENCODERS['dept']
EDU_ENC    = ENCODERS['edu']
FEATURE_NAMES = [
    'Age','Monthly Income (K)','Years at Company','Years in Role',
    'Overtime','Job Satisfaction','Env Satisfaction','Job Involvement',
    'Work-Life Balance','Performance Rating','Training Times',
    'Distance from Home','Num Companies','Promotions','Skill Gap Count',
    'Department','Education'
]

def employee_to_features(e):
    return [
        e['age'], e['monthly_income']/1000,
        e['years_at_company'], e['years_in_role'],
        int(e['overtime']),
        e['job_satisfaction'], e['environment_satisfaction'],
        e['job_involvement'], e['work_life_balance'],
        e['performance_rating'], e['training_times'],
        e['distance_from_home'], e['num_companies_worked'],
        e['promotions'], e['skill_gap_count'],
        DEPT_ENC.transform([e['department']])[0],
        EDU_ENC.transform([e['education']])[0],
    ]

# ── 1. OVERVIEW DASHBOARD ─────────────────────────────────────────────────────
def get_overview():
    total = len(EMPLOYEES)
    attrition_count = sum(1 for e in EMPLOYEES if e['attrition'])
    avg_income = int(sum(e['monthly_income'] for e in EMPLOYEES) / total)
    avg_tenure = round(sum(e['years_at_company'] for e in EMPLOYEES) / total, 1)
    avg_perf = round(sum(e['performance_score'] for e in EMPLOYEES) / total, 2)
    high_risk = sum(1 for e in EMPLOYEES if e['attrition_probability'] > 0.6)
    dept_counts = Counter(e['department'] for e in EMPLOYEES)
    dept_attrition = defaultdict(lambda: {'total':0,'attrition':0})
    for e in EMPLOYEES:
        dept_attrition[e['department']]['total'] += 1
        if e['attrition']:
            dept_attrition[e['department']]['attrition'] += 1
    dept_rates = {d: round(v['attrition']/v['total']*100,1) for d,v in dept_attrition.items()}
    age_groups = Counter()
    for e in EMPLOYEES:
        if e['age'] < 30: age_groups['20-29'] += 1
        elif e['age'] < 40: age_groups['30-39'] += 1
        elif e['age'] < 50: age_groups['40-49'] += 1
        else: age_groups['50+'] += 1
    return {
        'total_employees': total,
        'attrition_count': attrition_count,
        'attrition_rate': round(attrition_count/total*100, 1),
        'avg_monthly_income': avg_income,
        'avg_tenure': avg_tenure,
        'avg_performance': avg_perf,
        'high_risk_employees': high_risk,
        'dept_counts': dict(dept_counts),
        'dept_attrition_rates': dept_rates,
        'age_distribution': dict(age_groups),
        'model_accuracy': MODEL_METRICS['attrition']['cv_f1'],
    }

# ── 2. ATTRITION ANALYSIS ─────────────────────────────────────────────────────
def get_attrition_analysis(dept_filter=None):
    emps = [e for e in EMPLOYEES if dept_filter is None or e['department'] == dept_filter]
    X = np.array([employee_to_features(e) for e in emps])
    probs = ATTRITION_MODEL.predict_proba(X)[:,1]

    results = []
    for emp, prob in zip(emps, probs):
        risk_level = 'critical' if prob>0.7 else 'high' if prob>0.5 else 'medium' if prob>0.3 else 'low'
        results.append({
            'employee_id': emp['employee_id'],
            'name': emp['name'],
            'department': emp['department'],
            'job_role': emp['job_role'],
            'attrition_probability': round(float(prob)*100, 1),
            'risk_level': risk_level,
            'years_at_company': emp['years_at_company'],
            'job_satisfaction': emp['job_satisfaction'],
            'overtime': emp['overtime'],
            'monthly_income': emp['monthly_income'],
        })

    results.sort(key=lambda x: x['attrition_probability'], reverse=True)

    risk_dist = Counter(r['risk_level'] for r in results)
    top_importances = MODEL_METRICS['attrition']['top_features'][:6]

    return {
        'employees': results[:50],
        'risk_distribution': dict(risk_dist),
        'top_risk_factors': top_importances,
        'avg_attrition_prob': round(sum(r['attrition_probability'] for r in results)/len(results),1),
        'total': len(results),
    }

# ── 3. PERFORMANCE FORECASTING ────────────────────────────────────────────────
def get_performance_forecast(dept_filter=None):
    emps = [e for e in EMPLOYEES if dept_filter is None or e['department'] == dept_filter]
    X = np.array([employee_to_features(e) for e in emps])
    predicted = PERF_MODEL.predict(X)

    results = []
    for emp, pred in zip(emps, predicted):
        pred_clipped = round(float(np.clip(pred, 1.0, 5.0)), 2)
        trend = 'up' if pred_clipped > emp['performance_score'] else 'down' if pred_clipped < emp['performance_score'] - 0.3 else 'stable'
        results.append({
            'employee_id': emp['employee_id'],
            'name': emp['name'],
            'department': emp['department'],
            'job_role': emp['job_role'],
            'current_performance': emp['performance_score'],
            'predicted_performance': pred_clipped,
            'trend': trend,
            'training_times': emp['training_times'],
            'skill_gap_count': emp['skill_gap_count'],
        })

    dept_avg = defaultdict(list)
    for r in results:
        dept_avg[r['department']].append(r['predicted_performance'])
    dept_avgs = {d: round(sum(v)/len(v),2) for d,v in dept_avg.items()}

    perf_dist = Counter()
    for r in results:
        p = r['predicted_performance']
        if p >= 4.5: perf_dist['Exceptional'] += 1
        elif p >= 3.5: perf_dist['Good'] += 1
        elif p >= 2.5: perf_dist['Average'] += 1
        else: perf_dist['Below Average'] += 1

    return {
        'employees': sorted(results, key=lambda x: x['predicted_performance'], reverse=True)[:50],
        'dept_averages': dept_avgs,
        'performance_distribution': dict(perf_dist),
        'model_mae': MODEL_METRICS['performance']['mae'],
        'model_r2': MODEL_METRICS['performance']['r2'],
        'total': len(results),
    }

# ── 4. SKILL GAP ANALYSIS ─────────────────────────────────────────────────────
def get_skill_gap_analysis():
    dept_gaps = defaultdict(lambda: defaultdict(int))
    dept_totals = defaultdict(int)
    for e in EMPLOYEES:
        dept_totals[e['department']] += 1
        for skill in e['skill_gap']:
            dept_gaps[e['department']][skill] += 1

    dept_summary = {}
    for dept, gaps in dept_gaps.items():
        total = dept_totals[dept]
        top_gaps = sorted(gaps.items(), key=lambda x: x[1], reverse=True)[:5]
        dept_summary[dept] = {
            'top_gaps': [{'skill': s, 'count': c, 'pct': round(c/total*100,1)} for s,c in top_gaps],
            'avg_gap': round(sum(e['skill_gap_count'] for e in EMPLOYEES if e['department']==dept)/total, 1),
            'total': total,
        }

    all_gaps = Counter()
    for e in EMPLOYEES:
        for s in e['skill_gap']:
            all_gaps[s] += 1
    global_top = [{'skill':s,'count':c,'pct':round(c/len(EMPLOYEES)*100,1)} for s,c in all_gaps.most_common(10)]

    no_gap = sum(1 for e in EMPLOYEES if e['skill_gap_count']==0)
    minor_gap = sum(1 for e in EMPLOYEES if 1 <= e['skill_gap_count'] <= 2)
    major_gap = sum(1 for e in EMPLOYEES if e['skill_gap_count'] > 2)

    return {
        'department_gaps': dept_summary,
        'global_top_gaps': global_top,
        'gap_severity': {'No gap': no_gap, 'Minor (1-2)': minor_gap, 'Major (3+)': major_gap},
        'avg_gap_org': round(sum(e['skill_gap_count'] for e in EMPLOYEES)/len(EMPLOYEES), 2),
    }

# ── 5. WORKFORCE DEMAND FORECASTING ───────────────────────────────────────────
def get_workforce_forecast():
    dept_data = defaultdict(lambda: {'count':0,'attrition':0,'avg_tenure':0})
    for e in EMPLOYEES:
        d = dept_data[e['department']]
        d['count'] += 1
        d['avg_tenure'] += e['years_at_company']
        if e['attrition']: d['attrition'] += 1
    for d in dept_data.values():
        d['avg_tenure'] = round(d['avg_tenure']/d['count'], 1)

    GROWTH_RATES = {
        'Engineering':  0.15,
        'Sales':        0.10,
        'HR':           0.05,
        'Finance':      0.04,
        'Marketing':    0.08,
        'Operations':   0.06,
        'IT Support':   0.12,
    }

    forecasts = []
    for dept, data in dept_data.items():
        current = data['count']
        attrition_rate = data['attrition'] / current
        growth_rate = GROWTH_RATES.get(dept, 0.07)
        years = [1, 2, 3]
        projections = []
        for y in years:
            attrition_loss = round(current * attrition_rate * y)
            growth_need = round(current * growth_rate * y)
            net_hire = attrition_loss + growth_need
            projected_headcount = current - attrition_loss + growth_need
            projections.append({
                'year': f'Year {y}',
                'headcount': projected_headcount,
                'hires_needed': net_hire,
                'attrition_loss': attrition_loss,
            })
        forecasts.append({
            'department': dept,
            'current_headcount': current,
            'attrition_rate': round(attrition_rate*100, 1),
            'growth_rate': round(growth_rate*100, 1),
            'projections': projections,
        })

    total_year1_hires = sum(f['projections'][0]['hires_needed'] for f in forecasts)
    return {
        'forecasts': sorted(forecasts, key=lambda x: x['projections'][0]['hires_needed'], reverse=True),
        'total_year1_hires': total_year1_hires,
    }
