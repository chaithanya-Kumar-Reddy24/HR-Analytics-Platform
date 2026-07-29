import json, pickle, random, math, os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

random.seed(42)
np.random.seed(42)

DEPARTMENTS = ['Engineering','Sales','HR','Finance','Marketing','Operations','IT Support']
ROLES = {
    'Engineering':['Software Engineer','Data Scientist','DevOps Engineer','QA Engineer'],
    'Sales':['Sales Executive','Account Manager','Sales Manager','Business Dev'],
    'HR':['HR Generalist','Recruiter','HR Manager','L&D Specialist'],
    'Finance':['Financial Analyst','Accountant','Finance Manager','Auditor'],
    'Marketing':['Marketing Analyst','Content Strategist','SEO Specialist','Brand Manager'],
    'Operations':['Operations Analyst','Supply Chain','Process Manager','Logistics'],
    'IT Support':['IT Support Analyst','Network Engineer','System Admin','Help Desk'],
}
SKILLS_POOL = {
    'Engineering':['Python','Java','AWS','Docker','React','SQL','Machine Learning','Git'],
    'Sales':['CRM','Negotiation','Salesforce','Communication','Excel','Presentation'],
    'HR':['HRIS','Recruitment','Employee Relations','Payroll','Training','Excel'],
    'Finance':['Excel','SAP','Financial Modeling','SQL','Accounting','Power BI'],
    'Marketing':['SEO','Google Analytics','Content Writing','Social Media','Photoshop','Excel'],
    'Operations':['ERP','Process Improvement','Excel','Project Management','Lean','SQL'],
    'IT Support':['Windows','Linux','Networking','Troubleshooting','Azure','Python'],
}
REQUIRED_SKILLS = {
    'Engineering':['Python','SQL','Git','Docker','AWS'],
    'Sales':['CRM','Communication','Salesforce','Negotiation'],
    'HR':['HRIS','Recruitment','Employee Relations','Training'],
    'Finance':['Excel','Financial Modeling','SAP','SQL'],
    'Marketing':['SEO','Google Analytics','Content Writing','Social Media'],
    'Operations':['ERP','Project Management','Excel','Process Improvement'],
    'IT Support':['Linux','Networking','Azure','Python'],
}

def sigmoid(x): return 1/(1+math.exp(-x))

def generate_employee(i):
    dept = random.choice(DEPARTMENTS)
    role = random.choice(ROLES[dept])
    age = random.randint(22,58)
    edu = random.choices(['High School','Bachelor','Master','PhD'],weights=[5,45,35,15])[0]
    years_at = random.randint(0,min(age-21,20))
    years_role = random.randint(0,years_at)
    income = max(20000,min(200000,int(random.gauss(65000,25000))))
    overtime = random.random()<0.28
    satisfaction = random.randint(1,4)
    env_sat = random.randint(1,4)
    involvement = random.randint(1,4)
    wlb = random.randint(1,4)
    perf = random.choices([1,2,3,4],weights=[3,12,55,30])[0]
    training = random.randint(0,6)
    distance = random.randint(1,30)
    num_cos = random.randint(0,9)
    promotions = random.randint(0,min(years_at//2+1,10))
    known = random.sample(SKILLS_POOL[dept],k=random.randint(2,len(SKILLS_POOL[dept])))
    required = REQUIRED_SKILLS[dept]
    skill_gap = [s for s in required if s not in known]
    score = (-0.3*satisfaction - 0.2*wlb - 0.1*env_sat + 0.4*int(overtime)
             + 0.15*(distance/10) - 0.1*(income/50000) + 0.2*num_cos
             - 0.15*years_at + 0.1*(4-involvement) + 0.05*len(skill_gap)
             + random.gauss(0,0.3))
    attr_prob = sigmoid(score)
    attrition = attr_prob > 0.5
    perf_score = round(max(1.0,min(5.0,(0.3*perf+0.2*involvement+0.2*(training/3)+0.15*satisfaction+0.1*wlb+random.gauss(0,0.3))*1.2)),2)
    return {
        'employee_id':f'EMP{i:04d}','name':f'Employee {i}','age':age,'gender':random.choice(['Male','Female']),
        'department':dept,'job_role':role,'education':edu,'monthly_income':income,
        'years_at_company':years_at,'years_in_role':years_role,'overtime':overtime,
        'job_satisfaction':satisfaction,'environment_satisfaction':env_sat,'job_involvement':involvement,
        'work_life_balance':wlb,'performance_rating':perf,'training_times':training,
        'distance_from_home':distance,'num_companies_worked':num_cos,'promotions':promotions,
        'skills_known':known,'skills_required':required,'skill_gap':skill_gap,
        'skill_gap_count':len(skill_gap),'attrition':attrition,
        'attrition_probability':round(attr_prob,3),'performance_score':perf_score,
    }

DEPT_ENC = LabelEncoder().fit(DEPARTMENTS)
EDU_ENC  = LabelEncoder().fit(['High School','Bachelor','Master','PhD'])
FEATURE_NAMES = ['Age','Monthly Income (K)','Years at Company','Years in Role','Overtime',
                 'Job Satisfaction','Env Satisfaction','Job Involvement','Work-Life Balance',
                 'Performance Rating','Training Times','Distance from Home',
                 'Num Companies','Promotions','Skill Gap Count','Department','Education']

def to_features(e):
    return [e['age'],e['monthly_income']/1000,e['years_at_company'],e['years_in_role'],
            int(e['overtime']),e['job_satisfaction'],e['environment_satisfaction'],
            e['job_involvement'],e['work_life_balance'],e['performance_rating'],
            e['training_times'],e['distance_from_home'],e['num_companies_worked'],
            e['promotions'],e['skill_gap_count'],
            DEPT_ENC.transform([e['department']])[0],EDU_ENC.transform([e['education']])[0]]

employees = [generate_employee(i+1) for i in range(500)]
with open('data/employees.json','w') as f: json.dump(employees,f)

X = np.array([to_features(e) for e in employees])
y_attr = np.array([int(e['attrition']) for e in employees])
y_perf = np.array([e['performance_score'] for e in employees])

X_tr,X_te,ya_tr,ya_te,yp_tr,yp_te = train_test_split(X,y_attr,y_perf,test_size=0.2,random_state=42,stratify=y_attr)

clf = RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=42)
clf.fit(X_tr,ya_tr)

reg = GradientBoostingRegressor(n_estimators=150,max_depth=4,learning_rate=0.08,random_state=42)
reg.fit(X_tr,yp_tr)

importances = dict(zip(FEATURE_NAMES,clf.feature_importances_.tolist()))
metrics = {
    'attrition':{'accuracy':round(clf.score(X_te,ya_te),3),'feature_importances':importances,
                 'top_features':sorted(importances.items(),key=lambda x:x[1],reverse=True)[:8]},
    'performance':{'r2':round(reg.score(X_te,yp_te),3)}
}

os.makedirs('models',exist_ok=True)
with open('models/attrition_model.pkl','wb') as f: pickle.dump(clf,f)
with open('models/performance_model.pkl','wb') as f: pickle.dump(reg,f)
with open('models/encoders.pkl','wb') as f: pickle.dump({'dept':DEPT_ENC,'edu':EDU_ENC,'feature_names':FEATURE_NAMES},f)
with open('models/metrics.json','w') as f: json.dump(metrics,f)
print("Data and models ready!")
print(f"Attrition accuracy: {metrics['attrition']['accuracy']}")
