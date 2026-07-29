"""
Generate a synthetic HR dataset modelled on IBM HR Analytics.
Run once: python generate_data.py
"""
import json, random, math

random.seed(42)

DEPARTMENTS = ['Engineering', 'Sales', 'HR', 'Finance', 'Marketing', 'Operations', 'IT Support']
ROLES = {
    'Engineering': ['Software Engineer', 'Data Scientist', 'DevOps Engineer', 'QA Engineer'],
    'Sales':       ['Sales Executive', 'Account Manager', 'Sales Manager', 'Business Dev'],
    'HR':          ['HR Generalist', 'Recruiter', 'HR Manager', 'L&D Specialist'],
    'Finance':     ['Financial Analyst', 'Accountant', 'Finance Manager', 'Auditor'],
    'Marketing':   ['Marketing Analyst', 'Content Strategist', 'SEO Specialist', 'Brand Manager'],
    'Operations':  ['Operations Analyst', 'Supply Chain', 'Process Manager', 'Logistics'],
    'IT Support':  ['IT Support Analyst', 'Network Engineer', 'System Admin', 'Help Desk'],
}
EDU = ['High School', 'Bachelor', 'Master', 'PhD']
GENDER = ['Male', 'Female', 'Non-binary']
SKILLS_POOL = {
    'Engineering': ['Python', 'Java', 'AWS', 'Docker', 'React', 'SQL', 'Machine Learning', 'Git'],
    'Sales':       ['CRM', 'Negotiation', 'Salesforce', 'Communication', 'Excel', 'Presentation'],
    'HR':          ['HRIS', 'Recruitment', 'Employee Relations', 'Payroll', 'Training', 'Excel'],
    'Finance':     ['Excel', 'SAP', 'Financial Modeling', 'SQL', 'Accounting', 'Power BI'],
    'Marketing':   ['SEO', 'Google Analytics', 'Content Writing', 'Social Media', 'Photoshop', 'Excel'],
    'Operations':  ['ERP', 'Process Improvement', 'Excel', 'Project Management', 'Lean', 'SQL'],
    'IT Support':  ['Windows', 'Linux', 'Networking', 'Troubleshooting', 'Azure', 'Python'],
}
REQUIRED_SKILLS = {
    'Engineering': ['Python', 'SQL', 'Git', 'Docker', 'AWS'],
    'Sales':       ['CRM', 'Communication', 'Salesforce', 'Negotiation'],
    'HR':          ['HRIS', 'Recruitment', 'Employee Relations', 'Training'],
    'Finance':     ['Excel', 'Financial Modeling', 'SAP', 'SQL'],
    'Marketing':   ['SEO', 'Google Analytics', 'Content Writing', 'Social Media'],
    'Operations':  ['ERP', 'Project Management', 'Excel', 'Process Improvement'],
    'IT Support':  ['Linux', 'Networking', 'Azure', 'Python'],
}

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def generate_employee(emp_id):
    dept = random.choice(DEPARTMENTS)
    role = random.choice(ROLES[dept])
    age = random.randint(22, 58)
    gender = random.choice(GENDER)
    edu = random.choices(EDU, weights=[5, 45, 35, 15])[0]
    years_at_company = random.randint(0, min(age - 21, 20))
    years_in_role = random.randint(0, years_at_company)
    monthly_income = int(random.gauss(65000, 25000))
    monthly_income = max(20000, min(200000, monthly_income))
    overtime = random.random() < 0.28
    satisfaction = random.randint(1, 4)       # 1=low, 4=high
    env_satisfaction = random.randint(1, 4)
    job_involvement = random.randint(1, 4)
    work_life = random.randint(1, 4)
    performance = random.choices([1, 2, 3, 4], weights=[3, 12, 55, 30])[0]
    training = random.randint(0, 6)
    distance = random.randint(1, 30)
    num_companies = random.randint(0, 9)
    promotions = random.randint(0, min(years_at_company // 2 + 1, 10))
    # Skill gap
    dept_skills = SKILLS_POOL[dept]
    required = REQUIRED_SKILLS[dept]
    known = random.sample(dept_skills, k=random.randint(2, len(dept_skills)))
    skill_gap = [s for s in required if s not in known]

    # Compute attrition probability
    score = (
        -0.3 * satisfaction
        - 0.2 * work_life
        - 0.1 * env_satisfaction
        + 0.4 * int(overtime)
        + 0.15 * (distance / 10)
        - 0.1 * (monthly_income / 50000)
        + 0.2 * num_companies
        - 0.15 * years_at_company
        + 0.1 * (4 - job_involvement)
        + 0.05 * len(skill_gap)
        + random.gauss(0, 0.3)
    )
    attrition_prob = sigmoid(score)
    attrition = attrition_prob > 0.5

    # Performance forecast (regression target)
    perf_score = (
        0.3 * performance +
        0.2 * job_involvement +
        0.2 * (training / 3) +
        0.15 * satisfaction +
        0.1 * work_life +
        random.gauss(0, 0.3)
    )
    perf_score = round(max(1.0, min(5.0, perf_score * 1.2)), 2)

    return {
        'employee_id': f'EMP{emp_id:04d}',
        'name': f'Employee {emp_id}',
        'age': age,
        'gender': gender,
        'department': dept,
        'job_role': role,
        'education': edu,
        'monthly_income': monthly_income,
        'years_at_company': years_at_company,
        'years_in_role': years_in_role,
        'overtime': overtime,
        'job_satisfaction': satisfaction,
        'environment_satisfaction': env_satisfaction,
        'job_involvement': job_involvement,
        'work_life_balance': work_life,
        'performance_rating': performance,
        'training_times': training,
        'distance_from_home': distance,
        'num_companies_worked': num_companies,
        'promotions': promotions,
        'skills_known': known,
        'skills_required': required,
        'skill_gap': skill_gap,
        'skill_gap_count': len(skill_gap),
        'attrition': attrition,
        'attrition_probability': round(attrition_prob, 3),
        'performance_score': perf_score,
    }

if __name__ == '__main__':
    employees = [generate_employee(i+1) for i in range(500)]
    with open('data/employees.json', 'w') as f:
        json.dump(employees, f, indent=2)
    attrition_count = sum(1 for e in employees if e['attrition'])
    print(f"Generated {len(employees)} employees")
    print(f"Attrition rate: {attrition_count/len(employees)*100:.1f}%")
    print(f"Departments: {set(e['department'] for e in employees)}")
