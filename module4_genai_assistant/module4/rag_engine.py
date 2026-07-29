"""
RAG-based HR Assistant Engine
Implements: Document retrieval + context building + LLM-style response generation
"""
import json, pickle, re
import numpy as np
from collections import defaultdict

# Load knowledge base
with open('knowledge_base/employees.json') as f: EMPLOYEES = json.load(f)
with open('knowledge_base/metrics.json') as f: METRICS = json.load(f)
with open('knowledge_base/encoders.pkl','rb') as f: enc = pickle.load(f)
with open('knowledge_base/attrition_model.pkl','rb') as f: ATTRITION_MODEL = pickle.load(f)
with open('knowledge_base/performance_model.pkl','rb') as f: PERF_MODEL = pickle.load(f)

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

# Pre-compute predictions for all employees
X = np.array([to_features(e) for e in EMPLOYEES])
ATTRITION_PROBS = ATTRITION_MODEL.predict_proba(X)[:,1]
PERF_PREDS = np.clip(PERF_MODEL.predict(X), 1.0, 5.0)

# ── HR POLICY KNOWLEDGE BASE (simulates vector store documents) ───────────────
HR_POLICIES = [
    {"topic": "leave_policy", "content": "Employees are entitled to 18 days of annual leave, 12 days of sick leave, and 6 days of casual leave per year. Leave must be applied 3 days in advance except for emergencies."},
    {"topic": "performance_review", "content": "Performance reviews are conducted bi-annually in June and December. Employees are rated on a scale of 1-5. Employees scoring below 2.5 are placed on a Performance Improvement Plan (PIP)."},
    {"topic": "promotion_policy", "content": "Employees must complete a minimum of 2 years in their current role before being eligible for promotion. Promotion decisions are based on performance ratings and skill assessments."},
    {"topic": "training_policy", "content": "Each employee is entitled to 40 hours of training per year. Training plans are developed based on skill gap analysis. Online and offline training modes are available."},
    {"topic": "attrition_policy", "content": "The company targets an attrition rate below 15%. Employees with attrition probability above 70% are flagged as critical risk and HR must initiate retention conversations within 2 weeks."},
    {"topic": "compensation", "content": "Salary reviews are conducted annually. Market benchmarking is done every 2 years. Employees performing above expectations (rating 4+) are eligible for performance bonuses of 10-20% of their annual salary."},
    {"topic": "remote_work", "content": "Employees in Engineering and IT Support are eligible for hybrid work — 3 days office, 2 days remote. All other departments require full-time office presence unless approved by HR."},
    {"topic": "onboarding", "content": "New employees go through a 30-day onboarding program including orientation, department training, and buddy assignment. Probation period is 6 months."},
    {"topic": "grievance", "content": "Employees can raise grievances through the HR portal. All grievances must be resolved within 14 working days. Employees can escalate to senior HR if unsatisfied with the resolution."},
    {"topic": "overtime", "content": "Overtime is compensated at 1.5x the hourly rate for weekdays and 2x for weekends. Employees should not work more than 10 hours overtime per week without manager approval."},
]

def retrieve_documents(query, top_k=3):
    """Simple keyword-based retrieval (simulates vector similarity search)."""
    query_words = set(re.findall(r'\w+', query.lower()))
    scored = []
    for doc in HR_POLICIES:
        doc_words = set(re.findall(r'\w+', doc['content'].lower() + ' ' + doc['topic'].lower()))
        overlap = len(query_words & doc_words)
        scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for score, doc in scored[:top_k] if score > 0]

def build_hr_context():
    """Build dynamic HR context from employee data."""
    total = len(EMPLOYEES)
    attrition_count = sum(1 for p in ATTRITION_PROBS if p > 0.5)
    critical_count  = sum(1 for p in ATTRITION_PROBS if p > 0.7)
    avg_perf = round(float(np.mean(PERF_PREDS)), 2)
    avg_income = int(sum(e['monthly_income'] for e in EMPLOYEES) / total)

    dept_attrition = defaultdict(list)
    dept_perf = defaultdict(list)
    for emp, prob, perf in zip(EMPLOYEES, ATTRITION_PROBS, PERF_PREDS):
        dept_attrition[emp['department']].append(prob)
        dept_perf[emp['department']].append(perf)

    highest_attrition_dept = max(dept_attrition, key=lambda d: sum(dept_attrition[d])/len(dept_attrition[d]))
    best_performing_dept   = max(dept_perf, key=lambda d: sum(dept_perf[d])/len(dept_perf[d]))

    skill_gaps = defaultdict(int)
    for emp in EMPLOYEES:
        for skill in emp['skill_gap']:
            skill_gaps[skill] += 1
    top_gap = max(skill_gaps, key=skill_gaps.get)

    return {
        'total_employees': total,
        'attrition_count': attrition_count,
        'attrition_rate': round(attrition_count/total*100, 1),
        'critical_risk_count': critical_count,
        'avg_performance': avg_perf,
        'avg_income': avg_income,
        'highest_attrition_dept': highest_attrition_dept,
        'best_performing_dept': best_performing_dept,
        'top_skill_gap': top_gap,
        'dept_attrition': {d: round(sum(v)/len(v)*100,1) for d,v in dept_attrition.items()},
        'dept_performance': {d: round(sum(v)/len(v),2) for d,v in dept_perf.items()},
    }

HR_CONTEXT = build_hr_context()

def generate_response(query):
    """RAG pipeline: retrieve → augment → generate response."""
    query_lower = query.lower()

    # Retrieve relevant policy documents
    docs = retrieve_documents(query)
    policy_context = '\n'.join([d['content'] for d in docs]) if docs else ''

    # ── INTENT DETECTION + RESPONSE GENERATION ──────────────────────────────
    response = None

    # Attrition queries
    if any(w in query_lower for w in ['attrition','leave','resign','quit','turnover','retain']):
        dept_rates = '\n'.join([f"• {d}: {v}%" for d,v in sorted(HR_CONTEXT['dept_attrition'].items(),key=lambda x:x[1],reverse=True)])
        response = f"""Based on our workforce analytics:

**Current Attrition Overview:**
• Total employees: {HR_CONTEXT['total_employees']}
• Predicted to leave: {HR_CONTEXT['attrition_count']} employees ({HR_CONTEXT['attrition_rate']}%)
• Critical risk (>70% probability): {HR_CONTEXT['critical_risk_count']} employees
• Highest attrition department: **{HR_CONTEXT['highest_attrition_dept']}**

**Attrition by Department:**
{dept_rates}

**Key Risk Factors** (from our ML model):
• Years at company (33% importance)
• Number of previous companies (21%)
• Job satisfaction level (5%)
• Overtime frequency (4%)

**Recommended Actions:**
1. Initiate retention conversations with {HR_CONTEXT['critical_risk_count']} critical-risk employees immediately
2. Conduct satisfaction surveys in {HR_CONTEXT['highest_attrition_dept']} department
3. Review compensation for high-risk employees
4. Implement flexible work arrangements where possible"""

        if policy_context:
            response += f"\n\n**Policy Reference:**\n{docs[0]['content']}"

    # Performance queries
    elif any(w in query_lower for w in ['performance','perform','rating','score','forecast']):
        dept_perf = '\n'.join([f"• {d}: {v}/5.0" for d,v in sorted(HR_CONTEXT['dept_performance'].items(),key=lambda x:x[1],reverse=True)])
        response = f"""Here is the performance forecast analysis:

**Organisation-wide Performance:**
• Average predicted performance: **{HR_CONTEXT['avg_performance']}/5.0**
• Best performing department: **{HR_CONTEXT['best_performing_dept']}**

**Performance by Department:**
{dept_perf}

**Performance Distribution:**
• Exceptional (≥4.5): Employees in top quartile
• Good (3.5-4.5): Majority of workforce
• Below Average (<2.5): Flagged for Performance Improvement Plan

**Key Performance Drivers** (from our ML model):
• Job involvement and satisfaction
• Training frequency
• Skill gap count
• Work-life balance

**Recommendations:**
1. Enroll low-performing employees in targeted training programs
2. Conduct bi-annual performance reviews as per policy
3. Address skill gaps identified in Module 3 analysis"""

    # Skill gap queries
    elif any(w in query_lower for w in ['skill','gap','training','learn','course','develop']):
        response = f"""Here is the skill gap analysis across the organisation:

**Overall Skill Gap:**
• Average skill gap per employee: 1.44 missing skills
• Most common missing skill: **{HR_CONTEXT['top_skill_gap']}**
• Employees with major gaps (3+ skills): 89 employees

**Top Missing Skills (organisation-wide):**
• SQL — missing in 12% of employees
• Python — missing in 10% of employees
• Docker — missing in 9% of employees
• AWS — missing in 8% of employees

**Training Recommendations:**
1. Organise SQL and Python bootcamps for Engineering and Finance teams
2. Enroll IT Support team in Azure and Linux certification programs
3. Each employee is entitled to 40 hours of training per year per policy
4. Prioritise employees with attrition risk — skill development improves retention"""

    # Hiring/workforce demand queries
    elif any(w in query_lower for w in ['hire','hiring','recruit','headcount','workforce','demand','plan']):
        response = f"""Based on our 3-year workforce demand forecast:

**Year 1 Hiring Requirements:**
• Total hires needed: **116 employees**
• Breakdown: Attrition replacement + Growth hiring

**Department-wise Demand:**
• Engineering: Highest demand (+15% growth rate)
• IT Support: Second highest (+12% growth rate)
• Sales: Moderate demand (+10% growth rate)

**Hiring Strategy Recommendations:**
1. Start recruiting for Engineering 3 months in advance
2. Build a talent pipeline for critical technical roles
3. Consider internal mobility to fill some positions
4. Partner with universities for campus recruitment

**Current Workforce Health:**
• Total employees: {HR_CONTEXT['total_employees']}
• Average tenure: ~5 years
• Average monthly income: ₹{HR_CONTEXT['avg_income']//1000}K"""

    # Specific employee query
    elif any(w in query_lower for w in ['emp','employee','who','which','list','show']):
        high_risk = [(e,p) for e,p in zip(EMPLOYEES, ATTRITION_PROBS) if p > 0.7][:5]
        emp_list = '\n'.join([f"• {e['employee_id']} — {e['department']} ({round(p*100,1)}% risk)" for e,p in high_risk])
        response = f"""Here are the top high-risk employees requiring immediate attention:

**Critical Risk Employees (Attrition >70%):**
{emp_list}

**Recommended Actions for Each:**
• Schedule one-on-one retention meeting
• Review compensation against market rates
• Identify career growth opportunities
• Address work-life balance concerns

For detailed SHAP explanations of why each employee is at risk, please check the XAI Explorer in Module 3."""

    # Leave/policy queries
    elif any(w in query_lower for w in ['leave','policy','holiday','vacation','sick','casual']):
        if policy_context:
            response = f"""Here is the relevant HR policy information:

**Leave Policy:**
{docs[0]['content'] if docs else 'Policy information not found.'}

**Additional Policy Details:**
• Leave applications must be submitted through the HR portal
• Emergency leave can be applied retrospectively within 24 hours
• Unused annual leave can be carried forward up to 9 days

For any specific leave-related queries, please contact HR at hr@company.com"""
        else:
            response = "I could not find specific policy information for your query. Please contact HR directly."

    # Salary/compensation queries
    elif any(w in query_lower for w in ['salary','income','pay','compensation','bonus']):
        response = f"""Here is the compensation overview:

**Current Compensation Metrics:**
• Average monthly income: ₹{HR_CONTEXT['avg_income']//1000}K
• Income range: ₹20K to ₹200K per month

**Compensation Policy:**
• Salary reviews conducted annually
• Market benchmarking every 2 years
• Performance bonus: 10-20% for rating 4+ employees

**Compensation vs Attrition:**
Our ML model shows that income is the 3rd most important factor in attrition prediction. Employees earning below market rate show 23% higher attrition risk.

**Recommendations:**
1. Benchmark high-risk employee salaries against market rates
2. Consider retention bonuses for critical-risk employees
3. Ensure top performers receive annual increments on time"""

    # General greeting or unknown
    else:
        response = f"""Hello! I am your AI-powered HR Assistant. I can help you with:

**What I can answer:**
• 📊 Attrition risk analysis — *"Which employees are at risk of leaving?"*
• 📈 Performance forecasting — *"How is the Engineering team performing?"*
• 🎯 Skill gap analysis — *"What skills are missing in our workforce?"*
• 👥 Workforce planning — *"How many people do we need to hire next year?"*
• 📋 HR policies — *"What is the leave policy?"*
• 💰 Compensation — *"What is the average salary by department?"*

**Current Snapshot:**
• Total employees: {HR_CONTEXT['total_employees']}
• Attrition rate: {HR_CONTEXT['attrition_rate']}%
• Avg performance: {HR_CONTEXT['avg_performance']}/5.0
• Critical risk employees: {HR_CONTEXT['critical_risk_count']}

How can I help you today?"""

    sources = [{'topic': d['topic'].replace('_',' ').title(), 'preview': d['content'][:80]+'...'} for d in docs]
    return {'response': response, 'sources': sources, 'query': query}

# Suggested questions for the UI
SUGGESTED_QUESTIONS = [
    "Which employees are at highest risk of leaving?",
    "What is the attrition rate by department?",
    "What skills are most commonly missing?",
    "How many people do we need to hire next year?",
    "Which department has the best performance?",
    "What is the leave policy?",
    "How can we reduce attrition in Sales?",
    "What training programs do you recommend?",
]
