SAMPLE_JD = """
Job Title: Senior Data Scientist - HR Analytics

We are looking for a Senior Data Scientist with 3+ years of experience to join our HR Analytics team.

Requirements:
- Bachelor's degree in Computer Science, Statistics, or related field
- 3+ years of experience in data science or machine learning
- Strong proficiency in Python, scikit-learn, and pandas
- Experience with NLP, TF-IDF, and text classification
- Knowledge of SQL and PostgreSQL
- Experience with Flask or Django for API development
- Familiarity with HR Analytics, workforce planning, and HRIS systems
- Strong communication and teamwork skills
- Experience with Git and GitHub
- Knowledge of XGBoost, deep learning is a plus
- Tableau or Power BI experience preferred

Responsibilities:
- Build predictive models for attrition and performance forecasting
- Develop NLP pipelines for resume parsing and candidate matching
- Create dashboards for HR decision support
- Collaborate with HR teams to understand requirements
"""

SAMPLE_RESUMES = [
    {
        'filename': 'priya_sharma.txt',
        'name': 'Priya Sharma',
        'email': 'priya.sharma@email.com',
        'phone': '+91-9876543210',
        'experience_years': 4,
        'education': [{'degree': 'Master', 'level': 4}, {'degree': 'Bachelor', 'level': 3}],
        'skills': [
            {'skill': 'Python', 'category': 'Programming Languages'},
            {'skill': 'Machine Learning', 'category': 'Data & ML'},
            {'skill': 'NLP', 'category': 'Data & ML'},
            {'skill': 'scikit-learn', 'category': 'Data & ML'},
            {'skill': 'Pandas', 'category': 'Data & ML'},
            {'skill': 'Flask', 'category': 'Web & Frameworks'},
            {'skill': 'SQL', 'category': 'Databases'},
            {'skill': 'PostgreSQL', 'category': 'Databases'},
            {'skill': 'Git', 'category': 'Cloud & DevOps'},
            {'skill': 'HR Analytics', 'category': 'HR & Business'},
            {'skill': 'Tableau', 'category': 'HR & Business'},
            {'skill': 'Communication', 'category': 'Soft Skills'},
        ],
        'raw_text': """Priya Sharma - Senior Data Scientist
4 years of experience in machine learning and NLP.
Python, scikit-learn, pandas, Flask, SQL, PostgreSQL, HR Analytics, Tableau, Git.
Master of Science in Computer Science from IIT Delhi.
Worked on workforce planning, attrition prediction, resume parsing systems.
Strong communication and teamwork. Agile and Scrum experience."""
    },
    {
        'filename': 'rahul_verma.txt',
        'name': 'Rahul Verma',
        'email': 'rahul.verma@email.com',
        'phone': '+91-9823456789',
        'experience_years': 2,
        'education': [{'degree': 'Bachelor', 'level': 3}],
        'skills': [
            {'skill': 'Python', 'category': 'Programming Languages'},
            {'skill': 'Machine Learning', 'category': 'Data & ML'},
            {'skill': 'TensorFlow', 'category': 'Data & ML'},
            {'skill': 'Pandas', 'category': 'Data & ML'},
            {'skill': 'SQL', 'category': 'Databases'},
            {'skill': 'GitHub', 'category': 'Cloud & DevOps'},
            {'skill': 'Deep Learning', 'category': 'Data & ML'},
        ],
        'raw_text': """Rahul Verma - Data Scientist
2 years of experience in machine learning and deep learning.
Python, TensorFlow, pandas, SQL, GitHub. B.Tech Computer Science.
Worked on image classification and predictive modelling projects.
Deep learning, neural networks, data analysis."""
    },
    {
        'filename': 'ananya_iyer.txt',
        'name': 'Ananya Iyer',
        'email': 'ananya.iyer@email.com',
        'phone': '+91-9745632100',
        'experience_years': 5,
        'education': [{'degree': 'Master', 'level': 4}],
        'skills': [
            {'skill': 'Python', 'category': 'Programming Languages'},
            {'skill': 'NLP', 'category': 'Data & ML'},
            {'skill': 'BERT', 'category': 'Data & ML'},
            {'skill': 'scikit-learn', 'category': 'Data & ML'},
            {'skill': 'XGBoost', 'category': 'Data & ML'},
            {'skill': 'Pandas', 'category': 'Data & ML'},
            {'skill': 'Flask', 'category': 'Web & Frameworks'},
            {'skill': 'Django', 'category': 'Web & Frameworks'},
            {'skill': 'PostgreSQL', 'category': 'Databases'},
            {'skill': 'SQL', 'category': 'Databases'},
            {'skill': 'HR Analytics', 'category': 'HR & Business'},
            {'skill': 'Workforce Planning', 'category': 'HR & Business'},
            {'skill': 'Power BI', 'category': 'HR & Business'},
            {'skill': 'Git', 'category': 'Cloud & DevOps'},
            {'skill': 'Teamwork', 'category': 'Soft Skills'},
            {'skill': 'Communication', 'category': 'Soft Skills'},
        ],
        'raw_text': """Ananya Iyer - Lead Data Scientist
5 years of experience in NLP and HR analytics.
Python, NLP, BERT, scikit-learn, XGBoost, Flask, Django, PostgreSQL, SQL, Power BI.
MSc Data Science. Expert in workforce planning, attrition analysis, performance forecasting.
Built resume parsing and candidate shortlisting systems. Git, teamwork, communication."""
    },
    {
        'filename': 'karan_mehta.txt',
        'name': 'Karan Mehta',
        'email': 'karan.mehta@email.com',
        'phone': '+91-9612345678',
        'experience_years': 1,
        'education': [{'degree': 'Bachelor', 'level': 3}],
        'skills': [
            {'skill': 'Python', 'category': 'Programming Languages'},
            {'skill': 'JavaScript', 'category': 'Programming Languages'},
            {'skill': 'React', 'category': 'Web & Frameworks'},
            {'skill': 'MySQL', 'category': 'Databases'},
            {'skill': 'GitHub', 'category': 'Cloud & DevOps'},
        ],
        'raw_text': """Karan Mehta - Junior Developer
1 year experience in web development.
Python, JavaScript, React, MySQL, GitHub. B.Tech IT.
Developed web applications and REST APIs. Frontend focus."""
    },
    {
        'filename': 'sneha_pillai.txt',
        'name': 'Sneha Pillai',
        'email': 'sneha.pillai@email.com',
        'phone': '+91-9534567890',
        'experience_years': 3,
        'education': [{'degree': 'Bachelor', 'level': 3}],
        'skills': [
            {'skill': 'Python', 'category': 'Programming Languages'},
            {'skill': 'scikit-learn', 'category': 'Data & ML'},
            {'skill': 'Pandas', 'category': 'Data & ML'},
            {'skill': 'NumPy', 'category': 'Data & ML'},
            {'skill': 'SQL', 'category': 'Databases'},
            {'skill': 'Tableau', 'category': 'HR & Business'},
            {'skill': 'Git', 'category': 'Cloud & DevOps'},
            {'skill': 'Communication', 'category': 'Soft Skills'},
            {'skill': 'Problem Solving', 'category': 'Soft Skills'},
        ],
        'raw_text': """Sneha Pillai - Data Analyst
3 years experience in data analysis and reporting.
Python, scikit-learn, pandas, NumPy, SQL, Tableau, Git.
B.Sc Statistics. Worked on HR dashboards and workforce reports.
Communication, problem solving. Data visualization and analytics."""
    }
]
