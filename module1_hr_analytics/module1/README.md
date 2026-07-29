# Module 1 — Data Ingestion & Resume Intelligence
## Intelligent HR Analytics Platform

### Features
- Resume parsing (name, email, phone, skills, education, experience)
- Job description skill extraction
- TF-IDF cosine similarity matching
- Weighted candidate scoring (Skills 40% + Text 30% + Experience 20% + Education 10%)
- Candidate ranking with verdict labels
- Interactive dashboard with score breakdowns

---

### Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py

# 4. Open in browser
http://localhost:5000
```

---

### Project Structure

```
module1/
├── app.py          # Flask routes
├── parser.py       # Resume text parser
├── matcher.py      # JD matching & scoring engine
├── skills_db.py    # Skills taxonomy (100+ skills)
├── demo_data.py    # 5 sample candidates for demo
├── requirements.txt
└── templates/
    └── index.html  # Dashboard UI
```

---

### Scoring Weights

| Dimension      | Weight | Method                          |
|----------------|--------|---------------------------------|
| Skill Match    | 40%    | Skills DB keyword overlap       |
| Text Similarity| 30%    | TF-IDF cosine similarity        |
| Experience     | 20%    | Years vs JD requirement         |
| Education      | 10%    | Degree level vs JD requirement  |

---

### Verdict Labels

| Score  | Label               |
|--------|---------------------|
| ≥ 75   | Highly Recommended  |
| 55–74  | Recommended         |
| 35–54  | Consider            |
| < 35   | Not Recommended     |

---

### Supported File Types
- `.txt` — plain text resumes
- `.pdf` — text is extracted from PDF (pdfminer optional)
- `.docx` — Word documents (python-docx optional)

### Datasets (Kaggle)
- Resume Dataset: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset
- Job Description Dataset: https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset
- LinkedIn Job Postings: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings

---

### Integration with Other Modules
- Module 2 consumes parsed resume data for workforce analytics
- Module 3 uses matching scores as input for XAI explanations
- Module 4 uses candidate profiles in RAG-based HR assistant
