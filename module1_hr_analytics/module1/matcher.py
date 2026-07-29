import re
import math
from collections import Counter
from skills_db import SKILLS_DB

def match_candidates(jd_text, resumes):
    """Match and rank candidates against a job description."""
    jd_skills = extract_jd_skills(jd_text)
    jd_tokens = tokenize(jd_text)
    jd_exp = extract_required_experience(jd_text)
    jd_edu = extract_required_education(jd_text)

    results = []
    for resume in resumes:
        score_data = compute_score(resume, jd_text, jd_tokens, jd_skills, jd_exp, jd_edu)
        results.append({**resume_summary(resume), **score_data})

    results.sort(key=lambda x: x['total_score'], reverse=True)

    for i, r in enumerate(results):
        r['rank'] = i + 1
        r['verdict'] = get_verdict(r['total_score'])

    return results

def extract_jd_skills(jd_text):
    jd_lower = jd_text.lower()
    found = []
    for category, skills in SKILLS_DB.items():
        for skill in skills:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, jd_lower):
                found.append({'skill': skill, 'category': category})
    return found

def extract_required_experience(jd_text):
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'minimum\s+(\d+)\s+years?',
        r'at\s+least\s+(\d+)\s+years?',
    ]
    for pat in patterns:
        match = re.search(pat, jd_text.lower())
        if match:
            return int(match.group(1))
    return 0

def extract_required_education(jd_text):
    jd_lower = jd_text.lower()
    if any(k in jd_lower for k in ['phd', 'doctorate']):
        return 5
    if any(k in jd_lower for k in ['master', 'msc', 'mba', 'm.tech']):
        return 4
    if any(k in jd_lower for k in ['bachelor', 'b.tech', 'b.e', 'bsc', 'degree']):
        return 3
    return 2

def tokenize(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()
    stop_words = {'the','a','an','and','or','but','in','on','at','to','for',
                  'of','with','by','from','is','are','was','were','be','been',
                  'have','has','had','will','would','could','should','may','might',
                  'this','that','these','those','we','our','your','their','its'}
    return [t for t in tokens if t not in stop_words and len(t) > 2]

def tfidf_similarity(jd_tokens, resume_tokens):
    """Compute cosine similarity using TF-IDF style weighting."""
    if not jd_tokens or not resume_tokens:
        return 0.0

    jd_tf = Counter(jd_tokens)
    res_tf = Counter(resume_tokens)
    vocab = set(jd_tf.keys()) | set(res_tf.keys())

    def tfidf_vec(tf_map):
        total = sum(tf_map.values())
        return {w: (tf_map.get(w, 0) / total) for w in vocab}

    jd_vec = tfidf_vec(jd_tf)
    res_vec = tfidf_vec(res_tf)

    dot = sum(jd_vec[w] * res_vec[w] for w in vocab)
    mag_jd = math.sqrt(sum(v**2 for v in jd_vec.values()))
    mag_res = math.sqrt(sum(v**2 for v in res_vec.values()))

    if mag_jd == 0 or mag_res == 0:
        return 0.0
    return round(dot / (mag_jd * mag_res), 4)

def compute_score(resume, jd_text, jd_tokens, jd_skills, req_exp, req_edu):
    """Compute weighted scores across 4 dimensions."""

    # 1. Skill match score (40%)
    jd_skill_names = {s['skill'].lower() for s in jd_skills}
    resume_skill_names = {s['skill'].lower() for s in resume.get('skills', [])}
    matched_skills = jd_skill_names & resume_skill_names
    missing_skills = jd_skill_names - resume_skill_names

    skill_score = (len(matched_skills) / len(jd_skill_names) * 100) if jd_skill_names else 0

    # 2. Text similarity score (30%)
    resume_tokens = tokenize(resume.get('raw_text', ''))
    similarity = tfidf_similarity(jd_tokens, resume_tokens)
    text_score = similarity * 100

    # 3. Experience score (20%)
    candidate_exp = resume.get('experience_years', 0)
    if req_exp == 0:
        exp_score = 100
    elif candidate_exp >= req_exp:
        exp_score = 100
    elif candidate_exp >= req_exp * 0.7:
        exp_score = 70
    elif candidate_exp >= req_exp * 0.5:
        exp_score = 50
    else:
        exp_score = max(0, (candidate_exp / req_exp) * 50) if req_exp else 100

    # 4. Education score (10%)
    edu_levels = resume.get('education', [])
    top_edu = max((e['level'] for e in edu_levels), default=0)
    if top_edu >= req_edu:
        edu_score = 100
    elif top_edu == req_edu - 1:
        edu_score = 70
    else:
        edu_score = 40

    # Weighted total
    total = round(
        skill_score * 0.40 +
        text_score  * 0.30 +
        exp_score   * 0.20 +
        edu_score   * 0.10,
        1
    )

    return {
        'total_score': total,
        'skill_score': round(skill_score, 1),
        'text_score': round(text_score, 1),
        'exp_score': round(exp_score, 1),
        'edu_score': round(edu_score, 1),
        'matched_skills': sorted(list(matched_skills)),
        'missing_skills': sorted(list(missing_skills)),
        'skill_match_count': len(matched_skills),
        'total_jd_skills': len(jd_skill_names),
    }

def resume_summary(resume):
    return {
        'filename': resume.get('filename', 'Unknown'),
        'name': resume.get('name', 'Unknown'),
        'email': resume.get('email', 'N/A'),
        'phone': resume.get('phone', 'N/A'),
        'experience_years': resume.get('experience_years', 0),
        'education': resume.get('education', []),
        'skills': resume.get('skills', []),
    }

def get_verdict(score):
    if score >= 75:
        return {'label': 'Highly Recommended', 'color': 'green'}
    elif score >= 55:
        return {'label': 'Recommended', 'color': 'blue'}
    elif score >= 35:
        return {'label': 'Consider', 'color': 'amber'}
    else:
        return {'label': 'Not Recommended', 'color': 'red'}
