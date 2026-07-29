import re
from skills_db import SKILLS_DB, EDUCATION_KEYWORDS, EXPERIENCE_KEYWORDS

def parse_resume(text, filename='resume.txt'):
    """Parse resume text and extract structured information."""
    text_lower = text.lower()

    name = extract_name(text, filename)
    email = extract_email(text)
    phone = extract_phone(text)
    skills = extract_skills(text_lower)
    education = extract_education(text_lower)
    experience_years = extract_experience(text_lower)
    sections = extract_sections(text)

    return {
        'filename': filename,
        'name': name,
        'email': email,
        'phone': phone,
        'skills': skills,
        'education': education,
        'experience_years': experience_years,
        'raw_text': text,
        'sections': sections
    }

def extract_name(text, filename):
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    for line in lines[:5]:
        if (len(line.split()) in [2, 3] and
            not any(c.isdigit() for c in line) and
            not '@' in line and
            len(line) < 40):
            return line.title()
    return filename.replace('.txt','').replace('.pdf','').replace('_',' ').title()

def extract_email(text):
    match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return match.group(0) if match else None

def extract_phone(text):
    match = re.search(r'[\+\(]?[0-9][0-9\s\-\(\)]{8,}[0-9]', text)
    return match.group(0).strip() if match else None

def extract_skills(text_lower):
    found = []
    for category, skills in SKILLS_DB.items():
        for skill in skills:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                found.append({'skill': skill, 'category': category})
    return found

def extract_education(text_lower):
    levels = []
    edu_map = {
        'phd': 5, 'doctorate': 5,
        'master': 4, 'mba': 4, 'msc': 4, 'm.tech': 4,
        'bachelor': 3, 'b.tech': 3, 'b.e': 3, 'bsc': 3, 'undergraduate': 3,
        'diploma': 2, 'associate': 2,
        'high school': 1, 'secondary': 1
    }
    for keyword, level in edu_map.items():
        if keyword in text_lower:
            levels.append({'degree': keyword.title(), 'level': level})
    if not levels:
        return [{'degree': 'Not specified', 'level': 0}]
    return sorted(levels, key=lambda x: x['level'], reverse=True)[:2]

def extract_experience(text_lower):
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'experience\s+(?:of\s+)?(\d+)\+?\s*years?',
        r'(\d+)\s*-\s*\d+\s*years?\s+experience',
        r'(\d{4})\s*[-–]\s*(present|current|now|\d{4})',
    ]
    years = []
    for pat in patterns[:3]:
        matches = re.findall(pat, text_lower)
        years.extend([int(m) for m in matches if int(m) < 50])
    if years:
        return max(years)

    date_matches = re.findall(r'(\d{4})\s*[-–]\s*(present|current|\d{4})', text_lower)
    total = 0
    for start, end in date_matches:
        end_year = 2024 if end in ['present', 'current'] else int(end)
        diff = end_year - int(start)
        if 0 < diff < 40:
            total += diff
    return min(total, 30) if total else 0

def extract_sections(text):
    section_headers = ['summary', 'objective', 'experience', 'education',
                       'skills', 'projects', 'certifications', 'achievements']
    sections = {}
    lines = text.split('\n')
    current = 'general'
    buffer = []
    for line in lines:
        line_lower = line.strip().lower()
        matched = next((h for h in section_headers if line_lower.startswith(h)), None)
        if matched and len(line.strip()) < 30:
            if buffer:
                sections[current] = '\n'.join(buffer).strip()
            current = matched
            buffer = []
        else:
            buffer.append(line)
    if buffer:
        sections[current] = '\n'.join(buffer).strip()
    return sections
