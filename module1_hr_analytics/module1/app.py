from flask import Flask, request, jsonify, render_template
import os, json
from parser import parse_resume
from matcher import match_candidates

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXT = {'pdf', 'txt', 'docx'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/match', methods=['POST'])
def match():
    jd_text = request.form.get('jd_text', '').strip()
    files = request.files.getlist('resumes')

    if not jd_text:
        return jsonify({'error': 'Job description is required'}), 400
    if not files or all(f.filename == '' for f in files):
        return jsonify({'error': 'At least one resume is required'}), 400

    parsed_resumes = []
    for f in files:
        if f and allowed_file(f.filename):
            text = f.read().decode('utf-8', errors='ignore')
            parsed = parse_resume(text, f.filename)
            parsed_resumes.append(parsed)

    if not parsed_resumes:
        return jsonify({'error': 'No valid resumes uploaded'}), 400

    results = match_candidates(jd_text, parsed_resumes)
    return jsonify({'candidates': results, 'total': len(results)})

@app.route('/api/demo', methods=['GET'])
def demo():
    """Return demo results using sample data"""
    from demo_data import SAMPLE_JD, SAMPLE_RESUMES
    from matcher import match_candidates
    results = match_candidates(SAMPLE_JD, SAMPLE_RESUMES)
    return jsonify({'candidates': results, 'total': len(results), 'jd': SAMPLE_JD})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
