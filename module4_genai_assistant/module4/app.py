from flask import Flask, jsonify, render_template, request
from rag_engine import generate_response, SUGGESTED_QUESTIONS, HR_CONTEXT

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json()
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'error': 'Query is required'}), 400
    result = generate_response(query)
    return jsonify(result)

@app.route('/api/suggestions')
def suggestions():
    return jsonify({'suggestions': SUGGESTED_QUESTIONS})

@app.route('/api/snapshot')
def snapshot():
    return jsonify(HR_CONTEXT)

if __name__ == '__main__':
    app.run(debug=True, port=5003)
