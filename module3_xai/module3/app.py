from flask import Flask, jsonify, render_template, request
from xai_engine import (get_employee_explanation, get_all_employees_summary,
                         automl_compare, get_bias_analysis, METRICS)

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/employees')
def employees():
    return jsonify(get_all_employees_summary())

@app.route('/api/explain/<emp_id>')
def explain(emp_id):
    result = get_employee_explanation(emp_id)
    if not result:
        return jsonify({'error': 'Employee not found'}), 404
    return jsonify(result)

@app.route('/api/automl')
def automl():
    results = automl_compare()
    return jsonify({'results': results})

@app.route('/api/bias')
def bias():
    return jsonify(get_bias_analysis())

@app.route('/api/metrics')
def metrics():
    return jsonify(METRICS)

if __name__ == '__main__':
    app.run(debug=True, port=5002)
