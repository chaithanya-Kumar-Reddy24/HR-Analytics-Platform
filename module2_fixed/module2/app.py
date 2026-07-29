from flask import Flask, jsonify, render_template, request
from analytics import (get_overview, get_attrition_analysis,
                       get_performance_forecast, get_skill_gap_analysis,
                       get_workforce_forecast)

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/overview')
def overview():
    return jsonify(get_overview())

@app.route('/api/attrition')
def attrition():
    dept = request.args.get('dept', None)
    return jsonify(get_attrition_analysis(dept))

@app.route('/api/performance')
def performance():
    dept = request.args.get('dept', None)
    return jsonify(get_performance_forecast(dept))

@app.route('/api/skill-gap')
def skill_gap():
    return jsonify(get_skill_gap_analysis())

@app.route('/api/forecast')
def forecast():
    return jsonify(get_workforce_forecast())

if __name__ == '__main__':
    app.run(debug=True, port=5001)
