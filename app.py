"""
app.py — Flask web server for Health AI System
Run:  python app.py
Open: http://127.0.0.1:5000
"""

import os, json, pickle
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from datetime import datetime

app = Flask(__name__)

# ── Load models & metadata ──────────────────────────────────────────────────
def load_pickle(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None

diabetes_model  = load_pickle('models/diabetes_model.pkl')
diabetes_scaler = load_pickle('models/diabetes_scaler.pkl')
diabetes_fi     = load_pickle('models/diabetes_feature_importance.pkl') or {}

heart_model     = load_pickle('models/heart_model.pkl')
heart_scaler    = load_pickle('models/heart_scaler.pkl')
heart_fi        = load_pickle('models/heart_feature_importance.pkl') or {}

meta = {}
if os.path.exists('models/meta.json'):
    with open('models/meta.json') as f:
        meta = json.load(f)

# In-memory history (replace with DB in production)
history = []

# ── Pages ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/diabetes')
def diabetes_page():
    return render_template('diabetes.html')

@app.route('/heart')
def heart_page():
    return render_template('heart.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

# ── API: predict diabetes ────────────────────────────────────────────────────
@app.route('/api/predict/diabetes', methods=['POST'])
def predict_diabetes():
    if diabetes_model is None:
        return jsonify({'error': 'Model not trained. Run train_models.py first.'}), 503

    d = request.json
    try:
        features = np.array([[
            float(d['pregnancies']),
            float(d['glucose']),
            float(d['blood_pressure']),
            float(d['skin_thickness']),
            float(d['insulin']),
            float(d['bmi']),
            float(d['dpf']),
            float(d['age'])
        ]])
        scaled   = diabetes_scaler.transform(features)
        pred     = int(diabetes_model.predict(scaled)[0])
        prob     = float(diabetes_model.predict_proba(scaled)[0][1])

        risk     = 'High' if prob >= 0.65 else 'Medium' if prob >= 0.35 else 'Low'
        color    = '#dc2626' if risk == 'High' else '#f59e0b' if risk == 'Medium' else '#16a34a'

        # Feature importance sorted
        fi_sorted = sorted(diabetes_fi.items(), key=lambda x: x[1], reverse=True)
        fi_sorted = [{'feature': k, 'importance': round(v * 100, 1)} for k, v in fi_sorted]

        result = {
            'disease':     'Diabetes',
            'prediction':  pred,
            'label':       'Diabetic' if pred == 1 else 'Non-Diabetic',
            'probability': round(prob * 100, 1),
            'risk':        risk,
            'color':       color,
            'features':    fi_sorted,
            'model':       meta.get('diabetes', {}).get('best_model', 'ML Model'),
            'accuracy':    meta.get('diabetes', {}).get('accuracy', 'N/A'),
            'timestamp':   datetime.now().strftime('%d %b %Y, %H:%M'),
            'input':       d,
        }
        history.insert(0, result)
        if len(history) > 50:
            history.pop()
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ── API: predict heart disease ───────────────────────────────────────────────
@app.route('/api/predict/heart', methods=['POST'])
def predict_heart():
    if heart_model is None:
        return jsonify({'error': 'Model not trained. Run train_models.py first.'}), 503

    d = request.json
    try:
        features = np.array([[
            float(d['age']),
            float(d['sex']),
            float(d['cp']),
            float(d['trestbps']),
            float(d['chol']),
            float(d['fbs']),
            float(d['restecg']),
            float(d['thalach']),
            float(d['exang']),
            float(d['oldpeak']),
            float(d['slope']),
            float(d['ca']),
            float(d['thal'])
        ]])
        scaled = heart_scaler.transform(features)
        pred   = int(heart_model.predict(scaled)[0])
        prob   = float(heart_model.predict_proba(scaled)[0][1])

        risk   = 'High' if prob >= 0.65 else 'Medium' if prob >= 0.35 else 'Low'
        color  = '#dc2626' if risk == 'High' else '#f59e0b' if risk == 'Medium' else '#16a34a'

        fi_sorted = sorted(heart_fi.items(), key=lambda x: x[1], reverse=True)
        fi_sorted = [{'feature': k, 'importance': round(v * 100, 1)} for k, v in fi_sorted]

        result = {
            'disease':     'Heart Disease',
            'prediction':  pred,
            'label':       'Heart Disease Detected' if pred == 1 else 'No Heart Disease',
            'probability': round(prob * 100, 1),
            'risk':        risk,
            'color':       color,
            'features':    fi_sorted,
            'model':       meta.get('heart', {}).get('best_model', 'ML Model'),
            'accuracy':    meta.get('heart', {}).get('accuracy', 'N/A'),
            'timestamp':   datetime.now().strftime('%d %b %Y, %H:%M'),
            'input':       d,
        }
        history.insert(0, result)
        if len(history) > 50:
            history.pop()
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ── API: history & stats ────────────────────────────────────────────────────
@app.route('/api/history')
def get_history():
    return jsonify(history[:20])

@app.route('/api/stats')
def get_stats():
    d_acc  = meta.get('diabetes', {}).get('accuracy', 0)
    h_acc  = meta.get('heart', {}).get('accuracy', 0)
    total  = len(history)
    high   = sum(1 for h in history if h.get('risk') == 'High')
    return jsonify({
        'diabetes_accuracy': d_acc,
        'heart_accuracy':    h_acc,
        'total_predictions': total,
        'high_risk_count':   high,
        'diabetes_model':    meta.get('diabetes', {}).get('best_model', '—'),
        'heart_model':       meta.get('heart', {}).get('best_model', '—'),
    })

@app.route('/api/meta')
def get_meta():
    return jsonify(meta)

if __name__ == '__main__':
    print("\n  HealthAI running → http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
