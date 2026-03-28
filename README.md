# HealthAI — Smart Disease Prediction & Health Analytics System
### Final Year Engineering Project

---

## Project Structure
```
health_ai/
├── train_models.py      ← Step 1: Train ML models
├── app.py               ← Step 2: Run Flask web server
├── requirements.txt     ← Python dependencies
├── data/                ← Datasets (auto-generated if missing)
│   ├── diabetes.csv
│   └── heart.csv
├── models/              ← Saved models (created by train_models.py)
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   └── meta.json
├── static/
│   └── img/             ← Confusion matrix & ROC curve images
└── templates/
    ├── index.html        ← Landing page
    ├── diabetes.html     ← Diabetes prediction form
    ├── heart.html        ← Heart disease prediction form
    └── dashboard.html    ← Analytics dashboard
```

---

## Setup & Run (Step by Step)

### 1. Install Python (3.9 or higher)
Download from https://python.org

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Add real datasets
- Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
  → Download, rename to `diabetes.csv`, place in `data/` folder
- Heart: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
  → Download, rename to `heart.csv`, place in `data/` folder

If you skip this, the script generates synthetic data automatically.

### 4. Train the models
```bash
python train_models.py
```
This will:
- Load/generate datasets
- Preprocess data (handle missing values, normalize)
- Train 5 ML models for each disease
- Pick the best-performing model
- Save models to `models/` folder
- Generate confusion matrix & ROC curve images

### 5. Start the web server
```bash
python app.py
```

### 6. Open in browser
```
http://127.0.0.1:5000
```

---

## Pages

| URL | Description |
|-----|-------------|
| `/` | Landing page with project overview |
| `/diabetes` | Diabetes prediction form |
| `/heart` | Heart disease prediction form |
| `/dashboard` | Analytics dashboard with charts |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict/diabetes` | POST | Predict diabetes from 8 features |
| `/api/predict/heart` | POST | Predict heart disease from 13 features |
| `/api/history` | GET | Last 20 predictions |
| `/api/stats` | GET | Model accuracy & summary stats |
| `/api/meta` | GET | Full model comparison data |

---

## ML Models Trained
1. Logistic Regression (baseline)
2. Decision Tree
3. Random Forest (ensemble)
4. Support Vector Machine (SVM)
5. Gradient Boosting (usually best)

The model with highest test accuracy is saved and used for predictions.

---

## Datasets
- **Diabetes**: PIMA Indians Diabetes Database (768 records, 8 features)
- **Heart Disease**: UCI Heart Disease Dataset (1025 records, 13 features)

Both available free on Kaggle and UCI ML Repository.

---

## Technologies Used
- **Python** — core language
- **Scikit-learn** — ML models, preprocessing, evaluation
- **Pandas / NumPy** — data manipulation
- **Matplotlib / Seaborn** — plots & confusion matrices
- **Flask** — web framework & REST API
- **HTML/CSS/JavaScript** — frontend UI
- **Chart.js** — interactive charts on dashboard

---

## ⚠ Disclaimer
This system is built for **educational purposes** as a final year engineering project.
It is NOT a substitute for professional medical advice, diagnosis, or treatment.
Always consult a qualified healthcare professional for medical decisions.
