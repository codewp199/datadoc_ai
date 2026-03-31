# DataDoctor AI

DataDoctor AI is a production-style AI debugging copilot for tabular machine learning workflows. It helps diagnose *why* a model is underperforming and suggests practical fixes like a senior ML engineer would.

## Features
- Upload CSV datasets through a polished web UI
- Detect missingness, duplicates, imbalance, leakage, outliers, cardinality issues, and target quality problems
- Run quick benchmark baselines when a target column is provided
- Recommend suitable tabular models based on dataset structure
- Explain issues and fixes in plain English

## Tech Stack
- FastAPI
- Pandas / NumPy
- Scikit-learn
- HTML / CSS / JavaScript frontend served by FastAPI

## Project Structure
```text
backend/
  analysis_engine.py
  main.py
  static/
    app.js
    style.css
  templates/
    index.html
data/
  sample_customer_churn.csv
requirements.txt
README.md
```

## Run Locally (PowerShell)
```powershell
cd C:\path\to\datadoctor_ai
py -3.12 -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
cd .\backend
python -m uvicorn main:app --reload
```

Then open:
`http://127.0.0.1:8000`

## Notes
- Use the included sample file: `data/sample_customer_churn.csv`
- Best results come from supervised datasets with a valid target column
- This is version 1 and intentionally optimized for smooth local execution
