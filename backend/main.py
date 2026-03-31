from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from analysis_engine import DataDoctorEngine

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="DataDoctor AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "app": "DataDoctor AI"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/analyze")
async def analyze_dataset(
    file: UploadFile = File(...),
    target: Optional[str] = Form(default=None),
    problem_type: Optional[str] = Form(default=None),
    metric_name: Optional[str] = Form(default=None),
    metric_value: Optional[str] = Form(default=None),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    try:
        raw = await file.read()
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

    parsed_metric_value = None
    if metric_value:
        try:
            parsed_metric_value = float(metric_value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Metric value must be numeric.") from exc

    engine = DataDoctorEngine(df=df, target=target, problem_type=problem_type)
    result = engine.run(metric_name=metric_name, metric_value=parsed_metric_value)
    return result
