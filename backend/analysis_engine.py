from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance


@dataclass
class Finding:
    title: str
    severity: str
    summary: str
    evidence: str
    recommendation: str


class DataDoctorEngine:
    """Diagnose common reasons why an ML model may be underperforming."""

    def __init__(self, df: pd.DataFrame, target: Optional[str] = None, problem_type: Optional[str] = None):
        self.df = df.copy()
        self.target = target if target and target in df.columns else None
        self.problem_type = problem_type
        self.findings: List[Finding] = []
        self.recommended_models: List[Dict[str, Any]] = []

    def run(self, metric_name: Optional[str] = None, metric_value: Optional[float] = None) -> Dict[str, Any]:
        self._basic_cleanup()
        inferred_problem_type = self._infer_problem_type()
        profile = self._build_profile()

        self._check_missingness(profile)
        self._check_duplicates(profile)
        self._check_constant_and_sparse(profile)
        self._check_class_imbalance(profile)
        self._check_cardinality(profile)
        self._check_potential_leakage(profile)
        self._check_outliers(profile)
        self._check_target_quality(profile)

        benchmark = None
        if self.target:
            benchmark = self._run_benchmark_models(inferred_problem_type)
            self._convert_benchmark_to_findings(benchmark, metric_name, metric_value)

        self._build_model_recommendations(profile, inferred_problem_type)

        summary = self._create_summary(profile, inferred_problem_type, benchmark)
        return {
            "summary": summary,
            "profile": profile,
            "findings": [asdict(f) for f in self.findings],
            "recommended_models": self.recommended_models,
            "benchmark": benchmark,
        }

    def _basic_cleanup(self) -> None:
        self.df.columns = [str(c).strip() for c in self.df.columns]

    def _infer_problem_type(self) -> str:
        if self.problem_type in {"classification", "regression"}:
            return self.problem_type
        if not self.target:
            return "classification"
        target_series = self.df[self.target]
        if pd.api.types.is_numeric_dtype(target_series):
            unique_count = target_series.nunique(dropna=True)
            if unique_count <= 10:
                return "classification"
            return "regression"
        return "classification"

    def _build_profile(self) -> Dict[str, Any]:
        df = self.df
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in df.columns if c not in numeric_cols]
        feature_cols = [c for c in df.columns if c != self.target]
        return {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "feature_count": int(len(feature_cols)),
            "numeric_features": int(len([c for c in numeric_cols if c != self.target])),
            "categorical_features": int(len([c for c in categorical_cols if c != self.target])),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "target": self.target,
            "target_missing": int(df[self.target].isna().sum()) if self.target else 0,
        }

    def _check_missingness(self, profile: Dict[str, Any]) -> None:
        missing_ratio = (self.df.isna().mean() * 100).sort_values(ascending=False)
        heavy_missing = missing_ratio[missing_ratio >= 25]
        moderate_missing = missing_ratio[(missing_ratio >= 10) & (missing_ratio < 25)]

        if len(heavy_missing) > 0:
            top_cols = ", ".join([f"{col} ({val:.1f}%)" for col, val in heavy_missing.head(5).items()])
            self.findings.append(Finding(
                title="High missingness detected",
                severity="high",
                summary="Several columns have substantial null values that can destabilize model training.",
                evidence=f"Columns with >=25% missing values: {top_cols}",
                recommendation="Impute strategically, add missing-indicator flags, or drop columns with low business value.",
            ))
        elif len(moderate_missing) > 0:
            top_cols = ", ".join([f"{col} ({val:.1f}%)" for col, val in moderate_missing.head(5).items()])
            self.findings.append(Finding(
                title="Moderate missingness present",
                severity="medium",
                summary="Missing data may be weakening feature signal.",
                evidence=f"Columns with 10-25% missing values: {top_cols}",
                recommendation="Use robust imputers and compare performance with and without these columns.",
            ))

    def _check_duplicates(self, profile: Dict[str, Any]) -> None:
        dupes = profile["duplicate_rows"]
        if dupes > 0:
            ratio = dupes / max(profile["rows"], 1) * 100
            sev = "high" if ratio > 5 else "medium"
            self.findings.append(Finding(
                title="Duplicate rows found",
                severity=sev,
                summary="Duplicates can create misleading performance and inflate confidence in learned patterns.",
                evidence=f"Found {dupes} duplicate rows ({ratio:.2f}% of dataset).",
                recommendation="Deduplicate before train/test split and confirm whether repeated observations are intentional.",
            ))

    def _check_constant_and_sparse(self, profile: Dict[str, Any]) -> None:
        constant_cols = [c for c in self.df.columns if self.df[c].nunique(dropna=False) <= 1 and c != self.target]
        if constant_cols:
            self.findings.append(Finding(
                title="Constant features detected",
                severity="medium",
                summary="Some features carry no predictive signal.",
                evidence=f"Constant or near-constant columns: {', '.join(constant_cols[:8])}",
                recommendation="Remove zero-variance features from the training set.",
            ))

    def _check_class_imbalance(self, profile: Dict[str, Any]) -> None:
        if not self.target:
            return
        if self._infer_problem_type() != "classification":
            return
        counts = self.df[self.target].value_counts(dropna=True)
        if len(counts) < 2:
            return
        majority = counts.max()
        minority = counts.min()
        imbalance_ratio = majority / max(minority, 1)
        if imbalance_ratio >= 3:
            self.findings.append(Finding(
                title="Class imbalance risk",
                severity="high" if imbalance_ratio >= 8 else "medium",
                summary="The target distribution is skewed, which can make accuracy look better than true model quality.",
                evidence=f"Largest class has {majority} rows; smallest class has {minority}; imbalance ratio {imbalance_ratio:.2f}:1.",
                recommendation="Use stratified splits, class weights, F1/ROC-AUC, resampling, or focal-loss style approaches.",
            ))

    def _check_cardinality(self, profile: Dict[str, Any]) -> None:
        high_card_cols = []
        for col in self.df.columns:
            if col == self.target:
                continue
            if self.df[col].dtype == "object" or str(self.df[col].dtype).startswith("category"):
                unique_count = self.df[col].nunique(dropna=True)
                if unique_count > min(50, max(10, len(self.df) * 0.1)):
                    high_card_cols.append((col, unique_count))
        if high_card_cols:
            evidence = ", ".join([f"{c} ({u} unique)" for c, u in high_card_cols[:5]])
            self.findings.append(Finding(
                title="High-cardinality categorical features",
                severity="medium",
                summary="Some categorical features may create sparse encodings and unstable generalization.",
                evidence=evidence,
                recommendation="Consider target encoding, hashing, frequency encoding, or CatBoost-style handling.",
            ))

    def _check_potential_leakage(self, profile: Dict[str, Any]) -> None:
        if not self.target:
            return
        target_series = self.df[self.target]
        suspicious_cols = []

        for col in self.df.columns:
            if col == self.target:
                continue
            series = self.df[col]
            if pd.api.types.is_numeric_dtype(series) and pd.api.types.is_numeric_dtype(target_series):
                valid = pd.concat([series, target_series], axis=1).dropna()
                if len(valid) > 5:
                    corr = valid.iloc[:, 0].corr(valid.iloc[:, 1])
                    if corr is not None and abs(corr) >= 0.95:
                        suspicious_cols.append((col, f"corr={corr:.2f}"))
            else:
                if series.astype(str).equals(target_series.astype(str)):
                    suspicious_cols.append((col, "identical to target"))

        if suspicious_cols:
            evidence = ", ".join([f"{c} ({e})" for c, e in suspicious_cols[:5]])
            self.findings.append(Finding(
                title="Potential target leakage",
                severity="high",
                summary="One or more features look too closely tied to the target and may be leaking future or label information.",
                evidence=evidence,
                recommendation="Remove post-outcome features, audit feature generation timing, and validate with time-aware splits if needed.",
            ))

    def _check_outliers(self, profile: Dict[str, Any]) -> None:
        numeric_cols = [c for c in self.df.select_dtypes(include=[np.number]).columns if c != self.target]
        if not numeric_cols:
            return
        flagged = []
        for col in numeric_cols[:20]:
            series = self.df[col].dropna()
            if len(series) < 10:
                continue
            q1, q3 = np.percentile(series, [25, 75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_ratio = ((series < lower) | (series > upper)).mean() * 100
            if outlier_ratio >= 5:
                flagged.append((col, outlier_ratio))
        if flagged:
            evidence = ", ".join([f"{c} ({r:.1f}% outliers)" for c, r in flagged[:5]])
            self.findings.append(Finding(
                title="Outlier-heavy numeric features",
                severity="medium",
                summary="Extreme values may be distorting loss functions and hurting robustness.",
                evidence=evidence,
                recommendation="Compare winsorization, log transforms, robust scalers, or tree-based models.",
            ))

    def _check_target_quality(self, profile: Dict[str, Any]) -> None:
        if not self.target:
            return
        target_missing = profile["target_missing"]
        if target_missing > 0:
            self.findings.append(Finding(
                title="Missing target labels",
                severity="high",
                summary="Rows without target values reduce usable training data and can bias evaluation.",
                evidence=f"Target column has {target_missing} missing values.",
                recommendation="Drop unlabeled rows from supervised training or isolate them for inference-only workflows.",
            ))

    def _run_benchmark_models(self, problem_type: str) -> Optional[Dict[str, Any]]:
        df = self.df.dropna(subset=[self.target]).copy()
        if len(df) < 30:
            return None

        X = df.drop(columns=[self.target])
        y = df[self.target]

        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = [c for c in X.columns if c not in numeric_features]

        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
            ]
        )

        stratify = y if problem_type == "classification" and y.nunique() > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )

        if problem_type == "classification":
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
            }
            scores = []
            for name, model in models.items():
                pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                record = {
                    "model": name,
                    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "f1": round(float(f1_score(y_test, preds, average="weighted")), 4),
                }
                if y.nunique() == 2:
                    probs = pipe.predict_proba(X_test)[:, 1]
                    record["roc_auc"] = round(float(roc_auc_score(y_test, probs)), 4)
                scores.append(record)
            best = max(scores, key=lambda r: r.get("f1", 0.0))
        else:
            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest Regressor": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
            }
            scores = []
            for name, model in models.items():
                pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                scores.append({
                    "model": name,
                    "r2": round(float(r2_score(y_test, preds)), 4),
                    "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                })
            best = max(scores, key=lambda r: r.get("r2", -math.inf))

        # Feature importance snapshot using random forest family when possible
        feature_signals = []
        try:
            if problem_type == "classification":
                importance_model = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
                ])
            else:
                importance_model = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
                ])
            importance_model.fit(X_train, y_train)
            perm = permutation_importance(importance_model, X_test, y_test, n_repeats=5, random_state=42)
            feature_signals = [
                {"feature": feat, "importance": round(float(imp), 4)}
                for feat, imp in sorted(zip(X.columns.tolist(), perm.importances_mean), key=lambda x: x[1], reverse=True)[:8]
            ]
        except Exception:
            feature_signals = []

        return {
            "problem_type": problem_type,
            "benchmark_scores": scores,
            "best_model": best,
            "top_feature_signals": feature_signals,
        }

    def _convert_benchmark_to_findings(
        self,
        benchmark: Optional[Dict[str, Any]],
        metric_name: Optional[str],
        metric_value: Optional[float],
    ) -> None:
        if not benchmark:
            return
        best = benchmark["best_model"]
        if benchmark["problem_type"] == "classification":
            internal_score = best.get("f1", best.get("accuracy", 0.0))
            if internal_score < 0.7:
                self.findings.append(Finding(
                    title="Baseline benchmark is weak",
                    severity="high",
                    summary="Even a quick benchmark struggles, which suggests data quality or feature issues rather than just model choice.",
                    evidence=f"Best quick model: {best['model']} with weighted F1={internal_score:.3f}.",
                    recommendation="Focus on feature quality, leakage checks, class balancing, and richer signal engineering before tuning deeper models.",
                ))
        else:
            internal_score = best.get("r2", 0.0)
            if internal_score < 0.4:
                self.findings.append(Finding(
                    title="Regression signal appears weak",
                    severity="high",
                    summary="Quick baseline models explain limited variance, indicating noisy target behavior or missing predictive features.",
                    evidence=f"Best quick model: {best['model']} with R²={internal_score:.3f}.",
                    recommendation="Review target definition, engineer domain-specific features, and inspect outliers or label noise.",
                ))

        if metric_name and metric_value is not None:
            bench_key = "f1" if benchmark["problem_type"] == "classification" else "r2"
            bench_score = best.get(bench_key)
            if bench_score is not None and metric_value + 1e-6 < bench_score:
                self.findings.append(Finding(
                    title="Your current model is under benchmark",
                    severity="high",
                    summary="The uploaded performance is below a simple automated benchmark, so there is likely a pipeline or modeling issue.",
                    evidence=f"Uploaded {metric_name}={metric_value:.3f}; internal benchmark {best['model']} reached {bench_key}={bench_score:.3f}.",
                    recommendation="Recheck preprocessing parity between train and inference, encoding logic, leakage handling, and split strategy.",
                ))

    def _build_model_recommendations(self, profile: Dict[str, Any], problem_type: str) -> None:
        rows = profile["rows"]
        categorical = profile["categorical_features"]
        numeric = profile["numeric_features"]

        recommendations = []
        if problem_type == "classification":
            if categorical > numeric:
                recommendations.append({
                    "model": "CatBoost / LightGBM",
                    "why": "Handles mixed tabular data and categorical signal efficiently with minimal preprocessing.",
                    "best_for": "Structured classification with missing values and medium-sized datasets.",
                })
            if rows < 5000:
                recommendations.append({
                    "model": "XGBoost / Random Forest",
                    "why": "Strong tabular performance with robustness to non-linear relationships and limited data size.",
                    "best_for": "Fast experimentation and interpretable feature ranking.",
                })
            recommendations.append({
                "model": "Logistic Regression + calibrated thresholds",
                "why": "Excellent diagnostic baseline to validate whether complex models are actually needed.",
                "best_for": "Imbalanced problems where probability control matters.",
            })
        else:
            recommendations.append({
                "model": "LightGBM / XGBoost Regressor",
                "why": "Excellent for structured regression with non-linear interactions and mixed feature quality.",
                "best_for": "Business forecasting, pricing, and score prediction problems.",
            })
            if numeric >= categorical:
                recommendations.append({
                    "model": "ElasticNet / Linear Regression baseline",
                    "why": "Useful to verify whether the target is mostly linear before adding complexity.",
                    "best_for": "Feature diagnostics and stable baseline comparisons.",
                })
            recommendations.append({
                "model": "Random Forest Regressor",
                "why": "Strong robustness to outliers and interaction effects without heavy tuning.",
                "best_for": "Noisy regression datasets.",
            })

        self.recommended_models = recommendations[:3]

    def _create_summary(self, profile: Dict[str, Any], problem_type: str, benchmark: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        severity_order = {"high": 3, "medium": 2, "low": 1}
        sorted_findings = sorted(self.findings, key=lambda f: severity_order.get(f.severity, 0), reverse=True)
        top_issues = [f.title for f in sorted_findings[:3]]
        health_score = 100 - min(80, len([f for f in self.findings if f.severity == "high"]) * 18 + len([f for f in self.findings if f.severity == "medium"]) * 9)
        return {
            "dataset_health_score": max(20, health_score),
            "problem_type": problem_type,
            "top_issues": top_issues,
            "benchmark_available": benchmark is not None,
            "executive_summary": self._build_executive_summary(sorted_findings, benchmark),
        }

    def _build_executive_summary(self, sorted_findings: List[Finding], benchmark: Optional[Dict[str, Any]]) -> str:
        if not sorted_findings:
            base = "The dataset looks reasonably healthy for an initial training cycle, with no obvious structural blockers detected."
        else:
            issue_text = ", ".join([f.title.lower() for f in sorted_findings[:3]])
            base = f"The strongest signals behind model underperformance appear to be {issue_text}."
        if benchmark:
            best = benchmark["best_model"]
            if benchmark["problem_type"] == "classification":
                base += f" A quick internal benchmark reached weighted F1 {best.get('f1', 0.0):.3f} using {best['model']}."
            else:
                base += f" A quick internal benchmark reached R² {best.get('r2', 0.0):.3f} using {best['model']}."
        base += " The next best move is to fix the highest-severity data issues first, then compare a stronger tabular baseline against the current pipeline."
        return base
