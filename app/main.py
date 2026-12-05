"""FastAPI application entry point for Bug Detector API."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from scipy.sparse import hstack

from app.codebert_predictor import CodeBERTPredictor
from core.config import settings
from core.logging import logger
from core.preprocessing import CodeFeatureExtractor, CodePreprocessor

# Global model state
model = None
tfidf = None
code_feature_extractor: Optional[CodeFeatureExtractor] = None
code_preprocessor: Optional[CodePreprocessor] = None
codebert_predictor: Optional[CodeBERTPredictor] = None
use_codebert: bool = False


class CodeInput(BaseModel):
    """Input payload for single code analysis."""

    code: str
    project: Optional[str] = None


class BatchCodeInput(BaseModel):
    """Input payload for batch code analysis."""

    codes: List[str]


def load_models():
    """Load trained models from bug_detector_models (CodeBERT preferred, ML fallback)."""
    global model, tfidf, code_feature_extractor, code_preprocessor, codebert_predictor, use_codebert

    code_preprocessor = CodePreprocessor()
    code_feature_extractor = CodeFeatureExtractor()
    code_feature_extractor.fit([""])

    # Load feature names if available
    if settings.code_features_path.exists():
        try:
            code_feature_extractor.feature_names_ = joblib.load(settings.code_features_path)
            logger.info(f"Loaded feature names from {settings.code_features_path}")
        except Exception as exc:
            logger.warning(f"Could not load feature names: {exc}")

    # 1. Try loading CodeBERT first
    codebert_predictor = CodeBERTPredictor()
    if codebert_predictor.load_model(settings.codebert_dir):
        use_codebert = True
        logger.info("Primary backend ready: CodeBERT")
    else:
        use_codebert = False

    # 2. Try loading traditional ML fallback artifacts safely
    if settings.tfidf_vectorizer_path.exists():
        try:
            tfidf = joblib.load(settings.tfidf_vectorizer_path)
            logger.info(f"Loaded TF-IDF vectorizer from {settings.tfidf_vectorizer_path}")
        except Exception as exc:
            logger.warning(f"Could not load TF-IDF vectorizer: {exc}")
            tfidf = None

    if settings.best_model_path.exists():
        try:
            model = joblib.load(settings.best_model_path)
            logger.info(f"Loaded traditional ML model from {settings.best_model_path}")
        except Exception as exc:
            logger.warning(
                f"Could not load traditional ML model ({settings.best_model_path}): {exc}. "
                "Using CodeBERT if available."
            )
            model = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize models on application startup."""
    logger.info(f"Starting Bug Detector API (model_dir={settings.model_dir})...")
    load_models()
    yield


app = FastAPI(
    title="Bug Detector API",
    description="API d'analyse et de détection de bugs dans le code C (CodeBERT + métriques statiques)",
    version="2.0.0",
    lifespan=lifespan,
)


def _ensure_preprocessors():
    global code_feature_extractor, code_preprocessor
    if code_preprocessor is None:
        code_preprocessor = CodePreprocessor()
    if code_feature_extractor is None:
        code_feature_extractor = CodeFeatureExtractor()
        code_feature_extractor.fit([""])


def _predict_traditional(code: str) -> tuple[bool, float]:
    code_clean = code_preprocessor.transform([code])[0]
    code_features = code_feature_extractor.transform([code])
    code_tfidf = tfidf.transform([code_clean])
    X = hstack([code_tfidf, code_features.values])
    probability = float(model.predict_proba(X)[0, 1])
    is_buggy = bool(model.predict(X)[0] == 1)
    return is_buggy, probability


def _build_prediction_response(
    is_buggy: bool, bug_probability: float, code_metrics: Dict[str, Any], backend: str
) -> Dict[str, Any]:
    """Build unified structured JSON response for /predict."""
    display_prob = bug_probability if is_buggy else (1.0 - bug_probability)
    if bug_probability >= 0.75:
        risk_level = "ÉLEVÉ"
    elif bug_probability >= 0.45:
        risk_level = "MODÉRÉ"
    else:
        risk_level = "FAIBLE"

    complexity_score = min(
        100,
        int(
            (code_metrics["num_if"] * 5)
            + (code_metrics["num_for"] * 7)
            + (code_metrics["num_while"] * 7)
            + (code_metrics["max_nesting"] * 10)
        ),
    )

    warnings = []
    if code_metrics["num_malloc"] > 0 and code_metrics["num_free"] == 0:
        warnings.append("Mémoire allouée (malloc) sans libération (free) détectée.")
    if code_metrics["num_pointer"] > 5 and code_metrics["num_null_check"] == 0:
        warnings.append("Utilisation élevée de pointeurs sans vérification NULL.")
    if code_metrics["num_dangerous_funcs"] > 0:
        warnings.append("Fonctions à risque détectées (strcpy, strcat, sprintf, gets, scanf).")
    if code_metrics["max_nesting"] > 4:
        warnings.append("Profondeur d'imbrication élevée — flux de contrôle complexe.")
    if not code_metrics["has_return"]:
        warnings.append("Aucune instruction return détectée dans la fonction.")

    return {
        "prediction": {
            "is_buggy": bool(is_buggy),
            "label": "BUGGY" if is_buggy else "SECURE",
            "bug_probability": round(bug_probability * 100, 2),
            "confidence": round(display_prob * 100, 2),
            "backend": backend,
        },
        "statistics": {
            "lines_of_code": int(code_metrics["num_lines"]) + 1,
            "code_length": int(code_metrics["length"]),
            "complexity_score": complexity_score,
            "risk_level": risk_level,
        },
        "code_analysis": {
            "control_flow": {
                "if_statements": int(code_metrics["num_if"]),
                "for_loops": int(code_metrics["num_for"]),
                "while_loops": int(code_metrics["num_while"]),
                "switch_statements": int(code_metrics["num_switch"]),
                "max_nesting": int(code_metrics["max_nesting"]),
            },
            "memory_operations": {
                "malloc_calls": int(code_metrics["num_malloc"]),
                "free_calls": int(code_metrics["num_free"]),
                "memcpy_calls": int(code_metrics["num_memcpy"]),
                "pointer_usage": int(code_metrics["num_pointer"]),
            },
            "safety_checks": {
                "has_return": bool(code_metrics["has_return"]),
                "null_checks": int(code_metrics["num_null_check"]),
                "dangerous_functions": int(code_metrics["num_dangerous_funcs"]),
            },
        },
        "warnings": warnings,
    }


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the Sky-Blue & White web interface."""
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Bug Detector API</h1><p>Documentation: /docs</p>")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    codebert_loaded = bool(use_codebert and codebert_predictor and codebert_predictor.loaded)
    trad_loaded = model is not None and tfidf is not None
    return {
        "status": "healthy" if (codebert_loaded or trad_loaded) else "degraded",
        "model_type": "codebert" if codebert_loaded else ("traditional" if trad_loaded else "none"),
        "codebert_loaded": codebert_loaded,
        "traditional_loaded": trad_loaded,
    }


@app.get("/healthz")
async def healthz():
    """Detailed health endpoint reporting artifacts in bug_detector_models."""
    codebert_loaded = bool(use_codebert and codebert_predictor and codebert_predictor.loaded)
    trad_loaded = model is not None and tfidf is not None
    backend = "codebert" if codebert_loaded else ("traditional" if trad_loaded else "none")
    return {
        "status": "healthy" if (codebert_loaded or trad_loaded) else "degraded",
        "backend": backend,
        "app_version": app.version,
        "model_dir": str(settings.model_dir),
        "codebert_loaded": codebert_loaded,
        "traditional_loaded": trad_loaded,
        "artifacts": {
            "codebert_dir": str(settings.codebert_dir),
            "codebert_exists": settings.codebert_dir.exists(),
            "best_model_path": str(settings.best_model_path),
            "best_model_exists": settings.best_model_path.exists(),
            "tfidf_vectorizer_exists": settings.tfidf_vectorizer_path.exists(),
        },
    }


@app.get("/version")
async def version():
    """Return application and active model version information."""
    codebert_loaded = bool(use_codebert and codebert_predictor and codebert_predictor.loaded)
    backend = "codebert" if codebert_loaded else ("traditional" if (model and tfidf) else "none")
    info: Dict[str, Any] = {
        "app_version": app.version,
        "backend": backend,
        "model_dir": str(settings.model_dir),
    }
    if codebert_loaded:
        info["device"] = str(codebert_predictor.device)
    return info


@app.post("/predict")
async def predict_bug(input_data: CodeInput):
    """Predict if a C function contains a bug."""
    if not input_data.code or not input_data.code.strip():
        raise HTTPException(status_code=400, detail="Le code fourni est vide.")

    _ensure_preprocessors()
    code_metrics = code_feature_extractor.transform([input_data.code]).iloc[0].to_dict()

    if use_codebert and codebert_predictor and codebert_predictor.loaded:
        try:
            pred = codebert_predictor.predict(input_data.code)
            return _build_prediction_response(
                is_buggy=pred["is_buggy"],
                bug_probability=pred["probability"],
                code_metrics=code_metrics,
                backend="codebert",
            )
        except Exception as exc:
            logger.error(f"CodeBERT prediction error: {exc}")
            raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    if model is not None and tfidf is not None:
        try:
            is_buggy, probability = _predict_traditional(input_data.code)
            return _build_prediction_response(
                is_buggy=is_buggy,
                bug_probability=probability,
                code_metrics=code_metrics,
                backend="traditional",
            )
        except Exception as exc:
            logger.error(f"Traditional prediction error: {exc}")
            raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    raise HTTPException(
        status_code=503,
        detail="Aucun modèle chargé. Vérifiez le dossier bug_detector_models.",
    )


@app.post("/predict_batch")
async def predict_batch(payload: BatchCodeInput):
    """Predict bugs for multiple C code snippets."""
    _ensure_preprocessors()
    results = []

    if use_codebert and codebert_predictor and codebert_predictor.loaded:
        for code in payload.codes:
            pred = codebert_predictor.predict(code)
            results.append({"is_buggy": pred["is_buggy"], "probability": pred["probability"]})
        return {"backend": "codebert", "predictions": results}

    if model is not None and tfidf is not None:
        for code in payload.codes:
            is_buggy, prob = _predict_traditional(code)
            results.append({"is_buggy": is_buggy, "probability": prob})
        return {"backend": "traditional", "predictions": results}

    raise HTTPException(status_code=503, detail="Aucun modèle chargé.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
