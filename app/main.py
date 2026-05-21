import os
import time
import uuid
import pandas as pd
from fastapi import FastAPI, Response, status, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

# Import schemas and utils
from app.schema import MOSFETDataInput, PredictionResponse, ReportRequest, ReportResponse
from app.utils import load_model, generate_deterministic_report, generate_genai_report

# Initialize FastAPI App
app = FastAPI(
    title="Auto-Scaling ML Platform with GenAI",
    description="FastAPI endpoint for MOSFET health classification and Generative diagnostics",
    version="1.0.0"
)

# Prometheus Instrumentation Metrics
REQUEST_COUNT = Counter(
    "http_requests_total", 
    "Total HTTP requests handled by the platform", 
    ["method", "endpoint"]
)
PREDICTION_COUNT = Counter(
    "predictions_total", 
    "Total machine learning predictions executed", 
    ["status"]
)
LATENCY = Histogram(
    "request_latency_seconds", 
    "Telemetry request latencies in seconds", 
    ["endpoint"]
)

@app.on_event("startup")
def startup_event():
    """
    Load the trained model pipeline on application startup.
    This caches the model so subsequent predict requests are lightning-fast.
    """
    try:
        load_model()
        print("--- Machine Learning Model Pipeline loaded successfully ---")
    except Exception as e:
        print(f"--- Warning: Could not pre-load model pipeline: {str(e)} ---")

@app.get("/", response_class=JSONResponse)
def health_check():
    """
    Application Health Check.
    Returns status, model load status, and operational endpoints.
    """
    REQUEST_COUNT.labels(method="GET", endpoint="/").inc()
    
    model_loaded = False
    try:
        load_model()
        model_loaded = True
    except Exception:
        pass
        
    return {
        "status": "healthy",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_loaded": model_loaded,
        "endpoints": {
            "health": "/",
            "dashboard": "/dashboard",
            "predict": "/predict",
            "generate_report": "/generate-report",
            "metrics": "/metrics"
        }
    }

@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard():
    """
    Serves the beautiful dark-mode glassmorphism analytics dashboard.
    """
    REQUEST_COUNT.labels(method="GET", endpoint="/dashboard").inc()
    
    html_path = os.path.join(os.path.dirname(__file__), 'index.html')
    if not os.path.exists(html_path):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dashboard HTML file not found."
        )
        
    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
        
    return HTMLResponse(content=html_content)

@app.post("/predict", response_model=PredictionResponse, response_class=JSONResponse)
def predict_health(input_data: MOSFETDataInput):
    """
    Execute machine learning prediction for a single MOSFET telemetry record.
    Uses cached scikit-learn pipeline (StandardScaler + RandomForest).
    """
    start_time = time.time()
    REQUEST_COUNT.labels(method="POST", endpoint="/predict").inc()
    
    try:
        pipeline = load_model()
        
        # Load pydantic data into a pandas DataFrame (matching training structure)
        data_df = pd.DataFrame([{
            'V_in': input_data.V_in,
            'I_load': input_data.I_load,
            'T_junction': input_data.T_junction,
            'V_ripple': input_data.V_ripple,
            'OperatingHours': input_data.OperatingHours
        }])
        
        # Compute prediction and failure probability (class 1)
        pred = pipeline.predict(data_df)[0]
        prob = pipeline.predict_proba(data_df)[0][1]
        
        status_label = "CRITICAL" if pred == 1 else "HEALTHY"
        
        # Increment prediction counters
        PREDICTION_COUNT.labels(status=status_label).inc()
        
        # Track latency
        latency = time.time() - start_time
        LATENCY.labels(endpoint="/predict").observe(latency)
        
        return PredictionResponse(
            failure_predicted=bool(pred),
            probability=float(prob),
            status=status_label,
            metrics_log_id=str(uuid.uuid4())
        )
        
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
            detail=str(fnf)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/generate-report", response_model=ReportResponse, response_class=JSONResponse)
def get_diagnosis_report(request: ReportRequest):
    """
    Compiles an engineering maintenance and troubleshooting guide.
    Uses Gemini LLM if GEMINI_API_KEY is configured, else falls back
    to a deterministic rule-based report generator.
    """
    start_time = time.time()
    REQUEST_COUNT.labels(method="POST", endpoint="/generate-report").inc()
    
    data = {
        "V_in": request.V_in,
        "I_load": request.I_load,
        "T_junction": request.T_junction,
        "V_ripple": request.V_ripple,
        "OperatingHours": request.OperatingHours,
        "failure_predicted": request.failure_predicted,
        "probability": request.probability,
        "status": request.status
    }
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            report_text = generate_genai_report(data)
            source = "Generative AI"
            print("Successfully compiled diagnostic report using Gemini API.")
        except Exception as ex:
            print(f"Gemini API failure: {str(ex)}. Falling back to deterministic rules.")
            report_text = generate_deterministic_report(data)
            source = "Deterministic Engine (Fallback - API Error)"
    else:
        report_text = generate_deterministic_report(data)
        source = "Deterministic Engine"
        
    # Log report latency
    latency = time.time() - start_time
    LATENCY.labels(endpoint="/generate-report").observe(latency)
    
    return ReportResponse(
        report=report_text,
        source=source
    )

@app.get("/metrics", response_class=PlainTextResponse)
def get_metrics():
    """
    Exposes raw server telemetry metrics formatted for Prometheus scraping.
    """
    REQUEST_COUNT.labels(method="GET", endpoint="/metrics").inc()
    return Response(
        content=generate_latest(), 
        media_type=CONTENT_TYPE_LATEST
    )
