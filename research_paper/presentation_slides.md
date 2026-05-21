# Presentation Slides Outline
**Auto-Scaling ML Platform for Power MOSFET Predictive Maintenance**

---

## Slide 1: Title Slide
- **Title**: Auto-Scaling Machine Learning Deployment Platform Using Docker and Kubernetes
- **Subtitle**: Predictive Maintenance of Power MOSFETs with Generative AI Diagnostics
- **Authors**: Engineering Project Group
- **Visuals**: Institutional logo, project architecture icon.

---

## Slide 2: The Problem (Why Does This Matter?)
- **Context**: Power MOSFETs are the backbone of EV battery management, solar inverters, and industrial automation.
- **Problem**: Traditional maintenance is either reactive (run-to-failure) causing expensive downtime, or preventive (schedule-based) wasting functional components.
- **The Gap**: Predictive models exist but struggle with cloud deployment at scale, and their raw numerical outputs (e.g., "99% failure risk") lack actionable engineering context.

---

## Slide 3: Proposed Solution Architecture
- **Data**: 10,000-sample synthetic telemetry dataset mimicking 3 distinct operating regimes.
- **ML Engine**: Scikit-learn Pipeline (StandardScaler + Random Forest) for robust inference.
- **Scalability**: Docker containerization orchestrated by Kubernetes with a Horizontal Pod Autoscaler (HPA).
- **Diagnostics**: Gemini 1.5 Flash Large Language Model (LLM) translates ML predictions into step-by-step repair guides.

---

## Slide 4: Synthetic Dataset & Physics Models
- **Scale**: 10,000 samples (50.2% Failure, 49.8% Healthy).
- **Features**: V_in, I_load, T_junction, V_ripple, OperatingHours.
- **Regimes**:
  - 60% Standard continuous industrial duty
  - 25% High-stress transient spikes
  - 15% Burn-in / End-of-life bimodal distribution
- **Physics**: Real-world physics equations map current/age to T_junction and V_ripple.

---

## Slide 5: Machine Learning Pipeline
- **Algorithm**: Random Forest Classifier (150 estimators, max depth 10).
- **Prevention of Training-Serving Skew**: Unified `model.pkl` ensures the scaler and classifier deploy together exactly as trained.
- **Top Predictive Features**:
  1. Output Voltage Ripple (37.9% importance)
  2. Junction Temperature (27.4% importance)
  3. Operating Hours (19.6% importance)

---

## Slide 6: Model Evaluation Results
- **Validation Set**: 2,000 samples (held-out)
- **Key Metrics**:
  - Accuracy: **87.40%**
  - Precision: **85.26%**
  - Recall: **90.53%** (Critical: we catch >90% of real failures)
  - F1-Score: **87.81%**
  - ROC-AUC: **0.9521**
- **Visual**: Include the Confusion Matrix heatmap (Figure 1).

---

## Slide 7: Cloud-Native Infrastructure & Autoscaling
- **FastAPI**: Asynchronous web server handling predictions.
- **Kubernetes HPA**: 
  - Dynamic scaling from 2 to 10 active pods based on 50% CPU threshold.
- **Load Test Results**: 
  - System absorbed an 85 requests-per-second load spike.
  - Scale-out achieved within ~15-20 seconds.
- **Visual**: Include the HPA Auto-Scaling Response Curve (Figure 4).

---

## Slide 8: Generative AI Diagnostics (The "Actionability" Layer)
- **The Challenge**: A field technician cannot act on "P(Failure)=0.99".
- **The Solution**: Gemini 1.5 Flash API parses the telemetry and outputs:
  - Root Cause Analysis
  - Immediate Safety Procedures
  - Repair / Replacement Steps
- **Fallback**: Built-in deterministic rule engine ensures 100% uptime even if API is offline.

---

## Slide 9: DevOps, CI/CD, and Observability
- **Terraform**: Infrastructure-as-code for rapid GCP/GKE deployment.
- **Helm**: Parameterized Kubernetes manifest packaging.
- **GitHub Actions**: Automated linting, Docker builds, and deployment.
- **Prometheus & Grafana**: Live dashboard tracking request latency and API throughput.

---

## Slide 10: Conclusion & Future Work
- **Conclusion**: We successfully bridged the gap between academic ML models and production-grade cloud deployments for industrial predictive maintenance.
- **Impact**: +16.8% Recall improvement over the baseline, validated autoscaling, and integrated LLM diagnostics.
- **Future Work**:
  - Implementation of LSTM/Transformers for continuous RUL regression.
  - Integration of custom Prometheus metric HPA triggers (e.g., scaling on latency instead of CPU).

---

## Slide 11: Q&A
- **Thank you for your attention.**
- Questions?
