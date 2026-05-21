# Auto-Scaling Machine Learning Platform with GenAI Diagnostics

A production-style, containerized Machine Learning platform designed to predict electronic component reliability and automatically scale deployment replicas under load. Trained on a **10,000-sample** synthetic dataset spanning three real-world operating regimes (standard duty, high-stress transients, and burn-in/late-life), the Random Forest classifier achieves **87.4% accuracy** and **90.5% recall** — catching over 9 in 10 real failure events.

---

## 📌 Project Overview
This project builds an end-to-end system where a predictive Machine Learning model is deployed as a REST API using **FastAPI**, containerized using **Docker**, orchestrated on **Kubernetes**, and automatically autoscaled (from 2 to 10 replicas) using the **Horizontal Pod Autoscaler (HPA)** based on live CPU loading.

Additionally, the application integrates a **Generative AI Diagnostics Engine** using Google Gemini. When the ML model predicts a critical warning state for a Power MOSFET, the Generative API analyzes the telemetry values and drafts a targeted diagnostic report and maintenance guide for repair technicians.

For cloud production environments, this platform includes:
* **Infrastructure as Code (IaC)** using **Terraform** to provision Kubernetes clusters.
* **Helm Charts** to package, version, and manage Kubernetes manifests.
* **CI/CD Pipelines** via **GitHub Actions** for automated builds and cloud deployments.
* **Grafana Dashboards** mapped to custom Prometheus telemetry counters.

---

## ⚙️ Architecture Diagram

```text
                                  +------------------------------------+
                                  |     Technician / Load Generator    |
                                  +-----------------+------------------+
                                                    |
                                                    | HTTP Requests
                                                    v
                                  +-----------------+------------------+
                                  |     Kubernetes Service / NodePort  |
                                  +-----------------+------------------+
                                                    |
                                                    | Load Balanced
                                                    v
                                  +-----------------+------------------+
                                  |     FastAPI Pod Replicas (2 - 10)  |
                                  |                                    |
   +-----------------------+      |  +------------------------------+  |      +------------------------+
   |   Google Gemini API   |<--------+--+  GenAI Diagnostics Engine  |  |      |   Trained ML Pipeline  |
   |                       |      |  +------------------------------+  |      |   (StandardScaler +    |
   | (Generative Insights) |      |  +------------------------------+  |      |   Random Forest Model) |
   +-----------------------+      |  |     Health/Predict Endpoints |<--------+                        |
                                  |  +------------------------------+  |      +------------------------+
                                  +-----------------+------------------+
                                                    ^
                                                    | Scrapes CPU Load
                                  +-----------------+------------------+
                                  |  Kubernetes HPA (Autoscaling)      |
                                  +--------------------+---------------+
                                                       | Exposes Metrics
                                                       v
                                  +--------------------+---------------+
                                  |   Prometheus & Grafana Dashboard   |
                                  +------------------------------------+
```

---

## 🔋 Electronics ML Model & Dataset

### Dataset Citation
The model is trained on a **synthetic Power MOSFET Telemetry Dataset**, inspired by semiconductor aging studies published by the **NASA Ames Prognostics Center of Excellence (CoE)** (e.g., *Semiconductor Device Degradation Dataset*) and the **IEEE Prognostics and Health Management (PHM)** benchmark datasets.

### Telemetry Features
The classifier receives 5 sensor readings to determine the risk of component warning/failure:
1. **`V_in` (Input Voltage, V)**: Range `10.0V - 50.0V`. Represents voltage regulation lines.
2. **`I_load` (Load Current, A)**: Range `0.5A - 30.0A`. Represents active current load.
3. **`T_junction` (Junction Temperature, °C)**: Range `30.0°C - 150.0°C`. High current and aging spike temperature.
4. **`V_ripple` (Output Voltage Ripple, mV)**: Range `5.0mV - 500.0mV`. Elevated ripples indicate capacitive filter drying/degradation.
5. **`OperatingHours`**: Range `0h - 10,000h`. Cumulative operational service time.

### Model Training Pipeline
The training script packages feature normalization (`StandardScaler`) and a classification model (`RandomForestClassifier` — **150 trees, max depth 10**) into a cohesive scikit-learn `Pipeline` exported as `model.pkl`. The dataset of **10,000 samples** spans three operating regimes:
* **Regime A (60%)** — Standard continuous industrial duty (~24V supply, ~10A load, uniform age)
* **Regime B (25%)** — High-stress transient spikes (~22A load, extra 8–22°C self-heating, mid-life)
* **Regime C (15%)** — Burn-in (<1,500h) or end-of-life (>8,500h) bimodal distribution

This multi-regime structure produces a **50.2% / 49.8%** failure/healthy class balance, and the enlarged dataset drives significant metric improvements over the previous 3,000-sample baseline.

---

## 🛠️ Tech Stack
- **Python 3.10**: Primary language.
- **FastAPI**: Lightweight, asynchronous web framework.
- **Scikit-learn**: Machine Learning training and pipeline export.
- **Pandas & NumPy**: Telemetry dataset generation and data manipulation.
- **Pydantic**: JSON input/output schemas validation.
- **Prometheus Client**: Raw exporter for scraping request counts and endpoint latencies.
- **Google Generative AI**: Gemini 1.5 Flash API for diagnostics.
- **Docker**: For API microservice containerization.
- **Kubernetes (Minikube / GKE)**: Cluster orchestration.
- **Kubernetes HPA**: Scale replicas based on CPU metrics.
- **Terraform**: Infrastructure as Code (IaC) for cloud deployments.
- **Helm v3**: Package manager for Kubernetes charts.
- **GitHub Actions**: Automated CI/CD pipeline script.
- **Grafana**: Observability monitoring visualization dashboard.
- **HTML5 / CSS3 / Chart.js / Marked.js**: Interactive Dark-Mode Glassmorphism Dashboard.

---

## 📂 Project Directory Structure
```text
auto-scaling-ml-platform/
│
├── app/
│   ├── index.html       # Single-Page Glassmorphism Dashboard
│   ├── main.py          # FastAPI application server & routes
│   ├── model.pkl        # Trained scikit-learn Pipeline (Generated)
│   ├── schema.py        # Pydantic schema validation models
│   └── utils.py         # Utility model loader and Gemini/Fallback engines
│
├── training/
│   ├── train_model.py   # Dataset generator and pipeline training script
│   └── dataset.csv      # Generated MOSFET reliability dataset (Generated)
│
├── kubernetes/
│   ├── deployment.yaml  # Pod specifications, resources constraints (Local)
│   ├── service.yaml     # NodePort service configuration (Local)
│   └── hpa.yaml         # Horizontal Pod Autoscaler scaling rules (Local)
│
├── terraform/           # Infrastructure as Code (Cloud GKE Cluster)
│   ├── main.tf          # Provisions VPC, Subnet, and GKE cluster
│   ├── variables.tf     # Configurable variables
│   └── outputs.tf       # Config outputs & auth commands
│
├── helm/                # Helm Package Manager
│   └── ml-api-platform/ # Parameterized Chart templates
│       ├── Chart.yaml   # Chart version config
│       ├── values.yaml  # Customizable parameters overrides
│       └── templates/   # Template definitions (Deployment, Service, HPA)
│
├── .github/             # Automated pipelines
│   └── workflows/
│       └── ci-cd.yml    # GitHub Actions CI/CD script
│
├── monitoring/          # Grafana & Prometheus templates
│   ├── prometheus-scrape.yaml
│   └── grafana-dashboard.json
│
├── load_test/           # Load tester
│   └── load_test.py     # Concurrent Python request load blaster
│
├── Dockerfile           # Minimal Python container definition
├── requirements.txt     # Python Dependencies
└── .dockerignore        # Docker Ignore list
```

---

## 🚀 Step-by-Step Execution Guide

### 1. Local Environment Setup & Training
First, set up a virtual environment and train the machine learning pipeline.

```bash
# Clone or locate the workspace directory
cd auto-scaling-ml-platform

# Create and activate virtual environment
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the training script to generate dataset.csv and model.pkl
python training/train_model.py
```

*Expected Training Output:*
- Creates `training/dataset.csv` with **10,000 rows** across 3 operating regimes
- Prints dataset class balance (~50.2% failures out of 10,000 samples)
- Evaluates the model on a 2,000-sample test split, printing improved metrics:
  - Accuracy: **~87.4%** | Precision: **~85.3%** | Recall: **~90.5%** | F1: **~87.8%**
- Prints the confusion matrix (TP: 908, TN: 840, FP: 157, FN: 95)
- Exports the 150-tree RandomForest pipeline to `app/model.pkl`

---

### 2. Running FastAPI Locally
Once trained, start the local FastAPI web server.

```bash
# Set Gemini API Key (Optional)
# On Windows (PowerShell):
$env:GEMINI_API_KEY="your-api-key"
# On Linux / macOS:
export GEMINI_API_KEY="your-api-key"

# Run Uvicorn local development server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Open `http://localhost:8000/` in your browser to verify the health check.
- Open `http://localhost:8000/dashboard` to view the graphical interface! Here you can:
  - Select scenario presets ("Healthy", "Overheat", "Capacitor Degraded").
  - Drag sliders and predict the MOSFET health state in real time.
  - Generate an AI maintenance diagnostic report.
  - Trigger a simulated traffic surge in the local Chart.js panel to see how HPAs scale.
- Open `http://localhost:8000/metrics` to view Prometheus counters.

---

### 3. Containerizing the API with Docker

Ensure Docker is running locally, then build and run the container:

```bash
# Build the Docker image
docker build -t ml-api:latest .

# Run the Docker container
# Pass the GEMINI_API_KEY as an optional environment variable
docker run -d -p 8000:8000 --name ml-api-container -e GEMINI_API_KEY="your-api-key" ml-api:latest
```

Verify you can hit the containerized API dashboard at `http://localhost:8000/dashboard`.
Stop the container after verifying:
```bash
docker stop ml-api-container
docker rm ml-api-container
```

---

### 4. Deploying to Local Kubernetes (Minikube)

We will use Minikube to verify actual HPA scaling.

#### A. Start Minikube & Enable Metrics Server
Autoscaling relies on CPU metrics. Ensure the metrics server is enabled in Minikube.

```bash
minikube start

# Enable metrics-server
minikube addons enable metrics-server

# Verify the metrics server is running (takes about 60 seconds to boot)
kubectl get pods -n kube-system | grep metrics-server
```

#### B. Build the Docker Image inside Minikube's Daemon
So Minikube does not look for the image in DockerHub, load it directly into the cluster:

```bash
# For Windows (PowerShell):
minikube image load ml-api:latest
```

#### C. Deploy to Cluster
Apply the manifests:

```bash
# Optional: Setup Gemini Secret in K8s (if using LLM)
kubectl create secret generic gemini-secret --from-literal=api-key="your-api-key"

# Apply all manifests
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
kubectl apply -f kubernetes/hpa.yaml
```

#### D. Verify Deployment
```bash
# Check if pods are running (should see 2 replicas)
kubectl get pods -l app=ml-api

# Check if HPA is bound (Target CPU should transition from <unknown>/50% to 0%/50% in 1-2 mins)
kubectl get hpa ml-api-hpa

# Find the Minikube URL to access the dashboard
minikube service ml-api-service --url
```
Copy the NodePort URL (e.g., `http://192.168.49.2:30080`) and open it in your browser.

---

### 5. Running the HPA Auto-Scaling Test

Now we will run our load generator to push CPU usage over 50% and force Kubernetes to scale up replicas.

#### A. Set up HPA Watcher
In a separate terminal window, set up a watch on the Horizontal Pod Autoscaler:
```bash
kubectl get hpa ml-api-hpa -w
```

#### B. Launch Load Blaster
Run the load testing script targeting the cluster's URL:

```bash
# Target the NodePort address exposed by Minikube
python load_test/load_test.py --url http://192.168.49.2:30080/predict --concurrency 24 --duration 90
```

#### C. Witness Scaling Behavior
1. As the threads push requests, CPU load on the 2 pods will start rising.
2. Once the average CPU usage exceeds `50%` (visible in the HPA watcher output), the HPA controller calculates the target replica count.
3. You will see the replica count scale from `2` to `4`, then `7`, and up to the limit if load persists.
4. Check running pods: `kubectl get pods -l app=ml-api` to see the new replicas starting up.
5. After the load test ends, the CPU usage drops to `0%`. After a cooling period (typically 5 minutes), the HPA will scale the replicas back down to `2`.

---

## ☁️ Advanced Cloud Deployments (Extensions)

### 6. Cloud Infrastructure Provisioning (Terraform IaC)
To deploy the infrastructure in Google Cloud Platform (GCP) instead of Minikube:

```bash
cd terraform

# 1. Initialize Terraform Providers
terraform init

# 2. Check Plan details (Update variables.tf with your real GCP Project ID)
terraform plan -var="project_id=YOUR_GCP_PROJECT_ID"

# 3. Provision Subnets and GKE Cluster in GCP
terraform apply -var="project_id=YOUR_GCP_PROJECT_ID" -auto-approve
```

After provisioning completes, copy the command returned in the Outputs to authenticate your local shell:
```bash
# Example Output authentication command
gcloud container clusters get-credentials ml-platform-cluster --region us-central1 --project YOUR_PROJECT_ID
```

---

### 7. Helm Package Management Deployment
Instead of manual static YAML deployment, package and release the application dynamically using Helm.

```bash
# Navigate to the chart root
cd helm/

# 1. Verify Chart configuration syntax
helm lint ml-api-platform/

# 2. Perform a dry-run to inspect generated YAML
helm template my-release ml-api-platform/

# 3. Deploy the application to your authenticated Kubernetes cluster
# Change parameters using overrides on values.yaml or --set flags
helm upgrade --install ml-platform ./ml-api-platform \
  --set replicaCount=3 \
  --set image.repository="gcr.io/your-project/ml-api" \
  --set image.tag="v1.0.0"
```

---

### 8. Automated DevOps CI/CD (GitHub Actions)
The workflow script [.github/workflows/ci-cd.yml](file:///e:/CLOUDMLSCALLE/auto-scaling-ml-platform/.github/workflows/ci-cd.yml) executes a full cloud-native CD pipeline:

1. On push to `main`, it runs `flake8` to perform code syntax check.
2. Authenticates to Google Cloud using a Service Account Key stored in GitHub Secrets as `GCP_SA_KEY`.
3. Builds the Docker container, tagging it with the Git commit hash and `latest`.
4. Pushes the container image to Google Artifact Registry.
5. Updates the GKE cluster by running `helm upgrade --install` with the fresh image tag.

---

### 9. Production Monitoring Stack (Prometheus & Grafana)
We expose Prometheus metric tags for request tracking at `/metrics`.

#### A. Configure Scraper
Deploy the config map [prometheus-scrape.yaml](file:///e:/CLOUDMLSCALLE/auto-scaling-ml-platform/monitoring/prometheus-scrape.yaml) in your cluster's monitoring namespace:
```bash
kubectl apply -f monitoring/prometheus-scrape.yaml
```

#### B. Visualize in Grafana
1. Open your Grafana console.
2. Go to **Dashboards** -> **Import**.
3. Copy-paste the raw JSON text from [grafana-dashboard.json](file:///e:/CLOUDMLSCALLE/auto-scaling-ml-platform/monitoring/grafana-dashboard.json) or upload the file.
4. Link it to your Prometheus datasource.
5. You will see a live dashboard tracking:
   - Request Volume (RPS)
   - Average request latencies (ms)
   - MOSFET prediction alerts breakdown (Healthy vs. Critical)
   - Dynamic scaling replica count (HPA Pod Count)
