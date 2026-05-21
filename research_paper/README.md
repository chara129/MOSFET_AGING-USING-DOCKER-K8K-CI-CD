# 📄 Research Paper — Auto-Scaling ML Deployment Platform

## Folder Contents

```
research_paper/
├── research_paper.md        ← Full IEEE-style research paper (all 6 sections)
├── presentation_slides.md   ← Slide deck outline for project presentation
├── abstract.txt             ← Plain text abstract for quick submission
├── README.md                ← This file
└── figures/
    ├── confusion_matrix.png      ← Figure 1: Confusion matrix (TP=908, TN=840)
    ├── roc_curve.png             ← Figure 2: ROC Curve (AUC = 0.9521)
    ├── feature_importance.png    ← Figure 3: Random Forest feature importances
    ├── autoscaling_simulation.png← Figure 4: Kubernetes HPA scaling response
    └── model_metrics.png         ← Figure 5: Model Performance Metrics
```

## Paper Structure

| Section | Content |
|:---|:---|
| **Abstract** | Dataset (10,000 samples), model (RF 150 trees), metrics summary, HPA validation |
| **1. Introduction** | MOSFET failure modes, PHM challenges, three research gaps addressed |
| **2. Literature Survey** | 14 references spanning 2024–2026 across ML, DevOps, and GenAI domains |
| **3. Methodology** | Dataset generation, ML pipeline, FastAPI, Docker, Kubernetes HPA, Gemini AI |
| **4. Figures** | 5 (Confusion Matrix, ROC Curve, Feature Importance, HPA Curve, Model Metrics) |
| **5. Conclusion** | Key contributions + 5 future work directions |
| **6. References** | 14 academic and technical references (IEEE, ACM, NASA) |

## Key Results at a Glance

| Metric | Value |
|:---:|:---:|
| Accuracy | **87.40%** |
| Precision | **85.26%** |
| Recall | **90.53%** |
| F1-Score | **87.81%** |
| ROC-AUC | **0.9521** |
| HPA Scale-out Time | **~15–20 seconds** |
| Max Replicas Under 85 RPS | **10 pods** |

## How to Regenerate Figures

If you retrain the model, regenerate the figures and re-copy them here:
```powershell
# From the project root: e:\CLOUDMLSCALLE\auto-scaling-ml-platform
python training/plot_generator.py
Copy-Item "training/plots/*.png" -Destination "research_paper/figures/"
```
