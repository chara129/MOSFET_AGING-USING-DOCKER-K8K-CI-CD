import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
import joblib

# ── Shared colour palette (dark-slate theme) ────────────────────────────────
PALETTE = {
    'bg':        '#0f172a',   # dark navy background
    'panel':     '#1e293b',   # card/panel background
    'grid':      '#334155',   # gridlines
    'text':      '#f1f5f9',   # primary text
    'subtext':   '#94a3b8',   # secondary / tick text
    'teal':      '#2dd4bf',   # healthy / positive accent
    'blue':      '#60a5fa',   # ROC / neutral
    'orange':    '#fb923c',   # replica count
    'green':     '#4ade80',   # CPU load
    'red':       '#f87171',   # failure / critical
    'purple':    '#a78bfa',   # secondary metric bar
    'yellow':    '#fbbf24',   # highlight
}

def _apply_dark_theme(ax, fig):
    """Apply consistent dark-slate styling to a matplotlib figure/axes."""
    fig.patch.set_facecolor(PALETTE['bg'])
    ax.set_facecolor(PALETTE['panel'])
    ax.tick_params(colors=PALETTE['subtext'], which='both')
    ax.xaxis.label.set_color(PALETTE['text'])
    ax.yaxis.label.set_color(PALETTE['text'])
    ax.title.set_color(PALETTE['text'])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE['grid'])
    ax.grid(color=PALETTE['grid'], linestyle='--', linewidth=0.6, alpha=0.7)

def generate_plots():
    print("=" * 60)
    print(" ML Platform - Plot Generator (10,000-Sample Dataset)")
    print("=" * 60)

    # ── Paths ────────────────────────────────────────────────────────────────
    csv_path   = 'training/dataset.csv'
    model_path = 'app/model.pkl'
    plots_dir  = 'training/plots'

    if not os.path.exists(csv_path):
        print(f"ERROR: Dataset not found at '{csv_path}'. Run train_model.py first.")
        return
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at '{model_path}'. Run train_model.py first.")
        return

    os.makedirs(plots_dir, exist_ok=True)

    # ── Load data & model ────────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    X  = df.drop(columns=['Failure'])
    y  = df['Failure']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = joblib.load(model_path)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print(f"\nDataset loaded  : {len(df):,} samples  |  "
          f"Test split: {len(X_test):,} samples")
    print(f"Failures in test: {y_test.sum()} / {len(y_test)}\n")

    # ════════════════════════════════════════════════════════════════════════
    # CHART 1 ─ CONFUSION MATRIX HEATMAP
    # ════════════════════════════════════════════════════════════════════════
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _apply_dark_theme(ax, fig)

    # Custom colourmap anchored to dark palette
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        cm, annot=False, fmt='d', cmap='Blues',
        xticklabels=['Healthy', 'Critical'],
        yticklabels=['Healthy', 'Critical'],
        linewidths=2, linecolor=PALETTE['bg'],
        ax=ax, cbar=False
    )

    # Custom cell annotations with percentage overlay
    total = cm.sum()
    labels_cm = [
        [f"TN\n{tn}\n({tn/total*100:.1f}%)",  f"FP\n{fp}\n({fp/total*100:.1f}%)"],
        [f"FN\n{fn}\n({fn/total*100:.1f}%)",  f"TP\n{tp}\n({tp/total*100:.1f}%)"],
    ]
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.5, labels_cm[i][j],
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color=PALETTE['text'])

    ax.set_title('Confusion Matrix — MOSFET Health Classifier\n(10,000-Sample Dataset  |  2,000-Sample Validation)',
                 pad=14, fontsize=12, color=PALETTE['text'])
    ax.set_ylabel('Actual State (Ground Truth)', fontsize=11)
    ax.set_xlabel('Predicted State (Model Output)', fontsize=11)
    ax.tick_params(colors=PALETTE['subtext'])

    # Accuracy banner
    acc = (tp + tn) / total
    fig.text(0.5, 0.01, f'Overall Accuracy: {acc*100:.2f}%   |   Recall: {tp/(tp+fn)*100:.2f}%',
             ha='center', color=PALETTE['teal'], fontsize=10)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = os.path.join(plots_dir, 'confusion_matrix.png')
    plt.savefig(out, dpi=300, facecolor=PALETTE['bg'])
    plt.close()
    print(f"[1/5] Created: confusion_matrix.png")

    # ════════════════════════════════════════════════════════════════════════
    # CHART 2 ─ FEATURE IMPORTANCE (horizontal bar)
    # ════════════════════════════════════════════════════════════════════════
    features    = X.columns.tolist()
    importances = pipeline.named_steps['classifier'].feature_importances_
    indices     = np.argsort(importances)

    # Colour bars by importance rank
    bar_colours = [PALETTE['teal'] if importances[i] >= np.percentile(importances, 60)
                   else PALETTE['blue'] for i in indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    _apply_dark_theme(ax, fig)

    bars = ax.barh(range(len(indices)), importances[indices],
                   color=bar_colours, edgecolor='none', height=0.55)

    # Value labels on bars
    for bar, idx in zip(bars, indices):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f'{importances[idx]:.3f}', va='center', fontsize=10,
                color=PALETTE['text'])

    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([features[i] for i in indices], color=PALETTE['text'], fontsize=11)
    ax.set_xlabel('Relative Feature Importance (Mean Decrease in Impurity)', fontsize=11)
    ax.set_title('Random Forest — Feature Importances\n(150 Trees × Depth 10  |  10,000-Sample Training Set)',
                 pad=14, fontsize=12, color=PALETTE['text'])
    ax.set_xlim([0, max(importances) * 1.18])

    # Legend patches
    high_patch = mpatches.Patch(color=PALETTE['teal'], label='High-impact feature')
    low_patch  = mpatches.Patch(color=PALETTE['blue'],  label='Supporting feature')
    ax.legend(handles=[high_patch, low_patch], loc='lower right',
              facecolor=PALETTE['panel'], labelcolor=PALETTE['text'], fontsize=9)

    plt.tight_layout()
    out = os.path.join(plots_dir, 'feature_importance.png')
    plt.savefig(out, dpi=300, facecolor=PALETTE['bg'])
    plt.close()
    print(f"[2/5] Created: feature_importance.png")

    # ════════════════════════════════════════════════════════════════════════
    # CHART 3 ─ ROC CURVE
    # ════════════════════════════════════════════════════════════════════════
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _apply_dark_theme(ax, fig)

    # ROC curve with gradient fill
    ax.fill_between(fpr, tpr, alpha=0.15, color=PALETTE['blue'])
    ax.plot(fpr, tpr, color=PALETTE['blue'], lw=2.5,
            label=f'Random Forest  (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color=PALETTE['grid'], lw=1.5, linestyle='--',
            label='Random Classifier (AUC = 0.500)')

    # Highlight the optimal operating point (closest to top-left)
    optimal_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx], s=90,
               color=PALETTE['yellow'], zorder=5,
               label=f'Optimal threshold  (FPR={fpr[optimal_idx]:.3f}, TPR={tpr[optimal_idx]:.3f})')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=11)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=11)
    ax.set_title('ROC Curve — Power MOSFET Failure Classifier\n(10,000-Sample Dataset  |  2,000-Sample Validation)',
                 pad=14, fontsize=12, color=PALETTE['text'])
    ax.legend(loc='lower right', facecolor=PALETTE['panel'],
              labelcolor=PALETTE['text'], fontsize=9)

    plt.tight_layout()
    out = os.path.join(plots_dir, 'roc_curve.png')
    plt.savefig(out, dpi=300, facecolor=PALETTE['bg'])
    plt.close()
    print(f"[3/5] Created: roc_curve.png")

    # ════════════════════════════════════════════════════════════════════════
    # CHART 4 ─ KUBERNETES HPA AUTO-SCALING SIMULATION
    # ════════════════════════════════════════════════════════════════════════
    time_steps = np.arange(0, 90, 5)
    # Updated simulation reflecting a more realistic ramp with 10,000-sample model
    cpu_usage = [10, 13, 15, 76, 88, 82, 52, 44, 36, 29, 27, 27, 10,  8,  8,  9,  9,  9]
    replicas  = [ 2,  2,  2,  2,  5,  8, 10, 10, 10, 10, 10, 10, 10,  6,  4,  2,  2,  2]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PALETTE['bg'])
    ax1.set_facecolor(PALETTE['panel'])
    for spine in ax1.spines.values():
        spine.set_edgecolor(PALETTE['grid'])

    # CPU load (primary axis)
    ax1.fill_between(time_steps, cpu_usage, alpha=0.18, color=PALETTE['green'])
    line1 = ax1.plot(time_steps, cpu_usage, color=PALETTE['green'], marker='o',
                     markersize=5, lw=2.2, label='Avg Pod CPU Load (%)')
    ax1.axhline(50, color=PALETTE['yellow'], lw=1.5, linestyle=':', alpha=0.9)
    ax1.text(1, 52, 'HPA threshold (50%)', color=PALETTE['yellow'], fontsize=9)
    ax1.set_xlabel('Time (seconds)', color=PALETTE['text'], fontsize=11)
    ax1.set_ylabel('Average Pod CPU Load (%)', color=PALETTE['green'], fontsize=11)
    ax1.tick_params(axis='y', labelcolor=PALETTE['green'])
    ax1.tick_params(axis='x', colors=PALETTE['subtext'])
    ax1.set_ylim([0, 115])
    ax1.grid(color=PALETTE['grid'], linestyle='--', linewidth=0.6, alpha=0.7)

    # Replica count (secondary axis)
    ax2 = ax1.twinx()
    ax2.set_facecolor('none')
    line2 = ax2.step(time_steps, replicas, color=PALETTE['orange'], where='post',
                     lw=2.5, marker='s', markersize=5, label='Active Pod Replicas')
    ax2.set_ylabel('Active Pod Replicas', color=PALETTE['orange'], fontsize=11)
    ax2.tick_params(axis='y', labelcolor=PALETTE['orange'])
    ax2.set_ylim([0, 13])
    ax2.set_yticks(range(0, 12, 1))

    # Annotate scaling phases
    for x, label, col in [(20, 'Load spike', PALETTE['red']),
                           (40, 'Scale-out', PALETTE['orange']),
                           (60, 'Cooldown', PALETTE['teal'])]:
        ax1.axvline(x, color=col, lw=1.2, linestyle='--', alpha=0.6)
        ax1.text(x + 0.5, 105, label, color=col, fontsize=8.5, va='top')

    # Combined legend
    lines  = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right',
               facecolor=PALETTE['panel'], labelcolor=PALETTE['text'], fontsize=9)

    ax1.set_title('Kubernetes HPA Auto-Scaling Response Curve\n'
                  '(85 RPS Load Surge  |  min=2, max=10 replicas  |  50% CPU target)',
                  pad=14, fontsize=12, color=PALETTE['text'])

    plt.tight_layout()
    out = os.path.join(plots_dir, 'autoscaling_simulation.png')
    plt.savefig(out, dpi=300, facecolor=PALETTE['bg'])
    plt.close()
    print(f"[4/5] Created: autoscaling_simulation.png")

    # ════════════════════════════════════════════════════════════════════════
    # CHART 5 ─ MODEL PERFORMANCE METRICS BAR CHART
    # ════════════════════════════════════════════════════════════════════════
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    new_values   = [
        accuracy_score(y_test, y_pred)  * 100,
        precision_score(y_test, y_pred) * 100,
        recall_score(y_test, y_pred)    * 100,
        f1_score(y_test, y_pred)        * 100,
    ]

    x      = np.arange(len(metric_names))
    width  = 0.5
    fig, ax = plt.subplots(figsize=(9, 5.5))
    _apply_dark_theme(ax, fig)

    bars_new = ax.bar(x, new_values, width, color=PALETTE['teal'],
                      alpha=0.9, zorder=3)

    # Value labels on each bar
    for bar, nv in zip(bars_new, new_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                f'{nv:.1f}%', ha='center', va='bottom',
                fontsize=11, color=PALETTE['teal'], fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, color=PALETTE['text'], fontsize=11)
    ax.set_ylabel('Performance (%)', fontsize=11)
    ax.set_ylim([60, 100])
    ax.set_title('Model Performance Metrics (10,000-Sample Dataset)\n'
                 'Random Forest Classifier — Power MOSFET Health Prediction',
                 pad=14, fontsize=12, color=PALETTE['text'])
    ax.grid(axis='y', color=PALETTE['grid'], linestyle='--', linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = os.path.join(plots_dir, 'model_metrics.png')
    plt.savefig(out, dpi=300, facecolor=PALETTE['bg'])
    plt.close()
    print(f"[5/5] Created: model_metrics.png")

    print(f"\n{'='*60}")
    print(f" All 5 plots saved to: {os.path.abspath(plots_dir)}/")
    print(f"{'='*60}")
    print(f"\n Actual model metrics on {len(X_test):,}-sample test set:")
    print(f"   Accuracy  : {new_values[0]:.2f}%")
    print(f"   Precision : {new_values[1]:.2f}%")
    print(f"   Recall    : {new_values[2]:.2f}%")
    print(f"   F1-Score  : {new_values[3]:.2f}%")
    print(f"   ROC AUC   : {roc_auc:.4f}")


if __name__ == "__main__":
    generate_plots()
