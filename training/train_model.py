import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def generate_synthetic_data(num_samples=10000, random_seed=42):
    """
    Generates a synthetic dataset for Power MOSFET degradation and failure prediction.
    Inspired by real semiconductor aging benchmarks (e.g., NASA Prognostics CoE).
    
    With 10,000 samples, we model three distinct operating regimes to increase
    statistical diversity across the feature space:
      - Regime A (~60%): Standard continuous duty operation
      - Regime B (~25%): High-stress / transient load spikes
      - Regime C (~15%): Early-life burn-in or low-load standby
    """
    np.random.seed(random_seed)

    # --- Regime masks ---
    regime = np.random.choice(['A', 'B', 'C'], size=num_samples, p=[0.60, 0.25, 0.15])
    mask_A = regime == 'A'
    mask_B = regime == 'B'
    mask_C = regime == 'C'

    # ------------------------------------------------------------------
    # 1. Input Voltage (V_in) [Volts]  Range: 10 – 50 V
    #    Regime A: Normal industrial supply  ~24 V
    #    Regime B: Sag/surge transients      wider spread
    #    Regime C: Low-power standby rail    ~12 V
    # ------------------------------------------------------------------
    v_in = np.empty(num_samples)
    v_in[mask_A] = np.random.normal(loc=24.0, scale=3.5,  size=mask_A.sum())
    v_in[mask_B] = np.random.normal(loc=28.0, scale=7.0,  size=mask_B.sum())  # higher-voltage / noisier
    v_in[mask_C] = np.random.normal(loc=12.0, scale=2.0,  size=mask_C.sum())
    v_in = np.clip(v_in, 10.0, 50.0)

    # ------------------------------------------------------------------
    # 2. Load Current (I_load) [Amperes]  Range: 0.5 – 30 A
    #    Regime A: Moderate continuous load  ~10 A
    #    Regime B: Heavy transient spikes    ~22 A
    #    Regime C: Near-idle standby         ~2 A
    # ------------------------------------------------------------------
    i_load = np.empty(num_samples)
    i_load[mask_A] = np.random.normal(loc=10.0, scale=4.5,  size=mask_A.sum())
    i_load[mask_B] = np.random.normal(loc=22.0, scale=4.0,  size=mask_B.sum())
    i_load[mask_C] = np.random.normal(loc= 2.5, scale=1.5,  size=mask_C.sum())
    i_load = np.clip(i_load, 0.5, 30.0)

    # ------------------------------------------------------------------
    # 3. Operating Hours  Range: 0 – 10 000 h
    #    Regime A: Full service life – uniform
    #    Regime B: Mid-life devices most prone to stress failures
    #    Regime C: Burn-in period (< 1 500 h) or decommission (> 8 500 h)
    # ------------------------------------------------------------------
    operating_hours = np.empty(num_samples)
    operating_hours[mask_A] = np.random.uniform(0,     10000, size=mask_A.sum())
    operating_hours[mask_B] = np.random.normal(loc=5500, scale=1800, size=mask_B.sum())
    # Regime C bimodal: early burn-in OR late life
    n_C = mask_C.sum()
    burn_in   = np.random.uniform(0,    1500, size=n_C // 2)
    late_life = np.random.uniform(8500, 10000, size=n_C - n_C // 2)
    operating_hours[mask_C] = np.concatenate([burn_in, late_life])
    operating_hours = np.clip(operating_hours, 0, 10000)

    # ------------------------------------------------------------------
    # 4. Junction Temperature (T_junction) [°C]  Range: 30 – 150 °C
    #    Physics: Tj ≈ base + α·I_load + β·hours + noise
    #    Regime B adds extra self-heating from high transient currents.
    # ------------------------------------------------------------------
    temp_base    = 35.0
    temp_heating = 2.5 * i_load
    temp_aging   = 0.002 * operating_hours
    temp_noise   = np.random.normal(loc=0, scale=7.0, size=num_samples)
    # Extra heating for high-stress regime
    extra_heat              = np.zeros(num_samples)
    extra_heat[mask_B]      = np.random.uniform(8.0, 22.0, size=mask_B.sum())
    t_junction = temp_base + temp_heating + temp_aging + temp_noise + extra_heat
    t_junction = np.clip(t_junction, 30.0, 150.0)

    # ------------------------------------------------------------------
    # 5. Output Voltage Ripple (V_ripple) [mV]  Range: 5 – 500 mV
    #    Capacitors dry out over time → ripple rises with age.
    #    High current also stresses the filter.
    # ------------------------------------------------------------------
    ripple_base  = 12.0
    ripple_aging = 0.028 * operating_hours
    ripple_load  = 0.9  * i_load           # current stress contribution
    ripple_noise = np.random.normal(loc=0, scale=14.0, size=num_samples)
    # Extra ripple in high-stress regime (degraded capacitors)
    extra_ripple            = np.zeros(num_samples)
    extra_ripple[mask_B]    = np.random.uniform(20.0, 80.0, size=mask_B.sum())
    v_ripple = ripple_base + ripple_aging + ripple_load + ripple_noise + extra_ripple
    v_ripple = np.clip(v_ripple, 5.0, 500.0)

    # ------------------------------------------------------------------
    # 6. Failure label (0 = Healthy, 1 = Critical)
    #    Logistic risk model combining all five degradation contributors.
    # ------------------------------------------------------------------
    risk = (
        -4.0
        + 0.068 * (t_junction    - 75.0)
        + 0.019 * (v_ripple      - 80.0)
        + 0.00032 * operating_hours
        + 0.11  * (i_load        - 12.0)
        - 0.015 * (v_in          - 24.0)   # slight protective effect of correct voltage
    )

    # Sigmoid → probability → stochastic label
    prob    = 1 / (1 + np.exp(-risk))
    failure = (np.random.rand(num_samples) < prob).astype(int)

    # ------------------------------------------------------------------
    # Compile DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame({
        'V_in':           v_in,
        'I_load':         i_load,
        'T_junction':     t_junction,
        'V_ripple':       v_ripple,
        'OperatingHours': operating_hours,
        'Failure':        failure
    })

    df = df.round({
        'V_in':           2,
        'I_load':         2,
        'T_junction':     1,
        'V_ripple':       1,
        'OperatingHours': 0
    })

    return df

def train_and_evaluate():
    print("Generating synthetic electronics reliability dataset (10,000 samples)...")
    df = generate_synthetic_data(num_samples=10000, random_seed=42)
    
    # Ensure directory structure exists
    os.makedirs('training', exist_ok=True)
    os.makedirs('app', exist_ok=True)
    
    # Save the dataset
    df.to_csv('training/dataset.csv', index=False)
    print("Dataset saved to training/dataset.csv")
    
    # Count balance
    failures = df['Failure'].sum()
    total = len(df)
    print(f"Dataset stats: {failures} failures out of {total} total samples ({failures/total*100:.1f}%)")
    
    # Separate features and target
    X = df.drop(columns=['Failure'])
    y = df['Failure']
    
    # Split dataset into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Construct Scikit-Learn Pipeline:
    # 1. StandardScaler to normalize features
    # 2. RandomForestClassifier for binary prediction
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        # Increase n_estimators to 150 to better leverage the larger dataset
        ('classifier', RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42))
    ])
    
    print("\nTraining the Random Forest model pipeline...")
    pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n--- MODEL PERFORMANCE EVALUATION ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("-------------------------------------")
    
    # Save the full model pipeline (includes scaler + RF model)
    model_path = 'app/model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"\nTrained model pipeline saved successfully to {model_path}!")

if __name__ == "__main__":
    train_and_evaluate()
