import os
import pickle
import google.generativeai as genai
from typing import Dict, Any

# Global variable to cache the trained pipeline model
_model_pipeline = None

def load_model():
    """
    Loads and caches the trained machine learning pipeline from disk.
    """
    global _model_pipeline
    if _model_pipeline is None:
        model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                "Please run training/train_model.py first to generate and save the model."
            )
        with open(model_path, 'rb') as f:
            _model_pipeline = pickle.load(f)
    return _model_pipeline

def generate_deterministic_report(data: Dict[str, Any]) -> str:
    """
    Generates a deterministic markdown diagnostic report based on preset engineering thresholds.
    Used as a fallback if the Gemini API Key is missing or the API call fails.
    """
    V_in = data.get("V_in", 24.0)
    I_load = data.get("I_load", 12.0)
    T_junction = data.get("T_junction", 75.0)
    V_ripple = data.get("V_ripple", 40.0)
    OperatingHours = data.get("OperatingHours", 2000.0)
    prob = data.get("probability", 0.0)
    status = data.get("status", "HEALTHY")
    
    report = f"""# MOSFET Condition Diagnostic Report (Deterministic Engine)

**Component Status:** {"🔴 CRITICAL RISK" if status == "CRITICAL" else "🟢 HEALTHY"}  
**Calculated Failure Probability:** {prob * 100:.1f}%  
**Total Operating History:** {OperatingHours:,.0f} hours

---

## 📊 Parameter Telemetry Analysis

- **Input Voltage ({V_in:.2f} V):** Nominal operating range is 12V - 48V. Input voltage levels are stable.
- **Load Current ({I_load:.2f} A):** Max safe operating current is rated at 30A. 
- **Junction Temperature ({T_junction:.1f}°C):** 
  {"⚠️ WARNING: Junction temperature is high! MOSFETs exhibit elevated R_ds(on) and thermal stress above 90°C." if T_junction > 90 else "✓ Device is operating within standard thermal boundaries (Limit < 150°C)."}
- **Output Voltage Ripple ({V_ripple:.1f} mV):** 
  {"⚠️ CRITICAL: Ripple is severely elevated. This indicates input/output filter capacitors have dried or ESR has spiked." if V_ripple > 100 else "✓ Output voltage ripple is low. Capacitive filters are operating effectively."}

---

## 🛠️ Actionable Maintenance Recommendations

"""
    if status == "CRITICAL":
        report += "The machine learning classifier has flagged this component at **CRITICAL RISK** of failure. Perform the following checks immediately:\n\n"
        if T_junction > 90:
            report += "- **Heatsink & Cooling Inspection:** Check the thermal interface material (TIM / thermal paste) between the MOSFET package and heatsink. Verify that airflow channels are unobstructed and any active fans are functional.\n"
        if V_ripple > 100:
            report += "- **Output Capacitor Swap:** High output ripple is the leading symptom of filter capacitor wear. Schedule immediate replacement of output capacitors C12/C15 near the MOSFET regulator stages.\n"
        if OperatingHours > 7000:
            report += f"- **Scheduled Component Replacement:** The component has clocked {OperatingHours:,.0f} operating hours, exceeding typical high-stress MTBF bounds. Replace the power MOSFET during the next scheduled system downtime.\n"
        if I_load > 20:
            report += f"- **Load Balancing Review:** Continuous draw of {I_load:.1f}A is taxing the silicon. Consider parallelizing MOSFET phases or upgrading to a device with a lower R_ds(on) profile.\n"
    else:
        report += "All monitored telemetric indicators are operating within standard parameters. No immediate field maintenance is required.\n\n"
        report += "### Recommended Preventive Measures:\n"
        report += "- Log current telemetry to historical database.\n"
        if OperatingHours > 5000:
            report += f"- **Capacitor Lifecycle Notice:** MOSFET has logged {OperatingHours:,.0f} hours. Monitor the voltage ripple closely for signs of capacitor degradation over the next 1,000 hours.\n"
        else:
            report += "- Continue normal operations. Next inspection scheduled at standard maintenance interval.\n"
            
    return report

def generate_genai_report(data: Dict[str, Any]) -> str:
    """
    Calls the Gemini API to generate a customized engineering diagnostic report
    interpreting the MOSFET sensor readings and risk level.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    
    # Configure Google Generative AI
    genai.configure(api_key=api_key)
    
    # Initialize the generative model
    # Using gemini-1.5-flash as the fast, standard model
    model = genai.GenerativeModel("gemini-1.5-flash")
    
    prompt = f"""
You are a senior power electronics reliability engineer analyzing real-time telemetry from an active Power MOSFET.
Analyze these sensor measurements and compose a professional, highly specific diagnostic report.

Telemetry Data:
- Input Voltage (V_in): {data['V_in']:.2f} V
- Load Current (I_load): {data['I_load']:.2f} A
- Junction Temperature (T_junction): {data['T_junction']:.1f} °C
- Output Voltage Ripple (V_ripple): {data['V_ripple']:.1f} mV
- Operating Hours: {data['OperatingHours']:.0f} hours
- ML Classifier Prediction: {data['status']} (Calculated Failure Probability: {data['probability'] * 100:.1f}%)

Your report must be written in professional Markdown and include:
1. # MOSFET Condition Diagnostic Report (Generative AI Engine)
2. **Executive Summary**: A concise assessment of the component's current health status and criticality.
3. **Parameter Analysis**: Analysis of how voltage, current, junction temperature, and ripple interact. Connect these telemetry readings to physics of failure (e.g. thermal runaway, capacitor dry-out, thermal fatigue).
4. **Maintenance Action Plan**: Bullet points with clear, actionable steps for field technicians.

Keep the tone expert, clean, and highly technical. Avoid generic recommendations.
"""
    response = model.generate_content(prompt)
    return response.text
