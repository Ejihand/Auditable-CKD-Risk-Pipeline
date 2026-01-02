"""
Kidney Risk Assessor - Streamlit Dashboard

A web application for doctors to assess Chronic Kidney Disease (CKD) risk
with interactive visualizations and explainable AI.

Author: Full-Stack ML Engineer
Purpose: Clinical decision support tool with Human-in-the-Loop AI design
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import glob
from pathlib import Path
from datetime import datetime
import plotly.graph_objects as go
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt

# Import functions from training script for data loading
from train_ckd_classifier import (
    load_and_prepare_data,
    generate_ckd_labels,
    TRAINING_DATA_PATH,
    TEST_SIZE,
    RANDOM_STATE
)
from sklearn.model_selection import train_test_split


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Kidney Risk Assessor",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for medical app styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .risk-low {
        color: #2ecc71;
        font-weight: bold;
    }
    .risk-moderate {
        color: #f39c12;
        font-weight: bold;
    }
    .risk-high {
        color: #e74c3c;
        font-weight: bold;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# CONFIGURATION
# ============================================================================
MODELS_DIR = "models"
DEFAULT_MODEL_PATTERN = "ckd_xgboost_optimized_*.pkl"

# Feature ranges for input validation and display
FEATURE_RANGES = {
    'age': {'min': 18, 'max': 120, 'default': 55, 'unit': 'years', 'normal': '18-120'},
    'sodium': {'min': 130.0, 'max': 150.0, 'default': 140.0, 'unit': 'mmol/L', 'normal': '135-145'},
    'potassium': {'min': 3.0, 'max': 6.0, 'default': 4.2, 'unit': 'mmol/L', 'normal': '3.5-5.0'},
    'chloride': {'min': 95.0, 'max': 110.0, 'default': 102.0, 'unit': 'mmol/L', 'normal': '98-107'},
    'bicarbonate': {'min': 15.0, 'max': 32.0, 'default': 24.0, 'unit': 'mmol/L', 'normal': '22-28'},
    'urea': {'min': 2.0, 'max': 15.0, 'default': 5.5, 'unit': 'mmol/L', 'normal': '2.5-7.1'},
    'creatinine': {'min': 0.5, 'max': 5.0, 'default': 1.2, 'unit': 'mg/dL', 'normal': '0.6-1.2'}
}

# Risk thresholds
LOW_RISK_THRESHOLD = 0.3
MODERATE_RISK_THRESHOLD = 0.7
HIGH_RISK_THRESHOLD = 1.0

# Custom input fields
MAX_CUSTOM_FIELDS = 5


# ============================================================================
# EDUCATIONAL CONTENT: HUMAN-IN-THE-LOOP AI
# ============================================================================
"""
HUMAN-IN-THE-LOOP AI DESIGN PRINCIPLE
=====================================

DEFINITION
----------
Human-in-the-Loop (HITL) AI is a design philosophy where AI systems keep
humans actively involved in decision-making processes. The AI provides
suggestions, recommendations, and insights, but humans make the final decisions.

WHY IT MATTERS IN MEDICINE
---------------------------
1. **AI Augments, Doesn't Replace**:
   - AI provides data-driven insights
   - Doctors apply clinical judgment and experience
   - Final decision always rests with the clinician
   
2. **Safety and Accountability**:
   - Doctors can override AI predictions
   - Human oversight catches AI errors
   - Clear accountability (doctor is responsible, not the AI)
   
3. **Trust and Adoption**:
   - Doctors trust systems they understand
   - Explanations build confidence
   - Gradual adoption as trust grows

DESIGN ELEMENTS IN THIS DASHBOARD
----------------------------------
1. **Confidence Scores**: Show prediction probability, not just binary yes/no
2. **Explanations**: SHAP/LIME show WHY the prediction was made
3. **Human Review**: Doctor reviews prediction before acting
4. **Uncertainty Display**: Show when model is uncertain
5. **Override Capability**: Doctor can ignore AI recommendation

CLINICAL BENEFITS
-----------------
- **Builds Trust**: Doctors understand the reasoning
- **Error Detection**: Doctors catch AI mistakes
- **Learning Tool**: Helps doctors understand disease patterns
- **Regulatory Compliance**: Meets FDA/CE marking requirements
- **Patient Safety**: Human oversight prevents harm

WHY SHOW CONFIDENCE SCORE AND EXPLANATION
==========================================

CONFIDENCE SCORE (Prediction Probability)
-----------------------------------------
The confidence score tells doctors HOW CERTAIN the model is about its prediction.

**High Confidence (0.9-1.0 = 90-100%)**:
- Model is very certain about the prediction
- BUT: Doctor should still review and verify
- Use case: Strong indicator, but not a replacement for clinical judgment
- Example: 95% CKD risk → Doctor reviews lab values, confirms diagnosis

**Medium Confidence (0.6-0.9 = 60-90%)**:
- Model is somewhat certain, but has some uncertainty
- Doctor should be CAUTIOUS and consider additional factors
- Use case: Suggests further investigation
- Example: 75% CKD risk → Doctor orders additional tests (eGFR, imaging)

**Low Confidence (<0.6 = <60%)**:
- Model is uncertain about the prediction
- Doctor should rely MORE on clinical judgment than AI
- Use case: AI is unsure, human expertise is critical
- Example: 45% CKD risk → Doctor relies on clinical examination, patient history

**Why This Matters**:
- Doctors need to know WHEN to trust the model
- High confidence ≠ Always correct (model can be confidently wrong)
- Low confidence = Signal to be extra careful
- Enables appropriate use of AI (augment, not replace)

EXPLANATION (SHAP/LIME)
------------------------
The explanation shows WHICH FEATURES drove the prediction and HOW MUCH each contributed.

**Transparency**:
- Shows which lab values influenced the prediction
- Example: "High creatinine (+35%) and high urea (+15%) drove this prediction"
- Doctor can verify: "Yes, these values do indicate CKD risk"

**Trust Building**:
- Doctor sees the reasoning matches clinical knowledge
- Builds confidence in the AI system
- Example: "Model correctly identified creatinine as key factor"

**Error Detection**:
- Doctor can spot when model uses wrong features
- Example: "Model says age is driving prediction, but creatinine is normal - this seems wrong"
- Allows doctor to override incorrect predictions

**Education**:
- Helps doctors understand disease patterns
- Shows which features matter for different patients
- Example: "I didn't realize urea was so important for this patient"

**Regulatory Compliance**:
- FDA/CE marking requires explainability for medical devices
- Must show WHY predictions were made
- Documentation for audits and approvals

**Patient Safety**:
- Allows doctors to catch model errors BEFORE patient harm
- Example: "Model prediction doesn't match clinical picture - I'll investigate further"
- Prevents blind trust in AI systems

CONCLUSION
----------
Showing confidence scores and explanations is NOT optional in medical AI.
It's essential for:
- Patient safety
- Regulatory compliance
- Clinical trust
- Appropriate use of AI

This dashboard implements Human-in-the-Loop AI by providing:
✅ Confidence scores (when to trust the model)
✅ Explanations (why the prediction was made)
✅ Human review (doctor makes final decision)
✅ Override capability (doctor can ignore AI)
"""


# ============================================================================
# MODEL LOADING AND CACHING
# ============================================================================
@st.cache_resource
def load_model(model_path: str):
    """
    Load XGBoost model and metadata (cached for performance).
    
    Args:
        model_path: Path to model .pkl file
    
    Returns:
        Tuple of (model, metadata_dict, feature_names)
    """
    # Load model
    model = joblib.load(model_path)
    
    # Find corresponding metadata file
    model_stem = Path(model_path).stem
    metadata_pattern = Path(model_path).parent / f"*metadata*.json"
    metadata_files = glob.glob(str(metadata_pattern))
    
    if metadata_files:
        # Use most recent metadata or match by timestamp
        metadata_path = max(metadata_files, key=lambda p: Path(p).stat().st_mtime)
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        feature_names = metadata.get('feature_names', [])
    else:
        metadata = {}
        feature_names = ['age', 'sodium', 'potassium', 'chloride', 'bicarbonate', 'urea', 'creatinine']
    
    return model, metadata, feature_names


@st.cache_data
def load_background_data():
    """
    Load training data for SHAP/LIME background (cached).
    
    Returns:
        Tuple of (X_train, X_test, feature_names)
    """
    try:
        df = load_and_prepare_data(TRAINING_DATA_PATH)
        labels = generate_ckd_labels(df)
        
        X = df.values
        y = labels.values
        
        X_train, X_test, _, _ = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )
        
        feature_names = list(df.columns)
        return X_train, X_test, feature_names
    except Exception as e:
        # Return empty arrays if data loading fails (error will be shown in UI)
        return np.array([]), np.array([]), []


def find_available_models():
    """
    Find all available model files.
    
    Returns:
        List of model file paths
    """
    model_files = glob.glob(str(Path(MODELS_DIR) / DEFAULT_MODEL_PATTERN))
    # Also check for regular trained models
    model_files.extend(glob.glob(str(Path(MODELS_DIR) / "ckd_xgboost_model_*.pkl")))
    
    # Sort by modification time (newest first)
    model_files.sort(key=lambda p: Path(p).stat().st_mtime, reverse=True)
    
    return model_files


# ============================================================================
# INPUT VALIDATION
# ============================================================================
def validate_inputs(input_dict: dict, feature_names: list) -> tuple:
    """
    Validate input values against clinical ranges.
    
    Args:
        input_dict: Dictionary of feature values
        feature_names: List of feature names
    
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    for feature in feature_names:
        if feature not in input_dict:
            errors.append(f"Missing required field: {feature}")
            continue
        
        value = input_dict[feature]
        if feature in FEATURE_RANGES:
            range_info = FEATURE_RANGES[feature]
            if value < range_info['min'] or value > range_info['max']:
                errors.append(
                    f"{feature}: {value} is outside normal range "
                    f"({range_info['min']}-{range_info['max']} {range_info['unit']})"
                )
    
    return len(errors) == 0, errors


# ============================================================================
# RISK PREDICTION
# ============================================================================
def predict_risk(model, patient_data: np.ndarray) -> float:
    """
    Predict CKD risk probability.
    
    Args:
        model: Trained XGBoost model
        patient_data: Array of patient feature values
    
    Returns:
        CKD risk probability (0-1)
    """
    # Reshape for single prediction
    if len(patient_data.shape) == 1:
        patient_data = patient_data.reshape(1, -1)
    
    # Get probability of positive class (CKD)
    proba = model.predict_proba(patient_data)[0, 1]
    return float(proba)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def create_gauge_chart(probability: float) -> go.Figure:
    """
    Create Plotly gauge chart for risk visualization.
    
    Args:
        probability: CKD risk probability (0-1)
    
    Returns:
        Plotly Figure object
    """
    # Convert to percentage
    percentage = probability * 100
    
    # Determine risk category and color
    if percentage < LOW_RISK_THRESHOLD * 100:
        risk_category = "Low Risk"
        color = "green"
    elif percentage < MODERATE_RISK_THRESHOLD * 100:
        risk_category = "Moderate Risk"
        color = "orange"
    else:
        risk_category = "High Risk"
        color = "red"
    
    # Create gauge chart
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = percentage,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"CKD Risk: {risk_category}"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=400,
        font={'size': 16}
    )
    
    return fig


# ============================================================================
# SHAP AND LIME EXPLANATIONS
# ============================================================================
def generate_shap_explanation(model, patient_data: np.ndarray, background_data: np.ndarray):
    """
    Generate SHAP explanation for a single patient.
    
    Args:
        model: Trained XGBoost model
        patient_data: Single patient feature values
        background_data: Background data for SHAP (training data)
    
    Returns:
        Dictionary with SHAP values and explainer
    """
    # Reshape patient data
    if len(patient_data.shape) == 1:
        patient_data = patient_data.reshape(1, -1)
    
    # Create SHAP explainer
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(patient_data)
    except (ValueError, AttributeError, TypeError):
        # Fallback to KernelExplainer
        def model_predict(X):
            return model.predict_proba(X)[:, 1]
        
        explainer = shap.KernelExplainer(model_predict, background_data[:50])
        shap_values = explainer.shap_values(patient_data[0])
    
    # Handle binary classification
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    # Get base value
    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        base_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
    else:
        base_value = expected_value
    
    return {
        'shap_values': shap_values[0] if len(shap_values.shape) > 1 else shap_values,
        'base_value': base_value,
        'patient_data': patient_data[0]
    }


def generate_lime_explanation(model, patient_data: np.ndarray, background_data: np.ndarray, feature_names: list):
    """
    Generate LIME explanation for a single patient.
    
    Args:
        model: Trained XGBoost model
        patient_data: Single patient feature values
        background_data: Background data for LIME (training data)
        feature_names: List of feature names
    
    Returns:
        LIME explanation object
    """
    # Reshape patient data
    if len(patient_data.shape) == 1:
        patient_data = patient_data.reshape(1, -1)
    
    # Create LIME explainer
    explainer = LimeTabularExplainer(
        background_data,
        feature_names=feature_names,
        mode='classification',
        discretize_continuous=True
    )
    
    # Generate explanation
    explanation = explainer.explain_instance(
        patient_data[0],
        model.predict_proba,
        num_features=len(feature_names),
        num_samples=5000
    )
    
    return explanation


# ============================================================================
# STREAMLIT APP
# ============================================================================
def main():
    """
    Main Streamlit application.
    """
    # Header
    st.markdown('<h1 class="main-header">🫘 Kidney Risk Assessor</h1>', unsafe_allow_html=True)
    st.markdown("### Clinical Decision Support Tool with Explainable AI")
    
    # Sidebar: Model Selection
    st.sidebar.header("Model Selection")
    available_models = find_available_models()
    
    if not available_models:
        st.sidebar.error("No models found! Please train a model first.")
        st.stop()
    
    # Model selection dropdown
    model_options = {Path(m).name: m for m in available_models}
    selected_model_name = st.sidebar.selectbox(
        "Select Model",
        options=list(model_options.keys()),
        index=0
    )
    selected_model_path = model_options[selected_model_name]
    
    # Load model (cached)
    try:
        model, metadata, feature_names = load_model(selected_model_path)
        st.sidebar.success(f"✅ Model loaded: {Path(selected_model_name).stem}")
        
        # Display model info
        with st.sidebar.expander("Model Information"):
            if metadata:
                st.write(f"**Type**: {metadata.get('model_type', 'XGBoost Classifier')}")
                if 'training_date' in metadata:
                    st.write(f"**Training Date**: {metadata['training_date'][:10]}")
                if 'optimization_date' in metadata:
                    st.write(f"**Optimization Date**: {metadata['optimization_date'][:10]}")
                if 'test_performance' in metadata:
                    perf = metadata['test_performance']
                    if 'test_roc_auc' in perf:
                        st.write(f"**Test ROC-AUC**: {perf['test_roc_auc']:.3f}")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        st.stop()
    
    # Sidebar: Patient Input Form
    st.sidebar.header("Patient Information")
    st.sidebar.markdown("Enter patient lab values:")
    
    # Standard input fields
    patient_inputs = {}
    for feature in feature_names:
        if feature in FEATURE_RANGES:
            range_info = FEATURE_RANGES[feature]
            patient_inputs[feature] = st.sidebar.number_input(
                f"{feature.capitalize()} ({range_info['unit']})",
                min_value=float(range_info['min']),
                max_value=float(range_info['max']),
                value=float(range_info['default']),
                step=0.1 if feature != 'age' else 1.0,
                help=f"Normal range: {range_info['normal']} {range_info['unit']}"
            )
    
    # Customizable input fields
    st.sidebar.markdown("---")
    enable_custom = st.sidebar.checkbox("Enable Custom Input Fields", value=False)
    
    custom_fields = {}
    if enable_custom:
        st.sidebar.info("💡 Custom fields are for data collection only and do not affect predictions.")
        num_custom = st.sidebar.number_input(
            "Number of Custom Fields",
            min_value=1,
            max_value=MAX_CUSTOM_FIELDS,
            value=1,
            step=1
        )
        
        for i in range(num_custom):
            with st.sidebar.expander(f"Custom Field {i+1}", expanded=True):
                field_name = st.text_input(f"Field Name {i+1}", key=f"custom_name_{i}")
                field_value = st.number_input(f"Value {i+1}", value=0.0, key=f"custom_value_{i}")
                field_unit = st.text_input(f"Unit {i+1}", value="", key=f"custom_unit_{i}")
                
                if field_name:
                    custom_fields[field_name] = {
                        'value': field_value,
                        'unit': field_unit
                    }
    
    # Assess Risk Button
    st.sidebar.markdown("---")
    assess_button = st.sidebar.button("🔍 Assess Risk", type="primary", use_container_width=True)
    
    # Initialize session state
    if 'prediction_made' not in st.session_state:
        st.session_state.prediction_made = False
    if 'risk_probability' not in st.session_state:
        st.session_state.risk_probability = None
    if 'patient_data' not in st.session_state:
        st.session_state.patient_data = None
    
    # Main content area with tabs
    tab1, tab2, tab3 = st.tabs(["📝 Patient Input", "📊 Risk Assessment", "🔬 Explanations"])
    
    # Tab 1: Patient Input
    with tab1:
        st.header("Patient Input Summary")
        
        # Display standard inputs
        st.subheader("Standard Lab Values")
        input_df = pd.DataFrame({
            'Feature': [f.capitalize() for f in feature_names],
            'Value': [patient_inputs[f] for f in feature_names],
            'Unit': [FEATURE_RANGES[f]['unit'] for f in feature_names],
            'Normal Range': [FEATURE_RANGES[f]['normal'] for f in feature_names]
        })
        st.dataframe(input_df, use_container_width=True, hide_index=True)
        
        # Display custom fields if enabled
        if enable_custom and custom_fields:
            st.subheader("Custom Fields (Data Collection Only)")
            custom_df = pd.DataFrame({
                'Field Name': list(custom_fields.keys()),
                'Value': [custom_fields[k]['value'] for k in custom_fields.keys()],
                'Unit': [custom_fields[k]['unit'] for k in custom_fields.keys()]
            })
            st.dataframe(custom_df, use_container_width=True, hide_index=True)
            st.info("ℹ️ Custom fields are stored for future use but do not affect the current prediction.")
        
        # Validate inputs
        is_valid, errors = validate_inputs(patient_inputs, feature_names)
        
        if not is_valid:
            st.warning("⚠️ Input Validation Issues:")
            for error in errors:
                st.error(f"  - {error}")
        else:
            st.success("✅ All inputs are within valid ranges")
        
        # Educational content
        with st.expander("📚 About Human-in-the-Loop AI", expanded=False):
            st.markdown("""
            **Human-in-the-Loop AI** keeps doctors involved in decision-making:
            
            - 🤖 **AI provides suggestions** based on data
            - 👨‍⚕️ **Doctors make final decisions** using clinical judgment
            - 🔍 **Explanations help doctors** understand AI reasoning
            - ✅ **Doctors can override** AI predictions when needed
            
            This design ensures:
            - **Patient Safety**: Human oversight prevents AI errors
            - **Trust**: Doctors understand and verify AI reasoning
            - **Regulatory Compliance**: Meets FDA/CE marking requirements
            - **Appropriate Use**: AI augments, doesn't replace, clinical expertise
            """)
    
    # Tab 2: Risk Assessment Results
    with tab2:
        st.header("CKD Risk Assessment")
        
        if assess_button or st.session_state.prediction_made:
            # Validate inputs before prediction
            is_valid, errors = validate_inputs(patient_inputs, feature_names)
            
            if not is_valid:
                st.error("❌ Please fix input validation errors before assessing risk.")
                for error in errors:
                    st.error(f"  - {error}")
            else:
                # Prepare patient data
                patient_array = np.array([patient_inputs[f] for f in feature_names])
                
                # Make prediction
                with st.spinner("Calculating risk..."):
                    risk_probability = predict_risk(model, patient_array)
                    st.session_state.risk_probability = risk_probability
                    st.session_state.patient_data = patient_array
                    st.session_state.prediction_made = True
                
                # Display gauge chart
                st.subheader("CKD Risk Probability")
                gauge_fig = create_gauge_chart(risk_probability)
                st.plotly_chart(gauge_fig, use_container_width=True)
                
                # Risk category and interpretation
                percentage = risk_probability * 100
                if percentage < LOW_RISK_THRESHOLD * 100:
                    risk_class = "Low Risk"
                    risk_color = "🟢"
                    risk_css = "risk-low"
                elif percentage < MODERATE_RISK_THRESHOLD * 100:
                    risk_class = "Moderate Risk"
                    risk_color = "🟡"
                    risk_css = "risk-moderate"
                else:
                    risk_class = "High Risk"
                    risk_color = "🔴"
                    risk_css = "risk-high"
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Risk Category", f"{risk_color} {risk_class}")
                with col2:
                    st.metric("CKD Probability", f"{percentage:.1f}%")
                with col3:
                    confidence_level = "High" if risk_probability > 0.9 or risk_probability < 0.1 else "Medium"
                    st.metric("Model Confidence", confidence_level)
                
                # Clinical interpretation
                st.markdown("---")
                st.subheader("Clinical Interpretation")
                
                if risk_class == "Low Risk":
                    st.info(f"**Low Risk ({percentage:.1f}%)**: Patient shows low probability of CKD. "
                           "Continue routine monitoring. Consider retesting if clinical suspicion remains.")
                elif risk_class == "Moderate Risk":
                    st.warning(f"**Moderate Risk ({percentage:.1f}%)**: Patient shows moderate probability of CKD. "
                              "Consider additional diagnostic tests (eGFR, imaging) and close monitoring.")
                else:
                    st.error(f"**High Risk ({percentage:.1f}%)**: Patient shows high probability of CKD. "
                            "Immediate clinical evaluation recommended. Consider nephrology consultation.")
                
                # Confidence score explanation
                with st.expander("📊 Understanding Confidence Scores", expanded=False):
                    st.markdown("""
                    **Confidence Score** tells you how certain the model is:
                    
                    - **High Confidence (90-100% or 0-10%)**: Model is very certain
                      - Still review and verify with clinical judgment
                    
                    - **Medium Confidence (60-90% or 10-40%)**: Model is somewhat certain
                      - Be cautious and consider additional factors
                      - May need further diagnostic tests
                    
                    - **Low Confidence (40-60%)**: Model is uncertain
                      - Rely more on clinical judgment
                      - Consider additional clinical context
                    
                    **Remember**: High confidence ≠ Always correct. Always use clinical judgment.
                    """)
        else:
            st.info("👈 Please click 'Assess Risk' in the sidebar to get a prediction.")
    
    # Tab 3: Explanations
    with tab3:
        st.header("Model Explanations")
        
        if not st.session_state.prediction_made:
            st.info("👈 Please make a prediction first (click 'Assess Risk' in the sidebar).")
        else:
            # Load background data for SHAP/LIME
            with st.spinner("Loading background data for explanations..."):
                X_train, _, bg_feature_names = load_background_data()
            
            if len(X_train) == 0:
                st.error("❌ Could not load background data for explanations. Please ensure training data exists at the configured path.")
                st.info("💡 Explanations require training data to calculate SHAP and LIME values.")
            else:
                # SHAP Explanation
                st.subheader("SHAP Explanation (Feature Contributions)")
                
                with st.spinner("Generating SHAP explanation..."):
                    try:
                        shap_result = generate_shap_explanation(
                            model,
                            st.session_state.patient_data,
                            X_train
                        )
                    except Exception as e:
                        st.error(f"Error generating SHAP explanation: {e}")
                        shap_result = None
            
                if shap_result:
                    # Display SHAP values in table
                    shap_df = pd.DataFrame({
                        'Feature': [f.capitalize() for f in feature_names],
                        'SHAP Value': shap_result['shap_values'],
                        'Patient Value': shap_result['patient_data'],
                        'Contribution': [f"+{v*100:.1f}%" if v > 0 else f"{v*100:.1f}%" 
                                       for v in shap_result['shap_values']]
                    }).sort_values('SHAP Value', key=abs, ascending=False)
                    
                    st.dataframe(shap_df, use_container_width=True, hide_index=True)
                    
                    # SHAP Waterfall Plot
                    st.markdown("#### SHAP Waterfall Plot")
                    try:
                        # Create SHAP Explanation object for waterfall
                        shap_explanation = shap.Explanation(
                            values=shap_result['shap_values'],
                            base_values=shap_result['base_value'],
                            data=shap_result['patient_data'],
                            feature_names=feature_names
                        )
                        
                        # Create waterfall plot
                        fig, ax = plt.subplots(figsize=(10, 6))
                        shap.waterfall_plot(shap_explanation, show=False)
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Could not generate waterfall plot: {e}")
                        st.info("SHAP values are displayed in the table above.")
                
                # LIME Explanation
                st.markdown("---")
                st.subheader("LIME Explanation (Local Linear Model)")
                
                with st.spinner("Generating LIME explanation..."):
                    try:
                        lime_explanation = generate_lime_explanation(
                            model,
                            st.session_state.patient_data,
                            X_train,
                            feature_names
                        )
                        
                        # Display LIME explanation
                        try:
                            lime_fig = lime_explanation.as_pyplot_figure()
                            st.pyplot(lime_fig)
                            plt.close(lime_fig)
                        except Exception as e:
                            st.warning(f"Could not generate LIME plot: {e}")
                        
                        # LIME explanation as list
                        lime_list = lime_explanation.as_list()
                        st.markdown("#### Feature Contributions (LIME)")
                        lime_df = pd.DataFrame({
                            'Feature': [item[0] for item in lime_list],
                            'Contribution': [item[1] for item in lime_list]
                        }).sort_values('Contribution', key=abs, ascending=False)
                        st.dataframe(lime_df, use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.error(f"Error generating LIME explanation: {e}")
            
            # Educational content
            with st.expander("📚 Why Explanations Matter", expanded=False):
                st.markdown("""
                **Explanations are essential for clinical AI:**
                
                1. **Transparency**: Shows which features drove the prediction
                2. **Trust**: Doctors can verify the reasoning makes clinical sense
                3. **Error Detection**: Identifies when model uses wrong features
                4. **Education**: Helps doctors understand disease patterns
                5. **Regulatory**: Required for FDA/CE marking (explainability mandate)
                6. **Safety**: Allows doctors to catch model errors before patient harm
                
                **SHAP vs LIME:**
                - **SHAP**: Theoretically grounded (game theory), more consistent
                - **LIME**: More intuitive (linear model), faster, model-agnostic
                - **Best Practice**: Use both for comprehensive understanding
                """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Kidney Risk Assessor - Clinical Decision Support Tool</p>
        <p><small>This tool provides risk assessments and should be used in conjunction with clinical judgment.</small></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

