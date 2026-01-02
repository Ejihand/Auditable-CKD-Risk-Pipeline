"""
Model Explainability Script using SHAP and LIME

This script generates explanations for XGBoost CKD predictions using:
- SHAP (SHapley Additive exPlanations): Game theory-based feature contributions
- LIME (Local Interpretable Model-agnostic Explanations): Local linear approximations

Author: Clinical AI Safety Researcher
Purpose: Provide interpretable explanations for individual patient predictions
"""

import pandas as pd
import numpy as np
import argparse
import json
import joblib
from datetime import datetime
from pathlib import Path
import glob
import matplotlib.pyplot as plt
import shap
from lime import lime_tabular
from lime.lime_tabular import LimeTabularExplainer

# Import functions from training script
from train_ckd_classifier import (
    load_and_prepare_data,
    generate_ckd_labels,
    TRAINING_DATA_PATH,
    TEST_SIZE,
    RANDOM_STATE
)
from sklearn.model_selection import train_test_split


# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
# Default model pattern (latest optimized model)
DEFAULT_MODEL_PATTERN = "models/ckd_xgboost_optimized_*.pkl"

# Output directories
PLOT_OUTPUT_DIR = "reports/explainability"

# SHAP parameters
SHAP_SAMPLE_SIZE = 100  # Number of samples for SHAP calculation (for speed)

# LIME parameters
LIME_NUM_FEATURES = 7  # Number of features to show in explanation
LIME_NUM_SAMPLES = 5000  # Number of samples for LIME


# ============================================================================
# EDUCATIONAL CONTENT: GAME THEORY ORIGIN OF SHAPLEY VALUES
# ============================================================================
"""
GAME THEORY ORIGIN OF SHAPLEY VALUES
====================================

THE ORIGINAL PROBLEM (1953, Lloyd Shapley)
-------------------------------------------
In cooperative game theory, players form coalitions to achieve a common goal.
The question: "How do we fairly distribute the total payoff among all players?"

Example: Three players (A, B, C) can form coalitions:
- {A} alone: 10 points
- {B} alone: 20 points
- {C} alone: 15 points
- {A, B} together: 40 points (more than sum of individuals!)
- {A, C} together: 35 points
- {B, C} together: 45 points
- {A, B, C} together: 60 points

Question: How much should each player get? Not just their individual contribution,
but their contribution to the team.

SHAPLEY'S SOLUTION
------------------
Shapley's formula calculates each player's "fair share" based on their
marginal contribution across ALL possible coalitions.

Shapley Value = Average of (marginal contribution) across all possible coalitions

Marginal Contribution = Value(coalition with player) - Value(coalition without player)

Example Calculation:
- Player A's contribution to {B, C}: 60 - 45 = 15
- Player A's contribution to {B}: 40 - 20 = 20
- Player A's contribution to {C}: 35 - 15 = 20
- Player A's contribution to {}: 10 - 0 = 10
- Shapley Value(A) = Average of all marginal contributions

FAIRNESS PROPERTIES (Axioms)
----------------------------
1. **Efficiency**: Sum of all Shapley values = Total value of grand coalition
   - All payoff is distributed, nothing is lost
   
2. **Symmetry**: Players with identical contributions get same value
   - If A and B contribute equally, they get equal shares
   
3. **Dummy**: Players who don't contribute get zero
   - If adding a player never changes the outcome, their value = 0
   
4. **Additivity**: Works across multiple games
   - If game = Game1 + Game2, then Shapley(Game) = Shapley(Game1) + Shapley(Game2)

TRANSLATION TO MACHINE LEARNING
--------------------------------
In ML, we translate the game theory problem:

**Original Game Theory:**
- Players = Team members
- Payoff = Total team reward
- Coalition = Subset of team members

**Machine Learning Translation:**
- Players = Features (age, creatinine, urea, etc.)
- Payoff = Model prediction (probability of CKD)
- Coalition = Subset of features used in prediction

**Shapley Value for a Feature:**
- Average marginal contribution across all possible feature subsets
- Answers: "How much does this feature contribute to the prediction?"

Example:
- Prediction with all features: 0.85 (85% CKD probability)
- Prediction without creatinine: 0.60 (60% CKD probability)
- Creatinine's marginal contribution: 0.85 - 0.60 = 0.25
- But we average this across ALL possible feature combinations

WHY SHAPLEY VALUES ARE IDEAL FOR ML
------------------------------------
1. **Theoretically Grounded**: Based on solid game theory (Nobel Prize 2012)
2. **Fair Distribution**: Satisfies all fairness axioms
3. **Additive**: Sum of all feature contributions = total prediction
4. **Consistent**: Same feature gets same value regardless of other features
5. **Interpretable**: Easy to understand "this feature contributed X to prediction"

CLINICAL SIGNIFICANCE
---------------------
For doctors, Shapley values answer:
- "Why did the model predict CKD for this patient?"
- "Which lab values drove this prediction?"
- "How much did each feature contribute?"

This enables:
- Trust: Doctors understand the reasoning
- Debugging: Identify when model uses wrong features
- Education: Learn which features matter for specific patients
- Regulatory: Demonstrate model interpretability (FDA/CE marking requirement)
"""


# ============================================================================
# EDUCATIONAL CONTENT: INTERPRETING SHAP SUMMARY PLOT COLORS
# ============================================================================
"""
INTERPRETING SHAP SUMMARY PLOT COLORS
======================================

The SHAP summary plot shows feature importance AND feature value effects.
Understanding the colors is crucial for clinical interpretation.

COLOR CODING
------------
- **RED**: High feature value (above median/mean)
- **BLUE**: Low feature value (below median/mean)

HORIZONTAL POSITION (X-axis)
----------------------------
- **RIGHT (Positive SHAP)**: Feature pushes prediction TOWARD positive class (CKD)
- **LEFT (Negative SHAP)**: Feature pushes prediction AWAY from positive class (Healthy)

INTERPRETATION COMBINATIONS
----------------------------
1. **Red on the RIGHT**:
   - High feature value → Increases CKD prediction
   - Example: High creatinine (red, right) = High creatinine increases CKD risk
   - Clinical: "Elevated creatinine is driving CKD prediction"

2. **Red on the LEFT**:
   - High feature value → Decreases CKD prediction (makes patient healthier)
   - Example: High bicarbonate (red, left) = High bicarbonate decreases CKD risk
   - Clinical: "Normal/high bicarbonate suggests healthy kidney function"

3. **Blue on the RIGHT**:
   - Low feature value → Increases CKD prediction
   - Example: Low bicarbonate (blue, right) = Low bicarbonate increases CKD risk
   - Clinical: "Low bicarbonate (acidosis) suggests kidney dysfunction"

4. **Blue on the LEFT**:
   - Low feature value → Decreases CKD prediction (makes patient healthier)
   - Example: Low creatinine (blue, left) = Low creatinine decreases CKD risk
   - Clinical: "Normal/low creatinine suggests healthy kidney function"

DENSITY OF POINTS
-----------------
- **More points** = More common feature values
- **Fewer points** = Rare feature values (outliers)
- Dense clusters = Typical patient values
- Sparse regions = Unusual cases

FEATURE ORDERING
----------------
Features are ordered by importance (most important at top):
- Top features have larger SHAP value magnitudes
- These features have bigger impact on predictions overall

CLINICAL EXAMPLE
----------------
If creatinine appears at the top with red points on the right:
- Creatinine is the most important feature
- High creatinine values strongly predict CKD
- This makes clinical sense (creatinine is key kidney function marker)

If age appears lower with mixed red/blue:
- Age is less important than creatinine
- Both high and low age can affect predictions differently
- Age effect is more nuanced
"""


# ============================================================================
# EDUCATIONAL CONTENT: WHY GLOBAL FEATURE IMPORTANCE IS INSUFFICIENT
# ============================================================================
"""
WHY GLOBAL FEATURE IMPORTANCE IS INSUFFICIENT FOR INDIVIDUAL PATIENTS
======================================================================

THE PROBLEM WITH GLOBAL IMPORTANCE
----------------------------------
Global feature importance tells us: "Which features are important ON AVERAGE?"

Example Global Importance Ranking:
1. Creatinine (most important)
2. Urea
3. Age
4. Bicarbonate
5. Potassium
6. Sodium
7. Chloride (least important)

This is useful for:
- Understanding model behavior overall
- Feature selection
- Model debugging

BUT IT DOESN'T ANSWER THE CRITICAL QUESTION:
"Why did the model predict CKD for THIS specific patient?"

THE CLINICAL DILEMMA
-------------------
Consider two patients both predicted as CKD:

**Patient A:**
- Creatinine: 2.5 (very high)
- Urea: 8.0 (elevated)
- Age: 65
- Other values: Normal

Global importance says "creatinine is #1", and indeed Patient A has high creatinine.
This makes sense. ✅

**Patient B:**
- Creatinine: 1.0 (normal!)
- Urea: 12.0 (very high!)
- Age: 72
- Bicarbonate: 14.0 (very low, acidosis)
- Other values: Normal

Global importance says "creatinine is #1", but Patient B has NORMAL creatinine!
The prediction is driven by:
- Very high urea (12.0)
- Very low bicarbonate (14.0, acidosis)
- Older age (72)

If we only look at global importance, we'd think "creatinine drove this prediction"
but that's WRONG for Patient B! ❌

WHY THIS MATTERS IN CLINICAL PRACTICE
--------------------------------------
1. **Treatment Decisions**: 
   - Patient A: Focus on creatinine management
   - Patient B: Focus on urea and acidosis
   - Different treatments for different root causes!

2. **Trust and Transparency**:
   - Doctor: "Why CKD? Creatinine is normal..."
   - Model: "Actually, it's the high urea and acidosis"
   - Without local explanation, doctor loses trust

3. **Error Detection**:
   - If model uses wrong features, local explanation reveals it
   - Global importance hides these errors

4. **Regulatory Compliance**:
   - FDA/CE marking requires explanations for individual predictions
   - "Why THIS patient?" not "What's important in general?"

THE SOLUTION: LOCAL EXPLANATIONS
---------------------------------
Local explanations (SHAP waterfall, LIME) show feature contributions for
INDIVIDUAL patients:

**Patient A's Local Explanation:**
- Creatinine: +0.35 (biggest contributor, increases CKD probability)
- Urea: +0.15
- Age: +0.05
- Others: Small contributions
- Total: 0.85 CKD probability

**Patient B's Local Explanation:**
- Urea: +0.30 (biggest contributor!)
- Bicarbonate: -0.25 (low value increases risk)
- Age: +0.15
- Creatinine: +0.05 (small contribution, normal value)
- Others: Small contributions
- Total: 0.82 CKD probability

Now doctors understand:
- Patient A: Driven by creatinine (expected)
- Patient B: Driven by urea and acidosis (different mechanism!)

CLINICAL DECISION SUPPORT
-------------------------
Local explanations enable:
- **Personalized explanations**: "For THIS patient, urea is the key concern"
- **Targeted interventions**: Focus treatment on the actual drivers
- **Risk communication**: Explain to patients why they're at risk
- **Quality assurance**: Verify model uses clinically relevant features

CONCLUSION
----------
Global importance: "What matters in general?"
Local explanations: "What matters for THIS patient?"

Both are valuable, but for clinical decision-making, local explanations are essential.
"""


# ============================================================================
# EDUCATIONAL CONTENT: LIME EXPLANATION
# ============================================================================
"""
LIME (LOCAL INTERPRETABLE MODEL-AGNOSTIC EXPLANATIONS)
=======================================================

WHAT IS LIME?
-------------
LIME creates simple, interpretable explanations for individual predictions
by approximating the complex model locally with a simpler model.

HOW LIME WORKS (Step-by-Step)
------------------------------
1. **Select Instance**: Choose the patient we want to explain
   - Example: Patient with creatinine=2.5, urea=8.0, age=65

2. **Perturb Data**: Create variations of this patient
   - Slightly change feature values
   - Generate 5000 similar (but not identical) patients
   - Example variations:
     * Patient 1: creatinine=2.4, urea=8.1, age=64
     * Patient 2: creatinine=2.6, urea=7.9, age=66
     * Patient 3: creatinine=2.3, urea=8.2, age=65
     * ... (5000 variations)

3. **Get Predictions**: Run complex model on all variations
   - Original model (XGBoost) predicts for each variation
   - Get 5000 predictions

4. **Weight by Proximity**: Closer variations get higher weight
   - Variations very similar to original get high weight
   - Variations very different get low weight
   - This focuses on local behavior

5. **Fit Simple Model**: Train a linear model on weighted data
   - Simple model: prediction = w1*creatinine + w2*urea + w3*age + ...
   - Weights (w1, w2, w3) show feature importance locally
   - This linear model approximates XGBoost around this patient

6. **Extract Explanation**: Use simple model's coefficients
   - Positive coefficient = feature increases prediction
   - Negative coefficient = feature decreases prediction
   - Magnitude = how much it matters

ADVANTAGES OF LIME
------------------
1. **Model-Agnostic**: Works with ANY model (XGBoost, neural networks, etc.)
2. **Intuitive**: Linear model is easy to understand
3. **Fast**: Once trained, explanations are instant
4. **Flexible**: Can explain any type of prediction (classification, regression)

LIMITATIONS OF LIME
-------------------
1. **Local Approximation**: Only accurate near the specific instance
   - Explanation for Patient A may not apply to Patient B
   
2. **Sampling Dependent**: Quality depends on perturbation strategy
   - Poor sampling = poor explanation
   
3. **May Miss Global Patterns**: Focuses on local behavior only
   - Doesn't capture complex interactions far from the instance

4. **Instability**: Small changes in instance can change explanation
   - Slightly different patient → different explanation

WHEN TO USE LIME
----------------
- **Quick Explanations**: Need fast, simple explanation
- **Model-Agnostic Needs**: Explaining black-box models
- **Complement to SHAP**: Use both for comprehensive understanding
- **Non-Technical Audiences**: Linear model is easier to explain

LIME vs SHAP
------------
- **SHAP**: Theoretically grounded (game theory), more consistent
- **LIME**: More intuitive (linear), faster, model-agnostic
- **Best Practice**: Use both for comprehensive explanations
"""


# ============================================================================
# MODEL AND DATA LOADING
# ============================================================================
def find_latest_model(pattern: str = None) -> Path:
    """
    Find the latest model file matching the pattern.
    
    Args:
        pattern: Glob pattern for model files (defaults to optimized model)
    
    Returns:
        Path to latest model file
    
    Raises:
        FileNotFoundError: If no model files found
    """
    if pattern is None:
        pattern = DEFAULT_MODEL_PATTERN
    
    model_files = glob.glob(pattern)
    
    if not model_files:
        raise FileNotFoundError(
            f"No model files found matching pattern: {pattern}\n"
            f"Please train a model first using train_ckd_classifier.py or tune_hyperparameters.py"
        )
    
    # Sort by modification time, get latest
    latest_model = max(model_files, key=lambda p: Path(p).stat().st_mtime)
    return Path(latest_model)


def load_model_and_metadata(model_path: Path) -> tuple:
    """
    Load model and corresponding metadata.
    
    Args:
        model_path: Path to model .pkl file
    
    Returns:
        Tuple of (model, metadata_dict, feature_names)
    """
    # Load model
    model = joblib.load(model_path)
    print(f"Loaded model from: {model_path}")
    
    # Find corresponding metadata file
    model_stem = model_path.stem.replace('_optimized', '').replace('ckd_xgboost_', '')
    metadata_pattern = model_path.parent / f"ckd_xgboost*metadata*{model_stem.split('_')[-2]}_{model_stem.split('_')[-1]}.json"
    
    # Try to find metadata
    metadata_files = glob.glob(str(metadata_pattern))
    
    if not metadata_files:
        # Try alternative pattern
        metadata_pattern = model_path.parent / f"*metadata*.json"
        metadata_files = glob.glob(str(metadata_pattern))
        if metadata_files:
            # Use most recent metadata
            metadata_path = max(metadata_files, key=lambda p: Path(p).stat().st_mtime)
        else:
            raise FileNotFoundError(f"Could not find metadata file for model: {model_path}")
    else:
        metadata_path = metadata_files[0]
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    feature_names = metadata.get('feature_names', [])
    
    if not feature_names:
        # Fallback: use default feature names
        feature_names = ['age', 'sodium', 'potassium', 'chloride', 'bicarbonate', 'urea', 'creatinine']
        print("⚠️  Warning: Feature names not found in metadata, using defaults")
    
    print(f"Loaded metadata from: {metadata_path}")
    print(f"Features: {feature_names}")
    
    return model, metadata, feature_names


def prepare_test_data(feature_names: list) -> tuple:
    """
    Prepare test data using same split as training.
    
    Args:
        feature_names: List of feature names
    
    Returns:
        Tuple of (X_train, X_test, y_test, feature_names)
    """
    # Load and prepare data (same as training script)
    df = load_and_prepare_data(TRAINING_DATA_PATH)
    labels = generate_ckd_labels(df)
    
    # Prepare features and labels
    X = df.values
    y = labels.values
    
    # Train/test split (same random state as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    
    print(f"Test set size: {len(X_test)} samples")
    print(f"Training set size: {len(X_train)} samples (for LIME background)")
    
    return X_train, X_test, y_test, feature_names


# ============================================================================
# SHAP EXPLANATIONS
# ============================================================================
def generate_shap_explanations(
    model,
    X_test: np.ndarray,
    feature_names: list,
    patient_index: int = 0,
    sample_size: int = None
) -> dict:
    """
    Generate SHAP explanations for the model.
    
    Args:
        model: Trained XGBoost model
        X_test: Test features
        feature_names: List of feature names
        patient_index: Index of patient for waterfall plot
        sample_size: Number of samples for SHAP calculation (None = use all)
    
    Returns:
        Dictionary with SHAP values and explainer
    """
    print("\n" + "="*70)
    print("Generating SHAP Explanations")
    print("="*70)
    
    # Limit sample size for speed (SHAP can be slow on large datasets)
    if sample_size is None:
        sample_size = min(SHAP_SAMPLE_SIZE, len(X_test))
    
    X_shap = X_test[:sample_size] if sample_size < len(X_test) else X_test
    
    print(f"Calculating SHAP values for {len(X_shap)} samples...")
    print("This may take a few minutes. Please wait...")
    
    # Create SHAP explainer
    # Try TreeExplainer first (most efficient for tree models)
    # If it fails, fall back to KernelExplainer (more compatible but slower)
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    except (ValueError, AttributeError, TypeError) as e:
        print(f"⚠️  TreeExplainer failed ({str(e)[:100]}...), using KernelExplainer instead (slower but more compatible)...")
        # Use KernelExplainer as fallback (works with any model)
        # Create a wrapper function for model prediction
        def model_predict(X):
            return model.predict_proba(X)[:, 1]  # Return probability of positive class
        
        # Use small background sample for efficiency
        background_sample = X_shap[:min(50, len(X_shap))]
        explainer = shap.KernelExplainer(model_predict, background_sample)
        shap_values = explainer.shap_values(X_shap)
    
    # For binary classification, get values for positive class (class 1)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class values
    
    print(f"SHAP values calculated successfully!")
    print(f"SHAP values shape: {shap_values.shape}")
    
    return {
        'explainer': explainer,
        'shap_values': shap_values,
        'X_shap': X_shap,
        'feature_names': feature_names
    }


def save_shap_plots(
    shap_results: dict,
    patient_index: int = 0,
    output_dir: str = PLOT_OUTPUT_DIR
) -> dict:
    """
    Generate and save SHAP plots.
    
    Args:
        shap_results: Dictionary from generate_shap_explanations
        patient_index: Index of patient for waterfall plot
        output_dir: Directory to save plots
    
    Returns:
        Dictionary with paths to saved plots
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    shap_values = shap_results['shap_values']
    X_shap = shap_results['X_shap']
    feature_names = shap_results['feature_names']
    
    # Get base value (expected value)
    expected_value = shap_results['explainer'].expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        # For binary classification, use positive class expected value
        base_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
    else:
        base_value = expected_value
    
    # Create SHAP Explanation object for waterfall plot
    shap_explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(X_shap), base_value),
        data=X_shap,
        feature_names=feature_names
    )
    
    plot_paths = {}
    
    # 1. Summary Plot (Global Importance)
    print("\nGenerating SHAP Summary Plot (Global Importance)...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False)
    plt.tight_layout()
    
    # Save as PNG
    summary_png = Path(output_dir) / f"shap_summary_plot_{timestamp}.png"
    plt.savefig(summary_png, dpi=300, bbox_inches='tight')
    plot_paths['summary_png'] = str(summary_png)
    print(f"  Saved: {summary_png}")
    
    # Save as PDF
    summary_pdf = Path(output_dir) / f"shap_summary_plot_{timestamp}.pdf"
    plt.savefig(summary_pdf, bbox_inches='tight')
    plot_paths['summary_pdf'] = str(summary_pdf)
    print(f"  Saved: {summary_pdf}")
    
    plt.close()
    
    # 2. Waterfall Plot (Local Explanation for one patient)
    print(f"\nGenerating SHAP Waterfall Plot for patient index {patient_index}...")
    
    # Ensure patient_index is valid
    if patient_index >= len(X_shap):
        print(f"⚠️  Warning: patient_index {patient_index} out of range, using index 0")
        patient_index = 0
    
    plt.figure(figsize=(10, 8))
    shap.waterfall_plot(
        shap_explanation[patient_index],
        show=False
    )
    plt.tight_layout()
    
    # Save as PNG
    waterfall_png = Path(output_dir) / f"shap_waterfall_plot_patient{patient_index}_{timestamp}.png"
    plt.savefig(waterfall_png, dpi=300, bbox_inches='tight')
    plot_paths['waterfall_png'] = str(waterfall_png)
    print(f"  Saved: {waterfall_png}")
    
    # Save as PDF
    waterfall_pdf = Path(output_dir) / f"shap_waterfall_plot_patient{patient_index}_{timestamp}.pdf"
    plt.savefig(waterfall_pdf, bbox_inches='tight')
    plot_paths['waterfall_pdf'] = str(waterfall_pdf)
    print(f"  Saved: {waterfall_pdf}")
    
    plt.close()
    
    # Print patient information
    patient_data = X_shap[patient_index]
    print(f"\nPatient {patient_index} Feature Values:")
    for i, (name, value) in enumerate(zip(feature_names, patient_data)):
        print(f"  {name}: {value:.2f}")
    
    return plot_paths


# ============================================================================
# LIME EXPLANATIONS
# ============================================================================
def generate_lime_explanation(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
    patient_index: int = 0,
    num_features: int = None
) -> dict:
    """
    Generate LIME explanation for a specific patient.
    
    Args:
        model: Trained XGBoost model
        X_train: Training features (for background distribution)
        X_test: Test features
        feature_names: List of feature names
        patient_index: Index of patient to explain
        num_features: Number of features to show in explanation
    
    Returns:
        Dictionary with LIME explanation and explainer
    """
    print("\n" + "="*70)
    print("Generating LIME Explanation")
    print("="*70)
    
    if num_features is None:
        num_features = LIME_NUM_FEATURES
    
    # Ensure patient_index is valid
    if patient_index >= len(X_test):
        print(f"⚠️  Warning: patient_index {patient_index} out of range, using index 0")
        patient_index = 0
    
    # Create LIME explainer
    print("Creating LIME explainer...")
    explainer = LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        mode='classification',
        training_labels=None,
        discretize_continuous=True
    )
    
    # Get patient instance
    patient_instance = X_test[patient_index]
    
    # Generate explanation
    print(f"Generating LIME explanation for patient {patient_index}...")
    explanation = explainer.explain_instance(
        patient_instance,
        model.predict_proba,
        num_features=num_features,
        num_samples=LIME_NUM_SAMPLES
    )
    
    print("LIME explanation generated successfully!")
    
    return {
        'explainer': explainer,
        'explanation': explanation,
        'patient_instance': patient_instance,
        'patient_index': patient_index,
        'feature_names': feature_names
    }


def save_lime_plot(
    lime_results: dict,
    output_dir: str = PLOT_OUTPUT_DIR
) -> dict:
    """
    Generate and save LIME plot.
    
    Args:
        lime_results: Dictionary from generate_lime_explanation
        output_dir: Directory to save plot
    
    Returns:
        Dictionary with paths to saved plots
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    patient_index = lime_results['patient_index']
    
    explanation = lime_results['explanation']
    feature_names = lime_results['feature_names']
    patient_instance = lime_results['patient_instance']
    
    # Generate LIME plot
    print(f"\nGenerating LIME plot for patient {patient_index}...")
    
    # Create figure
    fig = explanation.as_pyplot_figure()
    plt.tight_layout()
    
    # Save as PNG
    lime_png = Path(output_dir) / f"lime_explanation_patient{patient_index}_{timestamp}.png"
    plt.savefig(lime_png, dpi=300, bbox_inches='tight')
    print(f"  Saved: {lime_png}")
    
    # Save as PDF
    lime_pdf = Path(output_dir) / f"lime_explanation_patient{patient_index}_{timestamp}.pdf"
    plt.savefig(lime_pdf, bbox_inches='tight')
    print(f"  Saved: {lime_pdf}")
    
    plt.close()
    
    # Print explanation details
    print(f"\nLIME Explanation for Patient {patient_index}:")
    exp_list = explanation.as_list()
    for feature, contribution in exp_list:
        print(f"  {feature}: {contribution:.4f}")
    
    print(f"\nPatient {patient_index} Feature Values:")
    for name, value in zip(feature_names, patient_instance):
        print(f"  {name}: {value:.2f}")
    
    # Get prediction
    pred_proba = explanation.predict_proba
    print(f"\nPredicted Probability (CKD): {pred_proba[1]:.4f}")
    
    return {
        'lime_png': str(lime_png),
        'lime_pdf': str(lime_pdf)
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main explainability pipeline.
    """
    parser = argparse.ArgumentParser(
        description='Generate SHAP and/or LIME explanations for XGBoost CKD model'
    )
    parser.add_argument(
        '--shap',
        action='store_true',
        help='Generate SHAP explanations'
    )
    parser.add_argument(
        '--lime',
        action='store_true',
        help='Generate LIME explanations'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='Path to model file (default: latest optimized model)'
    )
    parser.add_argument(
        '--patient-index',
        type=int,
        default=0,
        help='Index of patient for local explanations (default: 0)'
    )
    parser.add_argument(
        '--shap-samples',
        type=int,
        default=SHAP_SAMPLE_SIZE,
        help=f'Number of samples for SHAP calculation (default: {SHAP_SAMPLE_SIZE})'
    )
    
    args = parser.parse_args()
    
    # If neither flag is set, run both
    if not args.shap and not args.lime:
        args.shap = True
        args.lime = True
        print("No flags specified, running both SHAP and LIME explanations")
    
    print("="*70)
    print("Model Explainability: SHAP and LIME")
    print("="*70)
    
    try:
        # Step 1: Load model
        if args.model_path:
            model_path = Path(args.model_path)
        else:
            model_path = find_latest_model()
        
        model, metadata, feature_names = load_model_and_metadata(model_path)
        
        # Step 2: Prepare test data
        X_train, X_test, y_test, feature_names = prepare_test_data(feature_names)
        
        # Step 3: Generate SHAP explanations (if requested)
        if args.shap:
            shap_results = generate_shap_explanations(
                model,
                X_test,
                feature_names,
                patient_index=args.patient_index,
                sample_size=args.shap_samples
            )
            shap_plots = save_shap_plots(
                shap_results,
                patient_index=args.patient_index,
                output_dir=PLOT_OUTPUT_DIR
            )
            print("\n✅ SHAP explanations generated successfully!")
        
        # Step 4: Generate LIME explanation (if requested)
        if args.lime:
            lime_results = generate_lime_explanation(
                model,
                X_train,
                X_test,
                feature_names,
                patient_index=args.patient_index
            )
            lime_plots = save_lime_plot(
                lime_results,
                output_dir=PLOT_OUTPUT_DIR
            )
            print("\n✅ LIME explanation generated successfully!")
        
        # Step 5: Print summary
        print("\n" + "="*70)
        print("EXPLANATIONS COMPLETE")
        print("="*70)
        print(f"\nPlots saved to: {PLOT_OUTPUT_DIR}/")
        if args.shap:
            print(f"\nSHAP Plots:")
            print(f"  Summary Plot: {shap_plots.get('summary_png', 'N/A')}")
            print(f"  Waterfall Plot: {shap_plots.get('waterfall_png', 'N/A')}")
        if args.lime:
            print(f"\nLIME Plot:")
            print(f"  Explanation: {lime_plots.get('lime_png', 'N/A')}")
        
        print("\n📖 For interpretation guides, see the educational comments in explain_model.py")
        print("   Key concepts: Game Theory (Shapley values), Color interpretation, Local vs Global")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

