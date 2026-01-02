"""
XGBoost Classifier Training Script for Chronic Kidney Disease (CKD) Prediction

This script trains an XGBoost classifier to predict CKD from clinical lab values.
It handles class imbalance using SMOTE and provides comprehensive evaluation metrics.

Author: Senior Data Scientist
Purpose: Train a production-ready CKD prediction model with proper handling of imbalanced data
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
TRAINING_DATA_PATH = "data/training_dataset.csv"
MODEL_OUTPUT_DIR = "models"
REPORT_OUTPUT_DIR = "reports"

# Clinical thresholds for CKD diagnosis
CREATININE_THRESHOLD_MALE = 1.2  # mg/dL (normal: 0.6-1.2 for males)
CREATININE_THRESHOLD_FEMALE = 1.0  # mg/dL (normal: 0.5-1.0 for females)
EGFR_THRESHOLD = 60  # mL/min/1.73m² (CKD stage 3+ if < 60)
UREA_THRESHOLD = 7.0  # mmol/L (elevated if > 7.0)

# SMOTE parameters
# 'auto' will automatically balance to the minority class
# Alternatively, use a float (0.0-1.0) to specify target ratio
SMOTE_SAMPLING_STRATEGY = 'auto'  # Automatically balance to minority class
SMOTE_K_NEIGHBORS = 5  # Number of nearest neighbors for SMOTE

# Train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# XGBoost parameters
XGB_PARAMS = {
    'learning_rate': 0.1,
    'max_depth': 6,
    'n_estimators': 100,
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'random_state': RANDOM_STATE
}


# ============================================================================
# EDUCATIONAL CONTENT: WHY ACCURACY IS DANGEROUS IN MEDICINE
# ============================================================================
"""
THE ACCURACY PARADOX IN MEDICAL MACHINE LEARNING
================================================

Accuracy is a misleading metric when dealing with imbalanced medical datasets.
Here's why:

EXAMPLE: The "Always Predict Healthy" Model
-------------------------------------------
Imagine a dataset with:
- 95% healthy patients (class 0)
- 5% CKD patients (class 1)

A naive model that ALWAYS predicts "healthy" would achieve:
- Accuracy = 95% (correctly predicts 95% of cases)

But this model is USELESS because:
- Recall (Sensitivity) = 0% (misses ALL sick patients)
- Precision for class 1 = 0% (never predicts CKD)
- The model fails at its primary purpose: detecting disease

WHY THIS MATTERS IN MEDICINE:
------------------------------
1. **False Negatives are Catastrophic**:
   - Missing a CKD diagnosis = Delayed treatment
   - Delayed treatment = Disease progression
   - Disease progression = Kidney failure, dialysis, death
   - ONE missed diagnosis can cost a life

2. **Class Imbalance is the Norm**:
   - Most patients are healthy (majority class)
   - Sick patients are rare (minority class)
   - This is true for most medical conditions
   - Models naturally favor the majority class

3. **Accuracy Hides the Problem**:
   - High accuracy can mask poor performance on the critical class
   - A 95% accurate model can miss 100% of sick patients
   - This is why we use Precision, Recall, and F1-Score instead

THE SOLUTION: Use Proper Metrics
----------------------------------
Instead of accuracy, we evaluate using:
- **Precision**: Of all patients we predict as CKD, how many actually have CKD?
- **Recall (Sensitivity)**: Of all actual CKD patients, how many did we catch?
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Shows TP, TN, FP, FN explicitly

For medical screening, we typically prioritize RECALL (catching all cases)
over PRECISION (avoiding false alarms).
"""


# ============================================================================
# EDUCATIONAL CONTENT: HOW SMOTE WORKS
# ============================================================================
"""
SYNTHETIC MINORITY OVERSAMPLING TECHNIQUE (SMOTE)
===================================================

THE PROBLEM: Class Imbalance
-----------------------------
In medical datasets, healthy patients (majority class) often outnumber
sick patients (minority class) by 10:1 or more. This causes:
- Models to favor the majority class
- Poor performance on the critical minority class
- High accuracy but low recall for disease detection

THE SOLUTION: SMOTE
-------------------
SMOTE creates synthetic samples of the minority class by interpolating
between existing minority samples. This balances the dataset without
simply duplicating data.

HOW SMOTE WORKS (Step-by-Step):
--------------------------------
1. **Identify Minority Samples**: Find all samples in the minority class
2. **Find k Nearest Neighbors**: For each minority sample, find k nearest
   neighbors (also in minority class) using Euclidean distance
3. **Random Selection**: Randomly select one of the k neighbors
4. **Synthetic Generation**: Create a new sample along the line segment
   between the original sample and the selected neighbor:
   
   new_sample = original + random(0,1) × (neighbor - original)
   
   This ensures the synthetic sample is "between" the two real samples
   in feature space, maintaining realistic data distribution
5. **Repeat**: Continue until desired class balance is achieved

WHY SMOTE WORKS:
----------------
- **Better Decision Boundaries**: Model learns more nuanced boundaries
  for the minority class
- **No Overfitting from Duplication**: Synthetic samples add variety,
  not just copies
- **Maintains Data Distribution**: Synthetic samples follow the same
  distribution as real minority samples
- **Improves Generalization**: Model learns patterns, not memorization

IMPORTANT: Apply SMOTE ONLY to Training Data
---------------------------------------------
- SMOTE is applied AFTER train/test split
- Only the training set is oversampled
- Test set remains original (unbalanced) to reflect real-world conditions
- This prevents data leakage and gives realistic performance estimates
"""


# ============================================================================
# EDUCATIONAL CONTENT: PRECISION vs RECALL TRADE-OFF
# ============================================================================
"""
PRECISION vs RECALL TRADE-OFF IN CLINICAL CONTEXT
=================================================

In medical machine learning, we face a fundamental trade-off between
Precision and Recall. Understanding this trade-off is critical for
clinical decision-making.

PRECISION (Positive Predictive Value)
--------------------------------------
Definition: Of all patients we predict as having CKD, how many actually have CKD?

Formula: Precision = TP / (TP + FP)

Clinical Meaning:
- High Precision = Few false positives
- When we say "CKD", we're usually right
- Low false alarm rate

Clinical Costs of Low Precision (High False Positives):
- Unnecessary patient anxiety
- Unnecessary follow-up tests (cost, time, discomfort)
- Unnecessary treatments (side effects, cost)
- Loss of patient trust in the system
- Wasted healthcare resources

RECALL (Sensitivity)
---------------------
Definition: Of all actual CKD patients, how many did we correctly identify?

Formula: Recall = TP / (TP + FN)

Clinical Meaning:
- High Recall = Few false negatives
- We catch most of the actual CKD cases
- Low missed diagnosis rate

Clinical Costs of Low Recall (High False Negatives):
- Missed diagnosis = Delayed treatment
- Delayed treatment = Disease progression
- Disease progression = Kidney failure, dialysis, death
- Legal liability (malpractice)
- Patient harm (potentially fatal)

THE TRADE-OFF
-------------
You cannot maximize both Precision and Recall simultaneously:
- To increase Recall: Lower the classification threshold (flag more cases)
  → More true positives, but also more false positives
  → Higher Recall, Lower Precision
  
- To increase Precision: Raise the classification threshold (flag fewer cases)
  → Fewer false positives, but also more false negatives
  → Higher Precision, Lower Recall

CLINICAL DECISION FRAMEWORK
---------------------------
The optimal balance depends on the clinical scenario:

1. **SCREENING SCENARIO** (Prioritize Recall):
   - Goal: Catch ALL possible cases
   - Accept: Some false alarms
   - Example: Initial CKD screening in primary care
   - Strategy: Lower threshold, flag suspicious cases for further testing
   - Rationale: Better to over-test than miss a diagnosis

2. **CONFIRMATION SCENARIO** (Prioritize Precision):
   - Goal: Only treat when very certain
   - Accept: Missing some cases (they'll be caught in follow-up)
   - Example: Deciding on aggressive treatment
   - Strategy: Higher threshold, only treat high-confidence cases
   - Rationale: Avoid unnecessary treatment side effects

3. **CKD CONTEXT** (Typically Prioritize Recall):
   - CKD is progressive and treatable if caught early
   - Missing early-stage CKD allows disease progression
   - False positives can be resolved with follow-up tests (creatinine, eGFR)
   - Better to flag suspicious cases for nephrologist review
   - Recommended: Recall > 0.85, Precision > 0.70

BALANCING ACT
-------------
In practice, we aim for:
- High Recall (≥0.85): Catch most CKD cases
- Reasonable Precision (≥0.70): Minimize false alarms
- F1-Score: Harmonic mean of Precision and Recall
- F1-Score > 0.75: Good balance for medical screening

The confusion matrix helps visualize this trade-off:
- True Positives (TP): Correctly identified CKD patients
- True Negatives (TN): Correctly identified healthy patients
- False Positives (FP): Healthy patients flagged as CKD (unnecessary alarm)
- False Negatives (FN): CKD patients missed (dangerous!)
"""


# ============================================================================
# DATA LOADING AND PREPARATION
# ============================================================================
def load_and_prepare_data(data_path: str) -> pd.DataFrame:
    """
    Load training data from CSV file.
    
    Args:
        data_path: Path to training CSV file
    
    Returns:
        DataFrame with features
    
    Raises:
        FileNotFoundError: If data file doesn't exist
    """
    print(f"Loading training data from: {data_path}")
    
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Training data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples with {len(df.columns)} features")
    print(f"Features: {list(df.columns)}")
    
    return df


def calculate_egfr(creatinine: float, age: int, is_female: bool = False) -> float:
    """
    Calculate estimated Glomerular Filtration Rate (eGFR) using simplified CKD-EPI formula.
    
    This is a simplified version for demonstration. In production, use the full
    CKD-EPI equation with race and other factors.
    
    Args:
        creatinine: Serum creatinine in mg/dL
        age: Patient age in years
        is_female: Whether patient is female (affects calculation)
    
    Returns:
        eGFR in mL/min/1.73m²
    """
    # Simplified CKD-EPI formula (for demonstration)
    # Full formula would include race, gender coefficients, etc.
    if is_female:
        # Simplified: females typically have lower eGFR
        k = 0.7
        alpha = -0.329
    else:
        k = 0.9
        alpha = -0.411
    
    # Prevent division by zero
    if creatinine <= 0:
        return 200.0  # Very high eGFR (normal kidney function)
    
    # Simplified eGFR calculation
    egfr = 175 * (creatinine ** alpha) * ((age / 100) ** -0.203) * k
    
    return max(egfr, 0)  # Ensure non-negative


def generate_ckd_labels(df: pd.DataFrame) -> pd.Series:
    """
    Generate binary CKD labels based on clinical thresholds.
    
    Labeling criteria:
    1. Primary: Elevated creatinine (gender-specific) OR eGFR < 60
    2. Supporting: Elevated urea (>7.0) combined with abnormal electrolytes
    
    Args:
        df: DataFrame with clinical features
    
    Returns:
        Series of binary labels (0 = No CKD, 1 = CKD)
    """
    print("\nGenerating CKD labels based on clinical thresholds...")
    
    # Initialize labels as all negative (0)
    labels = pd.Series(0, index=df.index, dtype=int)
    
    # For simplicity, we'll assume gender distribution (50/50)
    # In production, you would have a gender column
    # Here we use creatinine threshold that works for both genders
    # (using the more conservative male threshold)
    
    # Primary criteria: Elevated creatinine
    # Using 1.2 mg/dL as threshold (works for both, slightly conservative for females)
    elevated_creatinine = df['creatinine'] > CREATININE_THRESHOLD_MALE
    
    # Calculate eGFR (simplified, assuming 50/50 gender distribution)
    # In production, use actual gender data
    egfr_values = df.apply(
        lambda row: calculate_egfr(row['creatinine'], row['age'], is_female=False),
        axis=1
    )
    low_egfr = egfr_values < EGFR_THRESHOLD
    
    # Supporting criteria: Elevated urea with abnormal electrolytes
    elevated_urea = df['urea'] > UREA_THRESHOLD
    # Abnormal electrolytes: sodium, potassium, or bicarbonate outside normal ranges
    abnormal_sodium = (df['sodium'] < 135) | (df['sodium'] > 145)
    abnormal_potassium = (df['potassium'] < 3.5) | (df['potassium'] > 5.0)
    abnormal_bicarbonate = (df['bicarbonate'] < 22) | (df['bicarbonate'] > 26)
    abnormal_electrolytes = abnormal_sodium | abnormal_potassium | abnormal_bicarbonate
    
    # Label as CKD if:
    # 1. Elevated creatinine OR low eGFR (primary criteria)
    # 2. OR elevated urea with abnormal electrolytes (supporting criteria)
    ckd_primary = elevated_creatinine | low_egfr
    ckd_supporting = elevated_urea & abnormal_electrolytes
    
    labels[ckd_primary | ckd_supporting] = 1
    
    # Print label distribution
    n_ckd = labels.sum()
    n_healthy = len(labels) - n_ckd
    ckd_percentage = (n_ckd / len(labels)) * 100
    
    print(f"Label distribution:")
    print(f"  Healthy (0): {n_healthy} ({100 - ckd_percentage:.1f}%)")
    print(f"  CKD (1): {n_ckd} ({ckd_percentage:.1f}%)")
    print(f"  Class imbalance ratio: {n_healthy / n_ckd:.2f}:1" if n_ckd > 0 else "  Warning: No CKD cases found!")
    
    if n_ckd == 0:
        raise ValueError("No CKD cases generated! Check clinical thresholds.")
    if n_ckd == len(labels):
        raise ValueError("All cases labeled as CKD! Check clinical thresholds.")
    
    return labels


# ============================================================================
# SMOTE OVERSAMPLING
# ============================================================================
def apply_smote(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    """
    Apply SMOTE to balance training data.
    
    Args:
        X_train: Training features
        y_train: Training labels
    
    Returns:
        Tuple of (X_train_resampled, y_train_resampled)
    """
    print("\nApplying SMOTE to balance training data...")
    
    # Check class distribution before SMOTE
    unique, counts = np.unique(y_train, return_counts=True)
    class_dist_before = dict(zip(unique, counts))
    print(f"Class distribution BEFORE SMOTE:")
    for cls, count in class_dist_before.items():
        print(f"  Class {cls}: {count} samples")
    
    # Initialize SMOTE
    smote = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=RANDOM_STATE
    )
    
    # Apply SMOTE
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    # Check class distribution after SMOTE
    unique, counts = np.unique(y_train_resampled, return_counts=True)
    class_dist_after = dict(zip(unique, counts))
    print(f"Class distribution AFTER SMOTE:")
    for cls, count in class_dist_after.items():
        print(f"  Class {cls}: {count} samples")
    
    print(f"SMOTE created {len(X_train_resampled) - len(X_train)} synthetic samples")
    
    return X_train_resampled, y_train_resampled


# ============================================================================
# MODEL TRAINING
# ============================================================================
def train_xgboost_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> XGBClassifier:
    """
    Train XGBoost classifier on SMOTE-balanced training data.
    
    Args:
        X_train: Training features (after SMOTE)
        y_train: Training labels (after SMOTE)
        X_test: Test features (original, unbalanced)
        y_test: Test labels (original, unbalanced)
    
    Returns:
        Trained XGBClassifier
    """
    print("\nTraining XGBoost classifier...")
    print(f"Training set size: {len(X_train)} samples")
    print(f"Test set size: {len(X_test)} samples")
    print(f"Number of features: {X_train.shape[1]}")
    
    # Initialize XGBoost classifier
    model = XGBClassifier(**XGB_PARAMS)
    
    # Train model
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    print("Model training completed!")
    
    return model


# ============================================================================
# MODEL EVALUATION
# ============================================================================
def evaluate_model(
    model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list
) -> dict:
    """
    Evaluate model performance and generate classification report.
    
    Args:
        model: Trained XGBClassifier
        X_test: Test features
        y_test: Test labels
        feature_names: List of feature names
    
    Returns:
        Dictionary with evaluation metrics
    """
    print("\nEvaluating model performance...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of class 1
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=['Healthy', 'CKD'],
        output_dict=True
    )
    
    # Print results
    print("\n" + "="*70)
    print("MODEL EVALUATION RESULTS")
    print("="*70)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\n⚠️  REMINDER: Accuracy can be misleading in imbalanced datasets!")
    print("   Focus on Precision, Recall, and F1-Score instead.\n")
    
    print("Confusion Matrix:")
    print(f"                Predicted")
    print(f"              Healthy  CKD")
    print(f"Actual Healthy   {tn:4d}   {fp:4d}")
    print(f"        CKD      {fn:4d}   {tp:4d}")
    print(f"\nTP (True Positives):  {tp:4d} - Correctly identified CKD patients")
    print(f"TN (True Negatives):  {tn:4d} - Correctly identified healthy patients")
    print(f"FP (False Positives): {fp:4d} - Healthy patients flagged as CKD")
    print(f"FN (False Negatives): {fn:4d} - CKD patients missed (DANGEROUS!)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Healthy', 'CKD']))
    
    # Feature importance
    feature_importance = model.feature_importances_
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop Feature Importance:")
    print(importance_df.head(10).to_string(index=False))
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'feature_importance': importance_df.to_dict('records'),
        'predictions': y_pred.tolist(),
        'probabilities': y_pred_proba.tolist()
    }


# ============================================================================
# MODEL PERSISTENCE
# ============================================================================
def save_model(
    model: XGBClassifier,
    feature_names: list,
    evaluation_results: dict,
    output_dir: str
) -> tuple:
    """
    Save trained model and metadata.
    
    Args:
        model: Trained XGBClassifier
        feature_names: List of feature names
        evaluation_results: Dictionary with evaluation metrics
        output_dir: Directory to save model files
    
    Returns:
        Tuple of (model_path, metadata_path)
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model
    model_path = Path(output_dir) / f"ckd_xgboost_model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Create metadata
    metadata = {
        'model_type': 'XGBoost Classifier',
        'version': '1.0.0',
        'training_date': datetime.now().isoformat(),
        'feature_names': feature_names,
        'clinical_thresholds': {
            'creatinine_threshold_male': CREATININE_THRESHOLD_MALE,
            'creatinine_threshold_female': CREATININE_THRESHOLD_FEMALE,
            'egfr_threshold': EGFR_THRESHOLD,
            'urea_threshold': UREA_THRESHOLD
        },
        'model_parameters': XGB_PARAMS,
        'smote_parameters': {
            'sampling_strategy': SMOTE_SAMPLING_STRATEGY,
            'k_neighbors': SMOTE_K_NEIGHBORS
        },
        'evaluation_metrics': {
            'accuracy': evaluation_results['accuracy'],
            'confusion_matrix': evaluation_results['confusion_matrix'],
            'classification_report': evaluation_results['classification_report']
        },
        'feature_importance': evaluation_results['feature_importance']
    }
    
    # Save metadata
    metadata_path = Path(output_dir) / f"ckd_xgboost_model_metadata_{timestamp}.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")
    
    return str(model_path), str(metadata_path)


def save_classification_report(
    evaluation_results: dict,
    output_dir: str
) -> str:
    """
    Save detailed classification report to text file.
    
    Args:
        evaluation_results: Dictionary with evaluation metrics
        output_dir: Directory to save report
    
    Returns:
        Path to saved report file
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(output_dir) / f"classification_report_{timestamp}.txt"
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("CKD XGBoost Classifier - Classification Report\n")
        f.write("="*70 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("EVALUATION METRICS\n")
        f.write("-"*70 + "\n")
        f.write(f"Accuracy: {evaluation_results['accuracy']:.4f}\n\n")
        f.write("⚠️  REMINDER: Accuracy can be misleading in imbalanced datasets!\n")
        f.write("   Focus on Precision, Recall, and F1-Score instead.\n\n")
        
        f.write("CONFUSION MATRIX\n")
        f.write("-"*70 + "\n")
        cm = evaluation_results['confusion_matrix']
        tn, fp, fn, tp = np.array(cm).ravel()
        f.write(f"                Predicted\n")
        f.write(f"              Healthy  CKD\n")
        f.write(f"Actual Healthy   {tn:4d}   {fp:4d}\n")
        f.write(f"        CKD      {fn:4d}   {tp:4d}\n\n")
        f.write(f"TP (True Positives):  {tp:4d} - Correctly identified CKD patients\n")
        f.write(f"TN (True Negatives):  {tn:4d} - Correctly identified healthy patients\n")
        f.write(f"FP (False Positives): {fp:4d} - Healthy patients flagged as CKD\n")
        f.write(f"FN (False Negatives): {fn:4d} - CKD patients missed (DANGEROUS!)\n\n")
        
        f.write("CLASSIFICATION REPORT\n")
        f.write("-"*70 + "\n")
        report = evaluation_results['classification_report']
        f.write(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<12}\n")
        f.write("-"*70 + "\n")
        for class_name in ['Healthy', 'CKD']:
            if class_name in report:
                metrics = report[class_name]
                f.write(f"{class_name:<15} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                       f"{metrics['f1-score']:<12.4f} {int(metrics['support']):<12}\n")
        f.write("-"*70 + "\n")
        f.write(f"{'accuracy':<15} {'':<12} {'':<12} {report['accuracy']:<12.4f} {report['macro avg']['support']:<12.0f}\n")
        f.write(f"{'macro avg':<15} {report['macro avg']['precision']:<12.4f} {report['macro avg']['recall']:<12.4f} "
               f"{report['macro avg']['f1-score']:<12.4f} {report['macro avg']['support']:<12.0f}\n")
        f.write(f"{'weighted avg':<15} {report['weighted avg']['precision']:<12.4f} {report['weighted avg']['recall']:<12.4f} "
               f"{report['weighted avg']['f1-score']:<12.4f} {report['weighted avg']['support']:<12.0f}\n\n")
        
        f.write("FEATURE IMPORTANCE\n")
        f.write("-"*70 + "\n")
        for feat in evaluation_results['feature_importance'][:10]:
            f.write(f"{feat['feature']:<20} {feat['importance']:.4f}\n")
    
    print(f"Classification report saved to: {report_path}")
    return str(report_path)


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main training pipeline.
    """
    print("="*70)
    print("CKD XGBoost Classifier Training")
    print("="*70)
    
    try:
        # Step 1: Load data
        df = load_and_prepare_data(TRAINING_DATA_PATH)
        
        # Step 2: Generate labels
        labels = generate_ckd_labels(df)
        
        # Step 3: Prepare features and labels
        feature_names = list(df.columns)
        X = df.values
        y = labels.values
        
        # Step 4: Train/test split
        print(f"\nSplitting data (test size: {TEST_SIZE*100}%)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y  # Maintain class distribution in split
        )
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Step 5: Apply SMOTE to training data only
        X_train_resampled, y_train_resampled = apply_smote(X_train, y_train)
        
        # Step 6: Train model
        model = train_xgboost_classifier(
            X_train_resampled,
            y_train_resampled,
            X_test,
            y_test
        )
        
        # Step 7: Evaluate model
        evaluation_results = evaluate_model(
            model,
            X_test,
            y_test,
            feature_names
        )
        
        # Step 8: Save model and metadata
        model_path, metadata_path = save_model(
            model,
            feature_names,
            evaluation_results,
            MODEL_OUTPUT_DIR
        )
        
        # Step 9: Save classification report
        report_path = save_classification_report(
            evaluation_results,
            REPORT_OUTPUT_DIR
        )
        
        print("\n" + "="*70)
        print("Training pipeline completed successfully!")
        print("="*70)
        print(f"\nModel saved: {model_path}")
        print(f"Metadata saved: {metadata_path}")
        print(f"Report saved: {report_path}")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please ensure the training data file exists.")
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        print("Please check the clinical thresholds or data quality.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

