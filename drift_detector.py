"""
Data Drift Detection Script for Chronic Kidney Disease (CKD) Dataset

This script compares training and production datasets to detect data drift,
which is critical for maintaining model reliability in clinical AI applications.

Author: Data Reliability Engineer
Purpose: Monitor data quality and detect distribution shifts between training and production
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from deepchecks.tabular import Dataset
from deepchecks.tabular.checks import FeatureDrift
from deepchecks.tabular.suites import train_test_validation


# ============================================================================
# CONFIGURATION SECTION
# ============================================================================
# Modify these paths to point to your training and production CSV files
TRAINING_CSV_PATH = "data/training_dataset.csv"  # Path to your training dataset
PRODUCTION_CSV_PATH = "data/new_production_dataset.csv"  # Path to your production dataset
OUTPUT_REPORT_PATH = "reports"  # Directory where HTML reports will be saved

# Optional: Specify the target column name if your dataset has a label column
# Leave as None if you only want to check feature drift
TARGET_COLUMN = None  # e.g., "ckd_status" or "target"


# ============================================================================
# UNDERSTANDING DATA DRIFT: THE TWO MAIN TYPES
# ============================================================================
"""
DATA DRIFT occurs when the statistical properties of data change over time.
In machine learning, this means the data your model sees in production differs
from the data it was trained on. This is especially dangerous in clinical AI.

There are two primary types of data drift:

1. COVARIATE SHIFT (Feature Drift):
   - Definition: The distribution of input features P(X) changes between 
     training and production, BUT the relationship P(Y|X) remains the same.
   - Real-world example: Your CKD model was trained on data from Hospital A 
     (urban, diverse demographics), but now it's deployed at Hospital B 
     (rural, different age distribution). The features (lab values, vitals) 
     have different distributions, but the relationship between features and 
     CKD diagnosis is still valid.
   - Impact: Model performance may degrade because it's seeing feature 
     combinations it wasn't trained on, even though the underlying 
     disease patterns are the same.

2. PRIOR PROBABILITY SHIFT (Label Drift):
   - Definition: The distribution of target labels P(Y) changes, but the 
     conditional distribution P(X|Y) stays constant.
   - Real-world example: The prevalence of CKD in your production population 
     is 15% (different from training's 10%) due to:
       - Seasonal variations (e.g., more cases in winter)
       - Different screening criteria (e.g., screening high-risk patients only)
       - Population changes (e.g., aging population)
   - Impact: Your model's predictions may be systematically biased, leading 
     to over- or under-diagnosis.

WHY DETECTING DRIFT IS CRITICAL IN CLINICAL AI:
------------------------------------------------
1. PATIENT SAFETY: Silent model degradation can lead to:
   - False negatives: Missing CKD diagnoses when they exist
   - False positives: Unnecessary treatments and patient anxiety
   - Both can cause direct harm to patients

2. REGULATORY COMPLIANCE: 
   - FDA (US) and CE marking (EU) require continuous monitoring of AI models
   - Documentation of drift detection is mandatory for medical device approval
   - Failure to monitor can result in regulatory action and product recalls

3. CLINICAL TRUST:
   - Healthcare providers lose confidence in AI tools that produce 
     inconsistent or degraded results
   - Trust is hard to rebuild once lost

4. EARLY DETECTION PREVENTS CATASTROPHIC FAILURES:
   - Catching drift early allows for model retraining before patient harm occurs
   - Proactive monitoring is cheaper than reactive damage control
   - Enables graceful degradation (e.g., flagging uncertain predictions)

5. LEGAL AND ETHICAL RESPONSIBILITY:
   - Healthcare AI systems have a duty of care to patients
   - Drift detection is part of responsible AI deployment
   - Documentation of monitoring efforts is crucial for liability protection

This script specifically checks for COVARIATE SHIFT using FeatureDrift,
which compares the distribution of each feature between training and production datasets.
"""


# ============================================================================
# DATA LOADING FUNCTION
# ============================================================================
def load_datasets(train_path: str, prod_path: str, target_col: str = None):
    """
    Load training and production datasets from CSV files.
    
    Args:
        train_path: Path to training CSV file
        prod_path: Path to production CSV file
        target_col: Name of target column (optional)
    
    Returns:
        train_dataset: deepchecks Dataset object for training data
        prod_dataset: deepchecks Dataset object for production data
    """
    print(f"Loading training dataset from: {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"Training dataset shape: {train_df.shape}")
    
    print(f"Loading production dataset from: {prod_path}")
    prod_df = pd.read_csv(prod_path)
    print(f"Production dataset shape: {prod_df.shape}")
    
    # Validate that both datasets have the same columns
    if set(train_df.columns) != set(prod_df.columns):
        missing_in_prod = set(train_df.columns) - set(prod_df.columns)
        missing_in_train = set(prod_df.columns) - set(train_df.columns)
        if missing_in_prod:
            print(f"WARNING: Columns in training but not in production: {missing_in_prod}")
        if missing_in_train:
            print(f"WARNING: Columns in production but not in training: {missing_in_train}")
    
    # Create deepchecks Dataset objects
    # If target column is specified, separate features from target
    if target_col and target_col in train_df.columns:
        train_features = train_df.drop(columns=[target_col])
        train_labels = train_df[target_col]
        prod_features = prod_df.drop(columns=[target_col])
        prod_labels = prod_df[target_col] if target_col in prod_df.columns else None
        
        train_dataset = Dataset(train_features, label=train_labels, 
                               cat_features=_identify_categorical(train_features))
        prod_dataset = Dataset(prod_features, label=prod_labels,
                              cat_features=_identify_categorical(prod_features))
    else:
        # No target column - just feature drift detection
        train_dataset = Dataset(train_df, cat_features=_identify_categorical(train_df))
        prod_dataset = Dataset(prod_df, cat_features=_identify_categorical(prod_df))
    
    return train_dataset, prod_dataset


def _identify_categorical(df: pd.DataFrame, max_categories: int = 20):
    """
    Automatically identify categorical columns.
    
    Args:
        df: DataFrame to analyze
        max_categories: Maximum number of unique values to consider as categorical
    
    Returns:
        List of column names that are categorical
    """
    categorical_cols = []
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype.name == 'category':
            categorical_cols.append(col)
        elif df[col].dtype in ['int64', 'int32']:
            # Check if integer column has few unique values (likely categorical)
            unique_count = df[col].nunique()
            if unique_count <= max_categories and unique_count < len(df) * 0.1:
                categorical_cols.append(col)
    return categorical_cols


# ============================================================================
# DRIFT DETECTION FUNCTION
# ============================================================================
def detect_feature_drift(train_dataset: Dataset, prod_dataset: Dataset):
    """
    Run FeatureDrift check to detect covariate shift.
    
    This check compares the distribution of each feature between training
    and production datasets using statistical tests (e.g., Kolmogorov-Smirnov
    for continuous features, Chi-square for categorical features).
    
    Args:
        train_dataset: Training dataset (deepchecks Dataset)
        prod_dataset: Production dataset (deepchecks Dataset)
    
    Returns:
        check_result: Result object from deepchecks containing drift information
    """
    print("\n" + "="*70)
    print("Running FeatureDrift Check")
    print("="*70)
    print("This check will compare feature distributions between training and production.")
    print("For each feature, it will calculate a drift score indicating how much")
    print("the distribution has shifted. Higher scores indicate more drift.\n")
    
    # Create and run the feature drift check
    check = FeatureDrift()
    result = check.run(train_dataset, prod_dataset)
    
    return result


# ============================================================================
# REPORT GENERATION FUNCTION
# ============================================================================
def save_text_summary(check_result, output_dir: str = "reports"):
    """
    Save a simple text summary of drift scores that doesn't require external resources.
    
    Args:
        check_result: Result object from deepchecks check
        output_dir: Directory to save the report
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"drift_summary_{timestamp}.txt"
    filepath = Path(output_dir) / filename
    
    # Extract drift scores from result
    drift_data = check_result.value if hasattr(check_result, 'value') else {}
    
    # Create summary report
    report_lines = []
    report_lines.append("="*70)
    report_lines.append("CKD DATA DRIFT DETECTION SUMMARY")
    report_lines.append("="*70)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append("DRIFT SCORES BY FEATURE")
    report_lines.append("-"*70)
    report_lines.append(f"{'Feature':<20} {'Drift Score':<15} {'Method':<20} {'Status':<15}")
    report_lines.append("-"*70)
    
    # Sort by drift score (highest first)
    sorted_features = sorted(
        drift_data.items(), 
        key=lambda x: x[1].get('Drift score', 0), 
        reverse=True
    )
    
    for feature, data in sorted_features:
        drift_score = data.get('Drift score', 0)
        method = data.get('Method', 'Unknown')
        
        # Determine status
        if drift_score < 0.2:
            status = "✅ LOW"
        elif drift_score < 0.5:
            status = "⚠️ MODERATE"
        else:
            status = "🚨 HIGH"
        
        report_lines.append(f"{feature:<20} {drift_score:<15.4f} {method:<20} {status:<15}")
    
    report_lines.append("")
    report_lines.append("-"*70)
    report_lines.append("INTERPRETATION GUIDE")
    report_lines.append("-"*70)
    report_lines.append("✅ LOW (0.0 - 0.2):     Minimal drift - no action needed")
    report_lines.append("⚠️ MODERATE (0.2 - 0.5): Some drift - investigate cause")
    report_lines.append("🚨 HIGH (0.5 - 1.0):     Significant drift - consider retraining")
    report_lines.append("")
    report_lines.append("="*70)
    
    # Write to file
    with open(filepath, 'w') as f:
        f.write('\n'.join(report_lines))
    
    # Also print to console
    print("\n" + '\n'.join(report_lines))
    
    return filepath


def save_standalone_html_report(check_result, output_dir: str = "reports"):
    """
    Create a standalone HTML report that works offline without external CDN dependencies.
    
    Args:
        check_result: Result object from deepchecks check
        output_dir: Directory to save the report
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"drift_report_standalone_{timestamp}.html"
    filepath = Path(output_dir) / filename
    
    # Extract drift scores from result
    drift_data = check_result.value if hasattr(check_result, 'value') else {}
    
    # Sort by drift score (highest first)
    sorted_features = sorted(
        drift_data.items(), 
        key=lambda x: x[1].get('Drift score', 0), 
        reverse=True
    )
    
    # Create HTML content
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CKD Data Drift Detection Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-bottom: 30px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            margin-bottom: 15px;
        }}
        .summary {{
            background: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        th {{
            background: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .status-low {{
            color: #27ae60;
            font-weight: bold;
        }}
        .status-moderate {{
            color: #f39c12;
            font-weight: bold;
        }}
        .status-high {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .drift-bar {{
            background: #ecf0f1;
            height: 25px;
            border-radius: 3px;
            overflow: hidden;
            margin: 5px 0;
        }}
        .drift-fill {{
            height: 100%;
            transition: width 0.3s ease;
        }}
        .drift-low {{ background: #27ae60; }}
        .drift-moderate {{ background: #f39c12; }}
        .drift-high {{ background: #e74c3c; }}
        .legend {{
            display: flex;
            gap: 20px;
            margin: 20px 0;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 3px;
        }}
        .info-box {{
            background: #e8f4f8;
            border-left: 4px solid #3498db;
            padding: 15px;
            margin: 20px 0;
        }}
        .timestamp {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 CKD Data Drift Detection Report</h1>
        <div class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        
        <div class="summary">
            <h2>Summary</h2>
            <p><strong>Total Features Analyzed:</strong> {len(drift_data)}</p>
            <p><strong>Features with Moderate/High Drift:</strong> {sum(1 for _, d in sorted_features if d.get('Drift score', 0) >= 0.2)}</p>
        </div>
        
        <h2>Drift Scores by Feature</h2>
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color drift-low"></div>
                <span>Low (0.0 - 0.2)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color drift-moderate"></div>
                <span>Moderate (0.2 - 0.5)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color drift-high"></div>
                <span>High (0.5 - 1.0)</span>
            </div>
        </div>
        
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Drift Score</th>
                    <th>Visual</th>
                    <th>Method</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
"""
    
    for feature, data in sorted_features:
        drift_score = data.get('Drift score', 0)
        method = data.get('Method', 'Unknown')
        
        # Determine status and CSS class
        if drift_score < 0.2:
            status = "✅ LOW"
            status_class = "status-low"
            bar_class = "drift-low"
        elif drift_score < 0.5:
            status = "⚠️ MODERATE"
            status_class = "status-moderate"
            bar_class = "drift-moderate"
        else:
            status = "🚨 HIGH"
            status_class = "status-high"
            bar_class = "drift-high"
        
        # Add row to table
        html_content += f"""
                <tr>
                    <td><strong>{feature}</strong></td>
                    <td>{drift_score:.4f}</td>
                    <td>
                        <div class="drift-bar">
                            <div class="drift-fill {bar_class}" style="width: {drift_score * 100}%"></div>
                        </div>
                    </td>
                    <td>{method}</td>
                    <td class="{status_class}">{status}</td>
                </tr>
"""
    
    html_content += """
            </tbody>
        </table>
        
        <div class="info-box">
            <h2>📊 Interpretation Guide</h2>
            <ul style="margin-left: 20px; margin-top: 10px;">
                <li><strong>✅ LOW (0.0 - 0.2):</strong> Minimal drift detected - feature distribution is stable. No action needed, continue monitoring.</li>
                <li><strong>⚠️ MODERATE (0.2 - 0.5):</strong> Some distribution shift detected. Investigate the cause and monitor closely.</li>
                <li><strong>🚨 HIGH (0.5 - 1.0):</strong> Significant drift detected. URGENT - Investigate immediately and consider retraining your model.</li>
            </ul>
        </div>
        
        <div class="info-box">
            <h2>📋 Next Steps</h2>
            <ol style="margin-left: 20px; margin-top: 10px;">
                <li>Review the drift scores above to identify which features have shifted</li>
                <li>Investigate the root cause of any significant drift (data collection changes, population shifts, etc.)</li>
                <li>Consider retraining your model if drift is substantial (> 0.5)</li>
                <li>Document findings for regulatory compliance (FDA, CE marking)</li>
            </ol>
        </div>
        
        <div style="margin-top: 40px; padding-top: 20px; border-top: 2px solid #ecf0f1; color: #7f8c8d; font-size: 0.9em;">
            <p><strong>Report Type:</strong> Feature Drift Detection (Covariate Shift)</p>
            <p><strong>Clinical Context:</strong> This report compares training and production datasets for Chronic Kidney Disease (CKD) prediction models.</p>
            <p><strong>Safety Note:</strong> Detecting drift early is critical for maintaining model reliability and patient safety in clinical AI applications.</p>
        </div>
    </div>
</body>
</html>
"""
    
    # Write HTML file
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✓ Standalone HTML report saved successfully!")
    print(f"  Location: {filepath}")
    print(f"  This report works offline - no external dependencies required!")
    
    return filepath


def save_html_report(check_result, output_dir: str = "reports"):
    """
    Save the drift detection results as an HTML report (deepchecks version with CDN).
    
    Args:
        check_result: Result object from deepchecks check
        output_dir: Directory to save the report
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"drift_report_{timestamp}.html"
    filepath = Path(output_dir) / filename
    
    print(f"\nSaving deepchecks HTML report to: {filepath}")
    
    # Save the report
    check_result.save_as_html(str(filepath))
    
    print(f"✓ Deepchecks HTML report saved successfully!")
    print(f"  Note: This report requires internet connection for CDN resources")
    
    return filepath


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main execution function that orchestrates the drift detection process.
    """
    print("="*70)
    print("CKD Data Drift Detection Script")
    print("="*70)
    print("\nThis script will:")
    print("  1. Load training and production datasets")
    print("  2. Run feature drift detection checks")
    print("  3. Generate an HTML report with results")
    print("\n" + "="*70 + "\n")
    
    try:
        # Step 1: Load datasets
        train_dataset, prod_dataset = load_datasets(
            TRAINING_CSV_PATH, 
            PRODUCTION_CSV_PATH,
            TARGET_COLUMN
        )
        
        # Step 2: Run drift detection
        drift_result = detect_feature_drift(train_dataset, prod_dataset)
        
        # Step 3: Save text summary (always works, no external dependencies)
        summary_path = save_text_summary(drift_result, OUTPUT_REPORT_PATH)
        
        # Step 4: Save standalone HTML report (works offline, no external dependencies)
        standalone_html_path = save_standalone_html_report(drift_result, OUTPUT_REPORT_PATH)
        
        # Step 5: Save deepchecks HTML report (may require internet for CDN resources)
        try:
            report_path = save_html_report(drift_result, OUTPUT_REPORT_PATH)
        except Exception as e:
            print(f"\n⚠️ WARNING: Could not generate deepchecks HTML report: {e}")
            report_path = None
        
        # Step 6: Print summary
        print("\n" + "="*70)
        print("DRIFT DETECTION COMPLETE")
        print("="*70)
        print(f"\nText Summary: {summary_path}")
        print(f"Standalone HTML Report: {standalone_html_path}")
        print("  ✅ This report works offline - open it directly in any browser!")
        if report_path:
            print(f"\nDeepchecks HTML Report: {report_path}")
            print("  ⚠️  This report requires internet connection for CDN resources")
            print("\n  📌 TO VIEW THE DEEPCHECKS REPORT:")
            print("     1. Make sure HTTP server is running:")
            print("        python3 -m http.server 8000 --directory reports")
            print("     2. Open in browser:")
            print(f"        http://localhost:8000/{report_path.name}")
            print("     3. DO NOT use file:// URL - it won't work!")
            print("     4. If it still doesn't work, check browser console (F12) for errors")
        print("\nNext steps:")
        print("  1. Review the drift scores in the summary above")
        print("  2. Investigate the root cause of any significant drift")
        print("  3. Consider retraining your model if drift is substantial")
        print("  4. Document findings for regulatory compliance")
        print("\n" + "="*70)
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: File not found - {e}")
        print("\nPlease ensure:")
        print(f"  - Training CSV exists at: {TRAINING_CSV_PATH}")
        print(f"  - Production CSV exists at: {PRODUCTION_CSV_PATH}")
        print("\nYou can modify the paths in the CONFIGURATION SECTION at the top of this script.")
        
    except Exception as e:
        print(f"\n❌ ERROR: An unexpected error occurred - {e}")
        print("\nPlease check:")
        print("  - CSV files are properly formatted")
        print("  - Required columns are present")
        print("  - deepchecks library is installed (pip install -r requirements.txt)")
        raise


if __name__ == "__main__":
    main()

