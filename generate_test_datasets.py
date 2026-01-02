"""
Generate Synthetic CKD Datasets for Testing Drift Detection

This script creates two CSV files:
1. training_dataset.csv - Baseline training data
2. new_production_dataset.csv - Production data with intentional drift

The production dataset will have some features with shifted distributions
to demonstrate drift detection capabilities.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
N_TRAINING_SAMPLES = 1000
N_PRODUCTION_SAMPLES = 500
OUTPUT_DIR = "data"


def generate_ckd_dataset(n_samples: int, drift_factor: float = 0.0, dataset_type: str = "training"):
    """
    Generate synthetic CKD dataset with realistic clinical features.
    
    Args:
        n_samples: Number of samples to generate
        drift_factor: Amount of drift to introduce (0.0 = no drift, 1.0 = maximum drift)
        dataset_type: "training" or "production"
    
    Returns:
        DataFrame with CKD features
    """
    print(f"Generating {dataset_type} dataset with {n_samples} samples...")
    
    # Base distributions for training data
    if dataset_type == "training":
        # Training data characteristics - only essential CKD features
        age_mean, age_std = 55, 15
        sodium_mean, sodium_std = 140, 5
        potassium_mean, potassium_std = 4.2, 0.6
        chloride_mean, chloride_std = 102, 4
        bicarbonate_mean, bicarbonate_std = 24, 3
        urea_mean, urea_std = 5.5, 2.0  # BUN in mmol/L
        creatinine_mean, creatinine_std = 1.2, 0.5
        
    else:  # production with drift
        # Introduce drift: shift means and change distributions
        age_mean, age_std = 60 + drift_factor * 5, 15 + drift_factor * 2  # Older population
        sodium_mean, sodium_std = 138 - drift_factor * 3, 5 + drift_factor * 1  # Lower sodium (drift)
        potassium_mean, potassium_std = 4.4 + drift_factor * 0.3, 0.6 + drift_factor * 0.2  # Higher potassium
        chloride_mean, chloride_std = 100 - drift_factor * 2, 4 + drift_factor * 0.5  # Lower chloride
        bicarbonate_mean, bicarbonate_std = 22 - drift_factor * 2, 3 + drift_factor * 0.5  # Lower bicarbonate (acidosis)
        urea_mean, urea_std = 6.5 + drift_factor * 2.0, 2.0 + drift_factor * 0.5  # Higher urea (kidney dysfunction)
        creatinine_mean, creatinine_std = 1.3 + drift_factor * 0.3, 0.5 + drift_factor * 0.2  # Higher creatinine
    
    # Generate continuous features - only essential CKD features
    data = {
        'age': np.random.normal(age_mean, age_std, n_samples).clip(18, 90),
        'sodium': np.random.normal(sodium_mean, sodium_std, n_samples).clip(130, 150),
        'potassium': np.random.normal(potassium_mean, potassium_std, n_samples).clip(3.0, 6.0),
        'chloride': np.random.normal(chloride_mean, chloride_std, n_samples).clip(95, 110),
        'bicarbonate': np.random.normal(bicarbonate_mean, bicarbonate_std, n_samples).clip(15, 32),
        'urea': np.random.normal(urea_mean, urea_std, n_samples).clip(2.0, 15.0),
        'creatinine': np.random.normal(creatinine_mean, creatinine_std, n_samples).clip(0.5, 5.0),
    }
    
    # Round numerical values for realism
    data['age'] = data['age'].round(0).astype(int)  # Age as integer
    data['sodium'] = data['sodium'].round(1)
    data['potassium'] = data['potassium'].round(2)
    data['chloride'] = data['chloride'].round(1)
    data['bicarbonate'] = data['bicarbonate'].round(1)
    data['urea'] = data['urea'].round(2)
    data['creatinine'] = data['creatinine'].round(2)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Reorder columns for better readability
    column_order = [
        'age', 'sodium', 'potassium', 'chloride', 
        'bicarbonate', 'urea', 'creatinine'
    ]
    df = df[column_order]
    
    return df


def main():
    """Generate training and production datasets."""
    print("="*70)
    print("CKD Test Dataset Generator")
    print("="*70)
    print("\nThis script will generate:")
    print("  1. training_dataset.csv - Baseline training data")
    print("  2. new_production_dataset.csv - Production data with intentional drift")
    print("\nThe production dataset will have shifted distributions to")
    print("demonstrate drift detection capabilities.\n")
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # Generate training dataset (no drift)
    print("\n" + "-"*70)
    train_df = generate_ckd_dataset(N_TRAINING_SAMPLES, drift_factor=0.0, dataset_type="training")
    train_path = Path(OUTPUT_DIR) / "training_dataset.csv"
    train_df.to_csv(train_path, index=False)
    print(f"✓ Training dataset saved to: {train_path}")
    print(f"  Shape: {train_df.shape}")
    print(f"  Columns: {list(train_df.columns)}")
    
    # Generate production dataset (with drift)
    print("\n" + "-"*70)
    # Use moderate drift factor (0.6) to create noticeable but realistic drift
    prod_df = generate_ckd_dataset(N_PRODUCTION_SAMPLES, drift_factor=0.6, dataset_type="production")
    prod_path = Path(OUTPUT_DIR) / "new_production_dataset.csv"
    prod_df.to_csv(prod_path, index=False)
    print(f"✓ Production dataset saved to: {prod_path}")
    print(f"  Shape: {prod_df.shape}")
    print(f"  Columns: {list(prod_df.columns)}")
    
    # Print summary statistics to show drift
    print("\n" + "="*70)
    print("DRIFT SUMMARY - Comparing Training vs Production")
    print("="*70)
    
    print("\nFeature Statistics:")
    print(f"{'Feature':<15} {'Training Mean':<15} {'Production Mean':<15} {'Drift':<10}")
    print("-"*60)
    
    for feature in ['age', 'sodium', 'potassium', 'chloride', 'bicarbonate', 'urea', 'creatinine']:
        if feature in train_df.columns:
            train_mean = train_df[feature].mean()
            prod_mean = prod_df[feature].mean()
            drift_pct = ((prod_mean - train_mean) / train_mean) * 100
            print(f"{feature:<15} {train_mean:<15.2f} {prod_mean:<15.2f} {drift_pct:>6.1f}%")
    
    print("\n" + "="*70)
    print("DATASET GENERATION COMPLETE")
    print("="*70)
    print(f"\nFiles created:")
    print(f"  - {train_path}")
    print(f"  - {prod_path}")
    print(f"\nNext steps:")
    print(f"  1. Update paths in drift_detector.py if needed")
    print(f"  2. Run: python drift_detector.py")
    print(f"  3. Review the generated HTML report")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()

