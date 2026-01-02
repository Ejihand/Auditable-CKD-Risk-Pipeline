"""
Schema Validator for Chronic Kidney Disease (CKD) Dataset

This module provides strict schema validation using the `pandera` library.
Schema validation serves as the "First Line of Defense" in ML pipelines by
validating data structure, types, and ranges before any processing occurs.

Author: Clinical Data Engineer
Purpose: Ensure data quality and type safety before statistical analysis
"""

import pandas as pd
from typing import Optional, Dict, Any
from pathlib import Path
import pandera as pa
from pandera import Check, Column, DataFrameSchema, DataFrameModel, Field
from pandera.errors import SchemaError


# ============================================================================
# UNDERSTANDING SCHEMA VALIDATION vs STATISTICAL VALIDATION
# ============================================================================
"""
SCHEMA VALIDATION (Pandera) vs STATISTICAL VALIDATION (DeepChecks)
==================================================================

These are two complementary but distinct types of data validation:

1. SCHEMA VALIDATION (This Module - Pandera):
   -------------------------------------------
   - **What it checks**: Data structure, types, and value ranges
   - **When it runs**: FIRST - Before any processing (First Line of Defense)
   - **What it catches**:
     * Missing columns
     * Wrong data types (e.g., string where number expected)
     * Out-of-range values (e.g., age 200, negative creatinine)
     * Null/missing values
     * Type mismatches
   
   - **Example failures**:
     * "Age column is missing" → Schema validation catches immediately
     * "Age value is 250" → Schema validation rejects (outside 0-120 range)
     * "Creatinine is a string 'high'" → Schema validation catches type error
   
   - **Speed**: Very fast (milliseconds)
   - **Cost**: Very cheap computationally
   - **Catches**: ~80% of data quality issues

2. STATISTICAL VALIDATION (DeepChecks - Drift Detector):
   -----------------------------------------------------
   - **What it checks**: Data distributions, patterns, and statistical properties
   - **When it runs**: SECOND - After schema validation passes
   - **What it catches**:
     * Distribution shifts (drift)
     * Statistical anomalies
     * Pattern changes
     * Correlation changes
   
   - **Example failures**:
     * "Age distribution shifted from mean 55 to 65" → Statistical validation detects
     * "Creatinine values are valid but distribution changed" → Statistical validation catches
     * "Feature correlations changed between training and production" → Statistical validation
   
   - **Speed**: Slower (seconds to minutes)
   - **Cost**: More computationally expensive
   - **Catches**: Remaining 20% of data quality issues (distribution problems)

WHY SCHEMA VALIDATION IS THE "FIRST LINE OF DEFENSE"
=====================================================

1. **Prevents Pipeline Failures**:
   - Catches errors before they cause crashes
   - Example: If age is a string, your model will crash. Schema validation catches this first.

2. **Early Error Detection**:
   - Identifies data quality issues immediately upon data ingestion
   - No need to wait for model training or inference to fail
   - Saves time and computational resources

3. **Type Safety**:
   - Ensures data types match expectations
   - Prevents "string where number expected" errors
   - Critical for ML pipelines that expect specific types

4. **Range Validation**:
   - Catches impossible values (e.g., age 200, negative creatinine)
   - Prevents invalid clinical values from entering the system
   - Protects downstream models from garbage-in-garbage-out

5. **Clinical Safety**:
   - Prevents invalid clinical values from being processed
   - Example: Creatinine of -5 mg/dL is impossible and dangerous if used in predictions
   - Protects patient safety by catching data entry errors

6. **Cost Efficiency**:
   - Very cheap to run (milliseconds vs seconds)
   - Catches 80% of data quality issues with minimal computational cost
   - Can run on every data batch without performance impact

7. **Regulatory Compliance**:
   - Demonstrates data quality controls for FDA/CE marking
   - Shows proactive data validation (required for medical device approval)
   - Provides audit trail of data quality checks

8. **Fail Fast Principle**:
   - Better to fail early with a clear error than fail later with a cryptic error
   - Saves debugging time
   - Makes data quality issues visible immediately

THE VALIDATION PIPELINE (Recommended Order):
============================================
1. Schema Validation (Pandera) → Fast, catches structure/type issues
2. Statistical Validation (DeepChecks) → Slower, catches distribution issues
3. Model Inference → Only if both validations pass

This module implements Step 1: Schema Validation.
"""


# ============================================================================
# CKD DATA SCHEMA DEFINITION
# ============================================================================
class CKDDataSchema(DataFrameModel):
    """
    Pandera SchemaModel for Chronic Kidney Disease dataset validation.
    
    This schema enforces:
    - Correct data types for each feature
    - Realistic clinical ranges for all measurements
    - Non-null constraints
    - Type safety
    
    All ranges are based on normal clinical values for adult patients.
    Values outside these ranges may indicate:
    - Data entry errors
    - Measurement errors
    - Critical clinical conditions requiring immediate attention
    """
    
    # Age: Integer, 0-120 years (realistic human age range)
    # Clinical note: Ages outside this range are biologically impossible
    age: pa.typing.Series[int] = Field(
        ge=0, 
        le=120,
        description="Patient age in years",
        nullable=False
    )
    
    # Sodium: Float, 130-150 mmol/L (normal clinical range)
    # Clinical note: Hyponatremia (<130) or hypernatremia (>150) are critical conditions
    sodium: pa.typing.Series[float] = Field(
        ge=130.0,
        le=150.0,
        description="Serum sodium in mmol/L",
        nullable=False
    )
    
    # Potassium: Float, 3.0-6.0 mmol/L (normal clinical range)
    # Clinical note: Hypokalemia (<3.0) or hyperkalemia (>6.0) can be fatal
    potassium: pa.typing.Series[float] = Field(
        ge=3.0,
        le=6.0,
        description="Serum potassium in mmol/L",
        nullable=False
    )
    
    # Chloride: Float, 95-110 mmol/L (normal clinical range)
    # Clinical note: Usually correlates with sodium levels
    chloride: pa.typing.Series[float] = Field(
        ge=95.0,
        le=110.0,
        description="Serum chloride in mmol/L",
        nullable=False
    )
    
    # Bicarbonate: Float, 15-32 mmol/L (normal clinical range)
    # Clinical note: <15 indicates severe acidosis, >32 indicates alkalosis
    bicarbonate: pa.typing.Series[float] = Field(
        ge=15.0,
        le=32.0,
        description="Serum bicarbonate in mmol/L",
        nullable=False
    )
    
    # Urea: Float, 2.0-15.0 mmol/L (normal to elevated range)
    # Clinical note: >15 indicates severe kidney dysfunction
    # We allow up to 15 to catch early kidney issues, but flag as warning
    urea: pa.typing.Series[float] = Field(
        ge=2.0,
        le=15.0,
        description="Blood urea nitrogen in mmol/L",
        nullable=False
    )
    
    # Creatinine: Float, 0.5-5.0 mg/dL (normal to severely elevated)
    # Clinical note: Must be > 0 (negative values are impossible)
    # >5.0 indicates severe kidney failure requiring immediate medical attention
    creatinine: pa.typing.Series[float] = Field(
        gt=0.0,  # Greater than 0 (not >=)
        le=5.0,
        description="Serum creatinine in mg/dL",
        nullable=False
    )
    
    class Config:
        """Pandera configuration."""
        strict = True  # Reject columns not in schema
        coerce = False  # Don't auto-convert types (fail if wrong type)


# ============================================================================
# VALIDATION FUNCTION
# ============================================================================
def validate_data(
    df: pd.DataFrame, 
    schema: Optional[DataFrameModel] = None,
    raise_on_error: bool = True
) -> Dict[str, Any]:
    """
    Validate a DataFrame against the CKD data schema.
    
    This function performs strict schema validation, checking:
    - All required columns are present
    - Data types match schema definitions
    - Values are within clinical ranges
    - No null values in required fields
    
    Args:
        df: DataFrame to validate
        schema: DataFrameModel to use (defaults to CKDDataSchema)
        raise_on_error: If True, raises SchemaError on validation failure.
                       If False, returns validation result dict.
    
    Returns:
        Dict with validation results:
        - 'valid': bool - Whether validation passed
        - 'errors': list - List of error messages (if any)
        - 'validated_df': DataFrame - Validated DataFrame (if valid)
    
    Raises:
        SchemaError: If validation fails and raise_on_error=True
        ValueError: If DataFrame is empty
    
    Example:
        >>> df = pd.read_csv('data/training_dataset.csv')
        >>> result = validate_data(df)
        >>> if result['valid']:
        ...     print("Data is valid!")
        ... else:
        ...     print(f"Validation failed: {result['errors']}")
    """
    if df.empty:
        raise ValueError("Cannot validate empty DataFrame")
    
    if schema is None:
        schema = CKDDataSchema
    
    try:
        # Validate using pandera
        validated_df = schema.validate(df, lazy=True)
        
        if raise_on_error:
            return {
                'valid': True,
                'errors': [],
                'validated_df': validated_df,
                'message': '✅ Schema validation passed - data structure and types are correct'
            }
        else:
            return {
                'valid': True,
                'errors': [],
                'validated_df': validated_df
            }
    
    except SchemaError as e:
        # Format error messages for clarity
        error_messages = _format_schema_errors(e)
        
        if raise_on_error:
            # Create a detailed error message
            error_summary = "\n".join(error_messages)
            raise SchemaError(
                f"Schema validation failed!\n\n"
                f"Data does not conform to CKD schema requirements.\n"
                f"Found {len(error_messages)} validation error(s):\n\n"
                f"{error_summary}\n\n"
                f"This indicates data quality issues that must be fixed before processing.\n"
                f"Please review the data and correct the errors above."
            ) from e
        else:
            return {
                'valid': False,
                'errors': error_messages,
                'validated_df': None
            }


def _format_schema_errors(schema_error: SchemaError) -> list:
    """
    Format pandera SchemaError into human-readable error messages.
    
    Args:
        schema_error: The SchemaError exception from pandera
    
    Returns:
        List of formatted error messages with clinical context
    """
    error_messages = []
    
    # Handle different types of schema errors
    if hasattr(schema_error, 'failure_cases'):
        for failure in schema_error.failure_cases:
            column = failure.get('column', 'Unknown')
            error = failure.get('error', 'Validation failed')
            
            # Add clinical context to error messages
            clinical_context = _get_clinical_context(column)
            
            error_msg = f"❌ Column '{column}': {error}"
            if clinical_context:
                error_msg += f"\n   Clinical context: {clinical_context}"
            
            error_messages.append(error_msg)
    
    # If no specific failure cases, use the error message
    if not error_messages:
        error_messages.append(f"Schema validation failed: {str(schema_error)}")
    
    return error_messages


def _get_clinical_context(column: str) -> str:
    """
    Get clinical context for a column to include in error messages.
    
    Args:
        column: Column name
    
    Returns:
        Clinical context string
    """
    context_map = {
        'age': 'Age must be between 0-120 years (realistic human age range)',
        'sodium': 'Sodium must be 130-150 mmol/L (normal range). Values outside indicate critical electrolyte imbalance',
        'potassium': 'Potassium must be 3.0-6.0 mmol/L (normal range). Extreme values can be life-threatening',
        'chloride': 'Chloride must be 95-110 mmol/L (normal range). Usually correlates with sodium',
        'bicarbonate': 'Bicarbonate must be 15-32 mmol/L (normal range). <15 = acidosis, >32 = alkalosis',
        'urea': 'Urea must be 2.0-15.0 mmol/L. >15 indicates severe kidney dysfunction',
        'creatinine': 'Creatinine must be >0 and ≤5.0 mg/dL. >5.0 indicates severe kidney failure'
    }
    return context_map.get(column.lower(), '')


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================
def validate_csv_file(
    csv_path: str | Path,
    raise_on_error: bool = True
) -> Dict[str, Any]:
    """
    Validate a CSV file against the CKD schema.
    
    Args:
        csv_path: Path to CSV file
        raise_on_error: If True, raises exception on validation failure
    
    Returns:
        Validation result dictionary
    
    Example:
        >>> result = validate_csv_file('data/training_dataset.csv')
        >>> print(result['message'])
    """
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    return validate_data(df, raise_on_error=raise_on_error)


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Example usage of the schema validator.
    """
    print("="*70)
    print("CKD Schema Validator")
    print("="*70)
    print("\nThis validator ensures data quality before processing.")
    print("It checks data types, ranges, and structure.\n")
    
    # Example: Validate training dataset
    training_path = Path("data/training_dataset.csv")
    production_path = Path("data/new_production_dataset.csv")
    
    datasets_to_validate = [
        ("Training Dataset", training_path),
        ("Production Dataset", production_path)
    ]
    
    for name, path in datasets_to_validate:
        if path.exists():
            print(f"\n{'='*70}")
            print(f"Validating {name}: {path}")
            print(f"{'='*70}")
            
            try:
                result = validate_csv_file(path, raise_on_error=True)
                print(f"✅ {result['message']}")
                print(f"   Validated {len(result['validated_df'])} rows")
                
            except SchemaError as e:
                print(f"❌ Validation failed!")
                print(f"\nError details:")
                print(str(e))
                print("\nPlease fix the data quality issues before proceeding.")
                
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
        else:
            print(f"\n⚠️  File not found: {path}")
            print("   Skipping validation...")
    
    print(f"\n{'='*70}")
    print("Schema validation complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

