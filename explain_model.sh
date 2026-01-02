#!/bin/bash

# Helper script to run model explainability with proper Python path
# This ensures the virtual environment can find packages installed in user site-packages

cd "$(dirname "$0")" || exit

# Activate virtual environment
source .venv/bin/activate

# Set PYTHONPATH to include user site-packages
export PYTHONPATH=/home/ejiaka/.local/lib/python3.10/site-packages:$PYTHONPATH

# Run the explainability script with all arguments passed through
python explain_model.py "$@"

