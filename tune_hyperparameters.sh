#!/bin/bash

# Helper script to run hyperparameter tuning with proper Python path
# This ensures the virtual environment can find packages installed in user site-packages

cd "$(dirname "$0")" || exit

# Activate virtual environment
source .venv/bin/activate

# Set PYTHONPATH to include user site-packages
export PYTHONPATH=/home/ejiaka/.local/lib/python3.10/site-packages:$PYTHONPATH

# Run the hyperparameter tuning script
python tune_hyperparameters.py

