#!/bin/bash
# Helper script to run the Streamlit Kidney Risk Assessor Dashboard
# This script handles Python path setup automatically

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Set up Python path to include user site-packages (if packages are installed there)
export PYTHONPATH="${HOME}/.local/lib/python3.10/site-packages:${PYTHONPATH}"

# Check if streamlit is installed
if ! python -c "import streamlit" 2>/dev/null; then
    echo "Error: streamlit is not installed."
    echo "Please install it with: pip install streamlit plotly"
    echo "Or: uv pip install -r requirements.txt"
    exit 1
fi

# Run the Streamlit app
echo "Starting Kidney Risk Assessor Dashboard..."
echo "The app will open in your default browser at http://localhost:8501"
echo ""
streamlit run app.py

