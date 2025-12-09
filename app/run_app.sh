#!/bin/bash
# Script to run the Streamlit app with proper environment setup

# Check if venv exists
if [ -d "../venv" ]; then
    echo "Activating virtual environment..."
    source ../venv/bin/activate
elif [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
else
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv venv
    source venv/bin/activate
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Check if plotly is installed
python3 -c "import plotly" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Plotly not found. Installing..."
    pip install plotly
fi

# Check if streamlit is installed
python3 -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Streamlit not found. Installing..."
    pip install streamlit
fi

# Run the app
echo "🚀 Starting Streamlit app..."
streamlit run app.py


