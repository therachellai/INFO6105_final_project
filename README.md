# Tech Company Layoff Risk Prediction

A machine learning project that predicts high layoff risk (≥20% workforce impact) for tech companies based on historical layoff data.

## 📋 Project Overview

This project analyzes tech company layoff data and builds a predictive model to identify companies at high risk of significant workforce reductions. The model uses features such as industry, funding stage, location, and funding amount to predict whether a company will experience layoffs affecting ≥20% of its workforce.

**Model Performance:**
- **Algorithm**: Decision Tree Classifier
- **Accuracy**: 71.4%
- **Max Depth**: 5 (to prevent overfitting)

## 📁 Project Structure

```
INFO6105/
├── data/
│   └── tech_company_layoff_2.csv      # Dataset with 2,850 company records
├── model/
│   └── best_layoff_risk_model.pkl     # Trained model (saved after training)
├── notebooks/
│   ├── eda.ipynb                      # Exploratory Data Analysis
│   ├── model.ipynb                     # Model training and evaluation
│   └── prediction.ipynb               # Prediction demo and examples
├── app/
│   ├── app.py                          # Streamlit web application
│   └── requirements.txt                # App-specific dependencies
├── slides/                             # Presentation materials
├── summary/                           # Project summary documents
└── README.md                          # This file
```

## 🔧 Requirements

### Python Version
- Python 3.8 or higher (tested with Python 3.11.4)

### Required Packages

Install the required packages using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit plotly
```

Or create a `requirements.txt` file with:

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
joblib>=1.2.0
streamlit>=1.28.0
plotly>=5.14.0
```

Then install with:

```bash
pip install -r requirements.txt
```

## 🚀 Setup Instructions

### 1. Clone or Download the Repository

```bash
cd /path/to/INFO6105
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit plotly
```

### 4. Train the Model (Required for Web App)

Before running the web app, you need to train and save the model:

```bash
# Run the model training notebook
jupyter notebook notebooks/model.ipynb
# Execute all cells to generate model/best_layoff_risk_model.pkl
```

## 🌐 Running the Streamlit Web App

The project includes an interactive web application built with Streamlit for making predictions.

### Prerequisites

1. **Model must be trained**: Ensure `model/best_layoff_risk_model.pkl` exists (run `notebooks/model.ipynb` first)
2. **Install Streamlit**: `pip install streamlit plotly`

### Running the App

1. **Navigate to the project root**:
   ```bash
   cd /path/to/INFO6105
   ```

2. **Run Streamlit**:
   ```bash
   streamlit run app/app.py
   ```

   Or from the app directory:
   ```bash
   cd app
   streamlit run app.py
   ```

3. **Access the app**: The app will automatically open in your browser at `http://localhost:8501`

### App Features

The Streamlit app includes three main tabs:

1. **🔮 Prediction Tab**:
   - Interactive form to input company information
   - Real-time risk prediction
   - Visual probability displays
   - Company summary and recommendations

2. **📊 Insights Tab**:
   - Top industries by layoffs
   - Risk distribution by funding stage
   - Geographic distribution of layoffs
   - Time series trends

3. **ℹ️ Model Details Tab**:
   - Model information and performance metrics
   - Features used
   - Preprocessing steps
   - Model limitations

### App Screenshots

The app provides:
- Clean, user-friendly interface
- Interactive dropdowns with dataset values
- Real-time predictions with probability scores
- Visual charts and insights
- Responsive design

## 📓 Running the Notebooks