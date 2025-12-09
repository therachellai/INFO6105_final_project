import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# -----------------------------
# Page configuration (must be first Streamlit command)
# -----------------------------
st.set_page_config(
    page_title="Tech Layoff Risk Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Optional: Plotly imports
# -----------------------------
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.warning("⚠️ Plotly not found. Install it with: `pip install plotly`")

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        color: #d62728;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .risk-low {
        color: #2ca02c;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Data & Model Loaders
# -----------------------------

@st.cache_data
def load_data():
    """Load the dataset to get unique values for dropdowns"""
    try:
        data_path = Path("data/tech_company_layoff_2.csv")
        if not data_path.exists():
            data_path = Path("../data/tech_company_layoff_2.csv")
        
        df = pd.read_csv(data_path, encoding="latin1")
        
        # Strip whitespace
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model_path = Path("model/best_layoff_risk_model.pkl")
        if not model_path.exists():
            model_path = Path("../model/best_layoff_risk_model.pkl")
        
        if not model_path.exists():
            return None
        
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# -----------------------------
# Prediction Helper
# -----------------------------

def predict_risk(company_data, model):
    """Make prediction for a company"""
    try:
        # Convert to DataFrame
        company_df = pd.DataFrame([company_data])
        
        # Ensure all required columns exist
        required_cols = ["Industry", "Stage", "Country", "Location HQ", 
                         "$ Raised (mm)", "year", "month"]
        for col in required_cols:
            if col not in company_df.columns:
                company_df[col] = None
        
        # Reorder columns
        company_df = company_df[required_cols]
        
        # Make prediction
        prediction = model.predict(company_df)[0]
        probabilities = model.predict_proba(company_df)[0]
        
        return {
            "prediction": prediction,
            "risk_level": "HIGH RISK" if prediction == 1 else "LOW RISK",
            "high_risk_prob": probabilities[1] * 100,
            "low_risk_prob": probabilities[0] * 100
        }
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

# -----------------------------
# Main App
# -----------------------------

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Tech Layoff Risk Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load data and model
    df = load_data()
    model = load_model()
    
    if model is None:
        st.error("⚠️ Model not found! Please run `notebooks/model.ipynb` first to train and save the model.")
        st.info("The model should be saved at `model/best_layoff_risk_model.pkl`")
        return
    
    if df is None:
        st.error("⚠️ Dataset not found! Please ensure `data/tech_company_layoff_2.csv` exists.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This app predicts the risk of high layoffs (≥20% workforce impact) 
        for tech companies based on:
        - Industry
        - Funding Stage
        - Location
        - Funding Amount
        - Date
        """)
        
        st.markdown("---")
        st.header("📈 Model Info")
        st.markdown("""
        **Algorithm**: Decision Tree  
        **Accuracy**: 71.4%  
        **Max Depth**: 5
        """)
        
        st.markdown("---")
        st.header("📊 Dataset Stats")
        st.metric("Total Companies", f"{len(df):,}")
        high_risk_count = (df["Impacted workforce percentage"] >= 0.20).sum()
        st.metric("High Risk Companies", f"{high_risk_count:,} ({high_risk_count/len(df)*100:.1f}%)")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Insights", "ℹ️ Model Details"])
    
    # -------------------------
    # Tab 1: Prediction
    # -------------------------
    with tab1:
        st.header("Company Information")
        
        # Get unique values for dropdowns
        industries = sorted(df["Industry"].dropna().unique().tolist())
        stages = sorted(df["Stage"].dropna().unique().tolist())
        countries = sorted(df["Country"].dropna().unique().tolist())
        locations = sorted(df["Location HQ"].dropna().unique().tolist())
        
        # Create form
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                company_name = st.text_input("Company Name", placeholder="e.g., TechStartup Inc")
                industry = st.selectbox("Industry *", ["Select..."] + industries)
                stage = st.selectbox("Funding Stage *", ["Select..."] + stages)
                country = st.selectbox("Country *", ["Select..."] + countries)
            
            with col2:
                location = st.selectbox("Location HQ *", ["Select..."] + locations)
                funding = st.number_input(
                    "Funding Raised (mm)",
                    min_value=0.0,
                    value=0.0,
                    step=0.1,
                    help="Funding raised in millions of dollars"
                )
                date = st.date_input(
                    "Date",
                    value=datetime.now(),
                    min_value=datetime(2020, 1, 1),
                    max_value=datetime.now()
                )
            
            submitted = st.form_submit_button("🔮 Predict Risk", use_container_width=True)
        
        if submitted:
            # Validate inputs
            if industry == "Select..." or stage == "Select..." or country == "Select..." or location == "Select...":
                st.error("⚠️ Please fill in all required fields (marked with *)")
            else:
                # Prepare company data
                company_data = {
                    "Industry": industry,
                    "Stage": stage,
                    "Country": country,
                    "Location HQ": location,
                    "$ Raised (mm)": funding if funding > 0 else None,
                    "year": date.year,
                    "month": date.month
                }
                
                # Make prediction
                with st.spinner("Analyzing company data..."):
                    result = predict_risk(company_data, model)
                
                if result:
                    st.markdown("---")
                    st.header("🎯 Prediction Results")
                    
                    # Display risk level
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        if result["risk_level"] == "HIGH RISK":
                            st.markdown(
                                f'<p class="risk-high">⚠️ {result["risk_level"]}</p>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f'<p class="risk-low">✓ {result["risk_level"]}</p>',
                                unsafe_allow_html=True
                            )
                    
                    # Display probabilities
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("High Risk Probability", f"{result['high_risk_prob']:.1f}%")
                        st.progress(result['high_risk_prob'] / 100.0)
                    
                    with col2:
                        st.metric("Low Risk Probability", f"{result['low_risk_prob']:.1f}%")
                        st.progress(result['low_risk_prob'] / 100.0)
                    
                    # Company summary
                    st.markdown("---")
                    st.subheader("📋 Company Summary")
                    summary_data = {
                        "Field": ["Company Name", "Industry", "Stage", "Country", 
                                  "Location", "Funding Raised", "Date"],
                        "Value": [
                            company_name if company_name else "N/A",
                            industry,
                            stage,
                            country,
                            location,
                            f"${funding:.1f}M" if funding > 0 else "Not specified",
                            date.strftime("%B %Y")
                        ]
                    }
                    st.table(pd.DataFrame(summary_data))
                    
                    # Interpretation
                    st.markdown("---")
                    st.subheader("💡 Interpretation")
                    if result["risk_level"] == "HIGH RISK":
                        st.warning(
                            f"This company has a **{result['high_risk_prob']:.1f}%** probability of experiencing "
                            "high layoff risk (≥20% workforce impact).\n\n"
                            "**Recommendations:**\n"
                            "- Monitor company financials and market conditions\n"
                            "- Review industry trends and competitive landscape\n"
                            "- Consider the funding stage and runway"
                        )
                    else:
                        st.success(
                            f"This company has a **{result['low_risk_prob']:.1f}%** probability of being low risk "
                            "(layoffs affecting <20% of workforce).\n\n"
                            "**Note:** This is a predictive model based on historical data. "
                            "Actual outcomes may vary based on many factors not captured in the model."
                        )
    
    # -------------------------
    # Tab 2: Insights
    # -------------------------
    with tab2:
        st.header("📊 Dataset Insights")
        
        if not PLOTLY_AVAILABLE:
            st.error(
                "⚠️ Plotly is not installed. The visualizations require Plotly.\n\n"
                "**To fix this:**\n"
                "1. Make sure your virtual environment is activated\n"
                "2. Install plotly: `pip install plotly`\n"
                "3. Restart the Streamlit app"
            )
            st.info(
                "**Quick fix:**\n\n"
                "Activate your venv first:\n"
                "- On macOS/Linux: `source venv/bin/activate`\n"
                "- On Windows: `venv\\Scripts\\activate`\n\n"
                "Then install plotly: `pip install plotly`\n\n"
                "Then run: `streamlit run app/app.py`"
            )
        elif df is not None:
            # Process data for visualizations
            df_viz = df.copy()
            df_viz["Date"] = pd.to_datetime(df_viz["Date"], errors="coerce")
            df_viz["year"] = df_viz["Date"].dt.year
            df_viz["month"] = df_viz["Date"].dt.month
            df_viz["high_risk"] = (df_viz["Impacted workforce percentage"] >= 0.20).astype(int)
            
            # Top industries by layoffs
            st.subheader("Top Industries by Total Layoffs")
            industry_layoffs = df_viz.groupby("Industry")["lay Off"].sum().sort_values(ascending=False).head(10)
            fig1 = px.bar(
                x=industry_layoffs.values,
                y=industry_layoffs.index,
                orientation='h',
                labels={'x': 'Total Employees Laid Off', 'y': 'Industry'},
                color=industry_layoffs.values,
                color_continuous_scale='Reds'
            )
            fig1.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)
            
            # Risk distribution by stage
            st.subheader("Risk Distribution by Funding Stage")
            stage_risk = df_viz.groupby("Stage")["high_risk"].mean().sort_values(ascending=False).head(10)
            fig2 = px.bar(
                x=stage_risk.index,
                y=stage_risk.values * 100,
                labels={'x': 'Funding Stage', 'y': 'High Risk Percentage (%)'},
                color=stage_risk.values,
                color_continuous_scale='Oranges'
            )
            fig2.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            
            # Geographic distribution
            st.subheader("Top Countries by Total Layoffs")
            country_layoffs = df_viz.groupby("Country")["lay Off"].sum().sort_values(ascending=False).head(10)
            fig3 = px.bar(
                x=country_layoffs.index,
                y=country_layoffs.values,
                labels={'x': 'Country', 'y': 'Total Employees Laid Off'},
                color=country_layoffs.values,
                color_continuous_scale='Blues'
            )
            fig3.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)
            
            # Time series
            st.subheader("Layoff Trends Over Time")
            df_viz["year_month"] = df_viz["Date"].dt.to_period("M").astype(str)
            monthly_layoffs = df_viz.groupby("year_month")["lay Off"].sum().reset_index()
            monthly_layoffs = monthly_layoffs.sort_values("year_month")
            
            fig4 = px.line(
                monthly_layoffs,
                x="year_month",
                y="lay Off",
                labels={'x': 'Month', 'y': 'Employees Laid Off'},
                markers=True
            )
            fig4.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig4, use_container_width=True)
    
    # -------------------------
    # Tab 3: Model Details
    # -------------------------
    with tab3:
        st.header("ℹ️ Model Details")
        
        st.subheader("Model Information")
        st.markdown("""
        - **Algorithm**: Decision Tree Classifier  
        - **Max Depth**: 5 (prevents overfitting)  
        - **Random State**: 42 (for reproducibility)  
        - **Accuracy**: 71.4%
        """)
        
        st.subheader("Features Used")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Categorical Features:**")
            st.markdown("- Industry")
            st.markdown("- Stage")
            st.markdown("- Country")
            st.markdown("- Location HQ")
        
        with col2:
            st.markdown("**Numeric Features:**")
            st.markdown("- Funding Raised (mm)")
            st.markdown("- Year")
            st.markdown("- Month")
        
        st.subheader("Preprocessing")
        st.markdown("""
        - **Missing Values**:  
          - Numeric features: Median imputation  
          - Categorical features: Most frequent imputation  
        - **Scaling**: StandardScaler for numeric features  
        - **Encoding**: OneHotEncoder for categorical features
        """)
        
        st.subheader("Performance Metrics")
        metrics_data = {
            "Metric": ["Accuracy", "Precision (High Risk)", "Recall (High Risk)", "F1-Score (High Risk)"],
            "Value": ["71.4%", "57%", "25%", "35%"]
        }
        st.table(pd.DataFrame(metrics_data))
        
        st.subheader("Model Limitations")
        st.info("""
        - This model is based on historical data from 2023–2024  
        - Predictions are probabilistic and should be used as one input among many  
        - The model may not capture all factors that influence layoff decisions  
        - Economic conditions and company-specific factors are not fully represented
        """)

# Streamlit executes the whole script, so just call main()
main()
