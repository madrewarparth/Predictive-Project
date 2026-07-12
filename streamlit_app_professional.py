import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Student Attention Detection System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    h1 {
        color: #1f77b4;
        padding-bottom: 1rem;
    }
    h2 {
        color: #2c3e50;
        padding-top: 1rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    try:
        model = joblib.load("final_decision_tree_model.joblib")
        return model
    except:
        st.error("❌ Model file not found. Please ensure final_decision_tree_model.joblib exists.")
        st.stop()

model = load_model()

# Expected feature columns
EXPECTED_COLS = [
    'no_of_face', 'face_x', 'face_y', 'face_w', 'face_h', 'face_con',
    'no_of_hand', 'pose_x', 'pose_y', 'phone', 'phone_x', 'phone_y',
    'phone_w', 'phone_h', 'phone_con',
    'pose_forward', 'pose_left', 'pose_right'
]

# Title and description
st.title("🎓 Student Attention Detection System")
st.markdown("""
    <div style='background-color: #e8f4f8; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;'>
    <p style='margin: 0; color: #2c3e50;'>
    This advanced ML-powered system analyzes student behavior patterns to detect attention levels in real-time.
    Upload your dataset to get comprehensive insights and predictions.
    </p>
    </div>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📊 System Information")
    st.info("""
    **Model Type:** Decision Tree Classifier
    
    **Features Analyzed:**
    - Face detection metrics
    - Hand position tracking
    - Head pose orientation
    - Phone usage detection
    
    **Output Classes:**
    - 0: Attentive
    - 1: Inattentive
    """)
    
    st.header("📈 Quick Stats")
    if 'df' in locals():
        st.metric("Total Records", len(df) if 'df' in locals() else 0)

# File upload
uploaded_file = st.file_uploader(
    "📁 Upload Student Behavior Dataset (CSV)",
    type=["csv"],
    help="Upload a CSV file containing student behavior metrics"
)

if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file)
    
    # Data preprocessing
    if "pose" in df.columns:
        df["pose"] = df["pose"].astype(str).str.lower()
        df["pose_forward"] = (df["pose"] == "forward").astype(int)
        df["pose_left"] = (df["pose"] == "left").astype(int)
        df["pose_right"] = (df["pose"] == "right").astype(int)
        df.drop("pose", axis=1, inplace=True)
    
    # Add missing columns
    for col in ["pose_forward", "pose_left", "pose_right"]:
        if col not in df.columns:
            df[col] = 0
    
    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = 0
    
    # Prepare features
    X = df[EXPECTED_COLS]
    
    # Display tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🔮 Predictions", "📈 Visualizations", "🎯 Feature Analysis"])
    
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Features", len(EXPECTED_COLS))
        with col3:
            if 'label' in df.columns:
                st.metric("Attentive", (df['label'] == 0).sum())
        with col4:
            if 'label' in df.columns:
                st.metric("Inattentive", (df['label'] == 1).sum())
        
        st.subheader("Sample Data")
        st.dataframe(df.head(10), width='stretch')
        
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), width='stretch')
    
    with tab2:
        st.header("Attention Predictions")
        
        if st.button("🔮 Generate Predictions", type="primary"):
            with st.spinner("Analyzing student behavior patterns..."):
                try:
                    predictions = model.predict(X)
                    df["Prediction"] = predictions
                    df["Prediction_Label"] = df["Prediction"].map({0: "Attentive", 1: "Inattentive"})
                    
                    st.success("✅ Predictions generated successfully!")
                    
                    # Prediction summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        attentive_count = (predictions == 0).sum()
                        st.metric("Attentive Students", attentive_count, 
                                 f"{(attentive_count/len(predictions)*100):.1f}%")
                    with col2:
                        inattentive_count = (predictions == 1).sum()
                        st.metric("Inattentive Students", inattentive_count,
                                 f"{(inattentive_count/len(predictions)*100):.1f}%")
                    with col3:
                        st.metric("Total Analyzed", len(predictions))
                    
                    # Prediction distribution chart
                    fig = px.pie(
                        values=[attentive_count, inattentive_count],
                        names=['Attentive', 'Inattentive'],
                        title='Attention Distribution',
                        color_discrete_sequence=['#2ecc71', '#e74c3c']
                    )
                    st.plotly_chart(fig, width='stretch')
                    
                    # Detailed results
                    st.subheader("Detailed Predictions")
                    st.dataframe(df[['Prediction_Label'] + EXPECTED_COLS[:5]].head(20), 
                               width='stretch')
                    
                    # Download predictions
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions (CSV)",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
                    
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
    
    with tab3:
        st.header("Data Visualizations")
        
        # Face confidence distribution
        fig1 = px.histogram(df, x='face_con', nbins=30,
                           title='Face Detection Confidence Distribution',
                           labels={'face_con': 'Face Confidence', 'count': 'Frequency'})
        st.plotly_chart(fig1, width='stretch')
        
        # Phone detection
        if 'phone' in df.columns:
            phone_counts = df['phone'].value_counts()
            fig2 = px.bar(x=['No Phone', 'Phone Detected'], 
                         y=[phone_counts.get(0, 0), phone_counts.get(1, 0)],
                         title='Phone Detection Statistics',
                         labels={'x': 'Status', 'y': 'Count'})
            st.plotly_chart(fig2, width='stretch')
        
        # Correlation heatmap
        st.subheader("Feature Correlation Matrix")
        corr_matrix = df[EXPECTED_COLS].corr()
        fig3 = px.imshow(corr_matrix, 
                        title='Feature Correlation Heatmap',
                        color_continuous_scale='RdBu_r')
        st.plotly_chart(fig3, width='stretch')
    
    with tab4:
        st.header("Feature Importance Analysis")
        
        try:
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': EXPECTED_COLS,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            fig = px.bar(feature_importance_df, 
                        x='Importance', 
                        y='Feature',
                        orientation='h',
                        title='Feature Importance Ranking',
                        color='Importance',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, width='stretch')
            
            st.subheader("Top 5 Most Important Features")
            for idx, row in feature_importance_df.head(5).iterrows():
                st.metric(row['Feature'], f"{row['Importance']:.4f}")
                
        except Exception as e:
            st.info("Feature importance analysis not available for this model.")

else:
    # Landing page when no file is uploaded
    st.info("👆 Please upload a CSV file to begin analysis")
    
    st.markdown("""
    ### 📋 Expected Data Format
    
    Your CSV file should contain the following columns:
    
    | Column | Description |
    |--------|-------------|
    | no_of_face | Number of faces detected |
    | face_x, face_y | Face position coordinates |
    | face_w, face_h | Face dimensions |
    | face_con | Face detection confidence |
    | no_of_hand | Number of hands detected |
    | pose | Head pose (forward/left/right) |
    | pose_x, pose_y | Pose coordinates |
    | phone | Phone detection (0/1) |
    | phone_x, phone_y, phone_w, phone_h | Phone metrics |
    | phone_con | Phone detection confidence |
    
    ### 🎯 Sample Data
    You can use the provided `attention_detection_dataset_v1 (1).csv` file for testing.
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #7f8c8d; padding: 1rem;'>
    <p>Student Attention Detection System v2.0 | Powered by Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)
