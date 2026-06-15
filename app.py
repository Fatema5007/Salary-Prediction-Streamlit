import streamlit as st
import pandas as pd
import numpy as np
import pickle
import urllib.request
import os

# Page layout configuration
st.set_page_config(page_title="Salary Prediction System", layout="centered")

st.title("Salary Prediction System")
st.write("This application uses a trained Random Forest Regressor to estimate annual salaries based on employee metrics.")

# Load serialized machine learning components
@st.cache_resource
def load_assets():
    model_path = 'best_salary_model.pkl'
    
    # Check if the large model file exists; if not, download it seamlessly from Google Drive
    if not os.path.exists(model_path):
        with st.spinner("Downloading trained model components... Please wait."):
            url = 'https://drive.google.com/uc?export=download&id=163a-z0i3E0kMGCRc3wo9b0LL7StbY1cI'
            urllib.request.urlretrieve(url, model_path)
            
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open('binary_encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)
    with open('standard_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('job_titles.pkl', 'rb') as f:
        job_titles = pickle.load(f)
    return model, encoder, scaler, job_titles

try:
    model, encoder, scaler, job_titles = load_assets()
except FileNotFoundError:
    st.error("Required component files (.pkl) are missing from the execution directory.")
    st.stop()

st.subheader("Employee Specifications")

# Placement at the top ensures the extensive list renders downwards cleanly
job_title = st.selectbox(
    "Job Title", 
    options=job_titles, 
    format_func=lambda x: x.title()
)

# Render secondary operational metrics in a multi-column structure
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD", "High School"])

with col3:
    experience = st.number_input("Years of Experience", min_value=0.0, max_value=40.0, value=3.0, step=0.5)

# Interface spacing
st.write("")

# Execution pipeline
if st.button("Predict Salary", type="primary"):
    
    # Structure input mapping to target data frame schemas
    input_df = pd.DataFrame([{
        'Gender': gender.strip().lower(),
        'Education Level': education.strip().lower(),
        'Job Title': job_title.strip().lower(),
        'Years of Experience': experience
    }])
    
    # Feature transformations mapping training procedures
    input_df['Years of Experience'] = np.log1p(input_df['Years of Experience'])
    
    # Encoding and scaling pipeline processing
    input_encoded = encoder.transform(input_df)
    input_scaled = scaler.transform(input_encoded)
    
    # Model execution
    predicted_salary = model.predict(input_scaled)
    
    # Render model results using standard presentation layout
    st.markdown("---")
    st.metric(label="Estimated Annual Salary", value=f"${predicted_salary[0]:,.2f}")

# Layout termination spacing
st.write("\n" * 4)
