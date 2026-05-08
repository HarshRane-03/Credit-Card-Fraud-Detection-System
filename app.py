import streamlit as st
import pandas as pd
import joblib
import numpy as np
import random

# 1. Page Config & Theme
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide", page_icon="🛡️")

# 2. Load Assets
@st.cache_resource
def load_model_assets():
    model = joblib.load('xgboost_grid_search_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

@st.cache_data
def load_demo_data():
    df = pd.read_csv('demo_data.csv')
    return df[df['Class'] == 0], df[df['Class'] == 1]

model, scaler = load_model_assets()
safe_df, fraud_df = load_demo_data()

# 3. SIDEBAR CONTROLS (Always Visible)
with st.sidebar:
    st.header("🎮 Demo Controls")
    st.write("Use these to test the model instantly.")
    
    if st.button("✅ Load Legitimate Sample", use_container_width=True):
        sample = safe_df.sample(1).iloc[0]
        for col in sample.index:
            st.session_state[col] = sample[col]
        st.toast("Legitimate sample loaded!")

    if st.button("🚨 Load Fraudulent Sample", use_container_width=True):
        sample = fraud_df.sample(1).iloc[0]
        for col in sample.index:
            st.session_state[col] = sample[col]
        st.toast("Fraudulent sample loaded!")

    st.divider()
    st.info("The sidebar stays pinned while you scroll through the feature inputs.")

# 4. MAIN INTERFACE
st.title("🛡️ Financial Fraud Detection System")

with st.form("transaction_form"):
    st.subheader("Transaction Parameters")
    
    # Split features into 3 columns to reduce vertical height (less scrolling!)
    col1, col2, col3 = st.columns(3)
    
    with col1:
        time = st.number_input("Time", value=float(st.session_state.get('Time', 0.0)))
        amount = st.number_input("Amount ($)", value=float(st.session_state.get('Amount', 0.0)))
        for i in range(1, 10):
            st.session_state[f'V{i}'] = st.number_input(f"V{i}", value=float(st.session_state.get(f'V{i}', 0.0)), format="%.4f")
    
    with col2:
        for i in range(10, 20):
            st.session_state[f'V{i}'] = st.number_input(f"V{i}", value=float(st.session_state.get(f'V{i}', 0.0)), format="%.4f")
            
    with col3:
        for i in range(20, 29):
            st.session_state[f'V{i}'] = st.number_input(f"V{i}", value=float(st.session_state.get(f'V{i}', 0.0)), format="%.4f")

    # Big, prominent analyze button at the bottom of the form
    submit = st.form_submit_button("🔍 ANALYZE TRANSACTION", use_container_width=True)

# 5. PREDICTION LOGIC
if submit:
    # Get all values from the inputs
    v_inputs = {f"V{i}": st.session_state[f'V{i}'] for i in range(1, 29)}
    data_dict = {"Time": time, "Amount": amount, **v_inputs}
    input_df = pd.DataFrame([data_dict])
    
    # Align features: Time, V1-V28, Amount
    v_cols = [f'V{i}' for i in range(1, 29)]
    input_df = input_df[['Time'] + v_cols + ['Amount']]
    
    # Scale & Predict
    input_df[['Time', 'Amount']] = scaler.transform(input_df[['Time', 'Amount']])
    # We convert the result to a standard float immediately
    prob = float(model.predict_proba(input_df)[0][1]) 
    
    # Results Presentation
    st.divider()
    if prob > 0.5:
        st.error(f"### 🚨 ALERT: FRAUDULENT ACTIVITY DETECTED")
        st.progress(prob) # This will now work perfectly
        st.write(f"**Confidence Level:** {prob*100:.2f}%")
    else:
        st.success(f"### ✅ TRANSACTION VERIFIED AS SAFE")
        st.progress(prob)
        st.write(f"**Confidence Level:** {(1-prob)*100:.2f}%")
