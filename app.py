import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from radon.complexity import cc_visit

# Page settings
st.set_page_config(page_title="AI Defect Predictor", layout="wide")

# Load model
model = joblib.load("defect_model.pkl")
scaler = joblib.load("scaler.pkl")

# IMPORTANT: replace with your actual training columns
expected_columns = [
   'loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e', 'b', 't',
       'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment', 'uniq_Op',
       'uniq_Opnd', 'total_Op', 'total_Opnd', 'branchCount']


st.title("💻 AI Software Defect Prediction Dashboard")

# ===== MODE SELECT =====
mode = st.radio("Select Input Mode", ["CSV Upload", "Code Upload"])

# ========================= CSV MODE =========================
if mode == "CSV Upload":

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        st.subheader("📄 Uploaded Data Preview")
        st.dataframe(data.head())

        if st.button("Run Defect Prediction"):

            if "defects" in data.columns:
                data = data.drop("defects", axis=1)

            scaled_data = scaler.transform(data)
            predictions = model.predict(scaled_data)
            probabilities = model.predict_proba(scaled_data)[:, 1]

            data["Defect Prediction"] = predictions
            data["Defect Probability"] = probabilities

            st.subheader("📊 Prediction Results")
            st.dataframe(data)

            # ===== SUMMARY =====
            total = len(data)
            defect_count = sum(predictions)
            clean_count = total - defect_count

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Modules", total)
            col2.metric("Defective Modules", defect_count)
            col3.metric("Clean Modules", clean_count)

            # ===== CHARTS =====
            st.subheader("📊 Analysis Charts")

            col1, col2 = st.columns(2)

            with col1:
                fig1, ax1 = plt.subplots(figsize=(4, 3))
                ax1.bar(["Clean", "Defective"], [clean_count, defect_count])
                ax1.set_title("Defect Distribution")
                st.pyplot(fig1, use_container_width=False)

            with col2:
                fig2, ax2 = plt.subplots(figsize=(4, 3))
                ax2.hist(probabilities, bins=20)
                ax2.set_title("Probability Distribution")
                st.pyplot(fig2, use_container_width=False)

# ========================= CODE MODE =========================
elif mode == "Code Upload":

    code_file = st.file_uploader("Upload Python File", type=["py"])

    if code_file is not None:

        code = code_file.read().decode("utf-8")

        st.subheader("📄 Code Preview")
        st.code(code)

        if st.button("Analyze Code"):

            # ===== Extract features =====
            loc = len(code.splitlines())

            blocks = cc_visit(code)
            complexity = sum([b.complexity for b in blocks])

            # Create feature dict
            features = {
                'loc': loc,
                'v(g)': complexity,
                'ev(g)': complexity / 2,
                'iv(g)': complexity / 3
            }

            # Fill remaining features
            for col in expected_columns:
                if col not in features:
                    features[col] = 0

            # Convert to DataFrame in correct order
            input_df = pd.DataFrame([features])[expected_columns]

            # Scale + Predict
            scaled = scaler.transform(input_df)
            prediction = model.predict(scaled)[0]
            probability = model.predict_proba(scaled)[0][1]

            # ===== RESULT =====
            st.subheader("📊 Result")

            if prediction == 1:
                st.error(f"⚠️ High Defect Risk (Probability: {probability:.2f})")
            else:
                st.success(f"✅ Low Defect Risk (Probability: {probability:.2f})")
