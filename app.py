import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page settings
st.set_page_config(page_title="AI Defect Predictor", layout="wide")

# Load model
model = joblib.load("defect_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💻 AI Software Defect Prediction Dashboard")
st.markdown("Upload a software metrics dataset to analyze defect risk.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(data.head())

    if st.button("Run Defect Prediction"):

        # Remove label column if exists
        if "defects" in data.columns:
            data = data.drop("defects", axis=1)

        # Scale + Predict
        scaled_data = scaler.transform(data)
        predictions = model.predict(scaled_data)
        probabilities = model.predict_proba(scaled_data)[:, 1]

        # Add results
        data["Defect Prediction"] = predictions
        data["Defect Probability"] = probabilities

        st.subheader("📊 Prediction Results")
        st.dataframe(data)

        # ===== SUMMARY METRICS =====
        total = len(data)
        defect_count = sum(predictions)
        clean_count = total - defect_count

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Modules", total)
        col2.metric("Defective Modules", defect_count)
        col3.metric("Clean Modules", clean_count)

        # ===== CHARTS SECTION =====
        st.subheader("📊 Analysis Charts")

        col1, col2 = st.columns(2)

        # --- Chart 1: Defect Distribution ---
        with col1:
            fig1, ax1 = plt.subplots(figsize=(4, 3))
            ax1.bar(["Clean", "Defective"], [clean_count, defect_count])
            ax1.set_ylabel("Count")
            ax1.set_title("Defect Distribution")
            st.pyplot(fig1, use_container_width=False)

        # --- Chart 2: Probability Distribution ---
        with col2:
            fig2, ax2 = plt.subplots(figsize=(4, 3))
            ax2.hist(probabilities, bins=20)
            ax2.set_xlabel("Defect Probability")
            ax2.set_ylabel("Frequency")
            ax2.set_title("Probability Distribution")
            st.pyplot(fig2, use_container_width=False)