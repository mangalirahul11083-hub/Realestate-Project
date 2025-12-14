import streamlit as st
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Real Estate Investment Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Investment Prediction")
st.write("Predict **Good Investment** & **Future Property Price (5 Years)**")

# -------------------------------
# LOAD MODELS FROM MLFLOW
# -------------------------------
@st.cache_resource
def load_models():
    cls_model = mlflow.sklearn.load_model("models:/RealEstate_Logistic_Regression/1")
    reg_model = mlflow.sklearn.load_model("models:/RealEstate_Linear_Regression/1")
    return cls_model, reg_model

cls_model, reg_model = load_models()

# -------------------------------
# GET EXPECTED FEATURE NAMES
# -------------------------------
FEATURE_COLUMNS = cls_model.feature_names_in_

# -------------------------------
# SIDEBAR INPUTS
# -------------------------------
st.sidebar.header("🏘 Property Details")

BHK = st.sidebar.slider("BHK", 1, 5, 2)
Size_in_SqFt = st.sidebar.number_input("Size (SqFt)", 300, 10000, 1200)
Year_Built = st.sidebar.slider("Year Built", 1980, 2024, 2010)
Floor_No = st.sidebar.slider("Floor No", 0, 50, 2)
Total_Floors = st.sidebar.slider("Total Floors", 1, 60, 10)
Nearby_Schools = st.sidebar.slider("Nearby Schools", 0, 20, 5)
Nearby_Hospitals = st.sidebar.slider("Nearby Hospitals", 0, 20, 3)
Public_Transport_Accessibility = st.sidebar.selectbox(
    "Public Transport Accessibility", ["Low", "Medium", "High"]
)

Parking_Space = st.sidebar.selectbox("Parking Space", ["Yes", "No"])
Security = st.sidebar.selectbox("Security", ["Yes", "No"])

# -------------------------------
# MAP CATEGORICAL VALUES
# -------------------------------
pta_map = {"Low": 1, "Medium": 2, "High": 3}

# -------------------------------
# BUILD FULL FEATURE VECTOR
# -------------------------------
def build_input_dataframe():
    # Create empty dataframe with all expected columns
    input_df = pd.DataFrame(0, index=[0], columns=FEATURE_COLUMNS)

    # Fill numeric features
    input_df["BHK"] = BHK
    input_df["Size_in_SqFt"] = Size_in_SqFt
    input_df["Year_Built"] = Year_Built
    input_df["Floor_No"] = Floor_No
    input_df["Total_Floors"] = Total_Floors
    input_df["Nearby_Schools"] = Nearby_Schools
    input_df["Nearby_Hospitals"] = Nearby_Hospitals
    input_df["Public_Transport_Accessibility"] = pta_map[Public_Transport_Accessibility]

    # Binary features
    if "Parking_Space" in input_df.columns:
        input_df["Parking_Space"] = 1 if Parking_Space == "Yes" else 0

    if "Security" in input_df.columns:
        input_df["Security"] = 1 if Security == "Yes" else 0

    return input_df

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("🔍 Predict"):
    try:
        X_input = build_input_dataframe()

        # Classification
        good_investment = cls_model.predict(X_input)[0]
        good_prob = cls_model.predict_proba(X_input)[0][1]

        # Regression
        future_price = reg_model.predict(X_input)[0]

        st.success("✅ Prediction Successful!")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Investment Decision")
            st.metric(
                label="Good Investment",
                value="YES" if good_investment == 1 else "NO",
                delta=f"{good_prob*100:.2f}% confidence"
            )

        with col2:
            st.subheader("💰 Future Price (5 Years)")
            st.metric(
                label="Estimated Price",
                value=f"₹ {future_price:.2f} Lakhs"
            )

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
