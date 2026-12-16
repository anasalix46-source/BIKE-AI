
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="MotoValue AI",
    page_icon="🏍️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101010, #202020);
    color: white;
}
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}
.hero {
    padding: 35px;
    border-radius: 20px;
    background: linear-gradient(120deg, #292929, #151515);
    border: 1px solid #444;
    margin-bottom: 30px;
}
.hero h1 {
    font-size: 48px;
    color: white;
    margin-bottom: 5px;
}
.hero p {
    color: #bbbbbb;
    font-size: 17px;
}
.orange {
    color: #ff6b20;
}
.stButton button {
    background: #ff6b20;
    color: white;
    border: none;
    border-radius: 10px;
    height: 50px;
    font-size: 17px;
    font-weight: bold;
    width: 100%;
}
.stButton button:hover {
    background: #e85a10;
    color: white;
}
.result-card {
    background: #292929;
    border: 1px solid #ff6b20;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin-top: 25px;
}
.result-card h2 {
    color: #ff6b20;
    font-size: 38px;
}
label {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

with open("model.pkl", "rb") as file:
    model_data = pickle.load(file)

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numeric_columns = model_data["numeric_columns"]
categorical_columns = model_data["categorical_columns"]
numeric_medians = model_data["numeric_medians"]
categorical_modes = model_data["categorical_modes"]

st.markdown("""
<div class="hero">
    <h1>🏍️ Moto<span class="orange">Value</span> AI</h1>
    <p>SMART SPORTS BIKE PRICE PREDICTION</p>
    <p>Discover the estimated market value of your sports bike in Pakistan.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Enter Your Bike Details")
st.caption("Provide accurate information for an estimated price.")

col1, col2 = st.columns(2)

with col1:
    brand = st.text_input("Bike Brand", "Honda")
    model_name = st.text_input("Bike Model", "CBR")
    year = st.number_input(
        "Manufacturing Year",
        min_value=1950,
        max_value=2035,
        value=2022
    )
    engine_cc = st.number_input(
        "Engine Capacity (CC)",
        min_value=50,
        max_value=3000,
        value=600
    )

with col2:
    mileage_km = st.number_input(
        "Mileage (KM)",
        min_value=0,
        value=10000
    )
    city = st.text_input("City", "Lahore")
    condition = st.selectbox(
        "Bike Condition",
        ["Excellent", "Good", "Average", "Poor"]
    )

st.markdown("---")

if st.button("⚡ PREDICT BIKE PRICE"):

    input_data = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "year": year,
        "engine_cc": engine_cc,
        "mileage_km": mileage_km,
        "city": city,
        "condition": condition
    }])

    for column in numeric_columns:
        input_data[column] = input_data[column].fillna(
            numeric_medians[column]
        )

    for column in categorical_columns:
        input_data[column] = input_data[column].fillna(
            categorical_modes[column]
        )

    input_data = pd.get_dummies(input_data)

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]

    st.markdown(f"""
    <div class="result-card">
        <p style="color:#bbbbbb; font-size:18px;">
            ESTIMATED BIKE MARKET VALUE
        </p>
        <h2>PKR {round(prediction):,}</h2>
        <p style="color:#aaaaaa;">
            AI-powered price estimation based on your bike details.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<br>
<hr>
<p style="text-align:center; color:#888;">
    MotoValue AI | Machine Learning Project
</p>
""", unsafe_allow_html=True)



