
import streamlit as st
import pandas as pd
import pickle

with open("model.pkl", "rb") as file:
    model_data = pickle.load(file)

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numeric_columns = model_data["numeric_columns"]
categorical_columns = model_data["categorical_columns"]
numeric_medians = model_data["numeric_medians"]
categorical_modes = model_data["categorical_modes"]

st.set_page_config(page_title="MotoValue AI", page_icon="🏍️")

st.title("MotoValue AI")
st.subheader("Sports Bike Price Prediction")
st.write("Enter your bike details to predict its price in Pakistani Rupees.")

brand = st.text_input("Bike Brand", "Honda")
model_name = st.text_input("Bike Model", "CBR")
year = st.number_input("Manufacturing Year", min_value=1950, max_value=2035, value=2022)
engine_cc = st.number_input("Engine CC", min_value=50, max_value=3000, value=600)
mileage_km = st.number_input("Mileage (KM)", min_value=0, value=10000)
city = st.text_input("City", "Lahore")
condition = st.selectbox("Bike Condition", ["Excellent", "Good", "Average", "Poor"])

if st.button("Predict Bike Price"):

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
        input_data[column] = input_data[column].fillna(numeric_medians[column])

    for column in categorical_columns:
        input_data[column] = input_data[column].fillna(categorical_modes[column])

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=feature_columns, fill_value=0)

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]

    st.success("Estimated Bike Price")
    st.subheader("PKR " + format(round(prediction), ","))
    st.caption("Prediction is an estimate based on the trained dataset.")
