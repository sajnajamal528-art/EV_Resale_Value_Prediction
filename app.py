import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open('model.pkl', 'rb') as file:
    model, le_dict, columns = pickle.load(file)

# Load original dataset (IMPORTANT)
df = pd.read_csv("electric_vehicle_analytics.csv")   # <-- change to your dataset name

st.title("🚗 EV Resale Value Predictor")

# User Inputs
make = st.selectbox("Select Make", le_dict['Make'].classes_)
model_name = st.selectbox("Select Model", le_dict['Model'].classes_)
vehicle_type = st.selectbox("Select Vehicle Type", le_dict['Vehicle_Type'].classes_)
year = st.number_input("Enter Manufacturing Year", min_value=2000, max_value=2026)

# Predict Button
if st.button("Predict Resale Value"):

    try:
        vehicle_age = 2026 - year

        # 🔎 Fetch full row from dataset
        filtered = df[
            (df['Make'] == make) &
            (df['Model'] == model_name) &
            (df['Vehicle_Type'] == vehicle_type)
        ]

        if filtered.empty:
            st.error("No matching vehicle found in dataset.")
        else:
            # Take first matching row
            row = filtered.iloc[0].copy()

            # Update Vehicle Age based on user input
            row['Vehicle_Age'] = vehicle_age

            # Encode categorical columns
            row['Make'] = le_dict['Make'].transform([row['Make']])[0]
            row['Model'] = le_dict['Model'].transform([row['Model']])[0]
            row['Vehicle_Type'] = le_dict['Vehicle_Type'].transform([row['Vehicle_Type']])[0]

            # Convert to DataFrame with correct column order
            input_data = pd.DataFrame([row])
            input_data = input_data[columns]

            # st.write("Final Input Sent to Model:")
            # st.write(input_data)

            # Predict
            prediction = model.predict(input_data)[0]

            st.success(f"💰 Predicted Resale Value: {prediction:,.2f}")

    except Exception as e:
        st.error(f"ERROR: {e}")