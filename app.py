import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.joblib")

st.title("Titanic Survival Prediction")
st.write("Enter passenger details to predict survival.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
fare = st.number_input("Fare", min_value=0.0, value=50.0)

if st.button("Predict Survival"):
    sex_value = 1 if sex == "Female" else 0

    passenger = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )

    prediction = model.predict(passenger)

    if prediction[0] == 1:
        st.success("Passenger may have survived!")
    else:
        st.error("Passenger may not have survived!")