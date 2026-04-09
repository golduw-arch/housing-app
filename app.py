import streamlit as st
import pandas as pd
import pickle

# Load your model
model = pickle.load(open("reg_model.pkl", "rb"))

st.title("House Price Predictor")
st.image(
    "https://images.unsplash.com/photo-1560518883-ce09059eeffa?q=80&w=1000&auto=format&fit=crop"
)


# This is the function that creates the sliders
def user_input_features():
    crim = st.sidebar.slider("Crime Rate", 0.0, 10.0, 1.0)
    rm = st.sidebar.slider("Number of Rooms", 1, 10, 5)
    tax = st.sidebar.slider("Tax Rate", 180, 720, 300)
    lstat = st.sidebar.slider("Lower Status %", 1.0, 40.0, 10.0)

    # We fill the other 9 columns with average values so the model doesn't crash
    data = {
        "crim": crim,
        "zn": 11.0,
        "indus": 11.0,
        "chas": 0.0,
        "nox": 0.5,
        "rm": rm,
        "age": 65.0,
        "dis": 3.7,
        "rad": 9.0,
        "tax": tax,
        "ptratio": 18.0,
        "b": 356.0,
        "lstat": lstat,
    }
    return pd.DataFrame(data, index=[0])


df_input = user_input_features()

if st.button("Predict"):
    prediction = model.predict(df_input)
    st.success(f"Estimated Value: ${prediction[0]:.2f}k")
