

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

@st.cache_resource
def train_model():
    df = pd.read_csv("alphanorm.csv")


    df.dropna(inplace=True)

    
    df['label'] = df['phenotype'].map({'normal': 0, 'alpha carrier': 1})
    df['sex'] = df['sex'].map({'male': 1, 'female': 0})

    X = df.drop(['phenotype', 'label'], axis=1)
    y = df['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_balanced, y_balanced)

    return model, scaler, X.columns


model, scaler, feature_cols = train_model()

st.title("Alpha Thalassemia Detection")

st.write("Upload your CSV file or enter feature values manually.")

uploaded_file = st.file_uploader("Upload CSV file with features", type=["csv"])

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    st.write("Uploaded data preview:")
    st.dataframe(input_df.head())

    missing_cols = [col for col in feature_cols if col not in input_df.columns]
    if missing_cols:
        st.error(f"Missing columns in uploaded CSV: {missing_cols}")
    else:
        
        input_df.dropna(inplace=True)
        input_df['sex'] = input_df['sex'].map({'male': 1, 'female': 0})

        X_input = input_df[feature_cols]
        X_scaled = scaler.transform(X_input)

        preds = model.predict(X_scaled)
        input_df['Prediction'] = np.where(preds == 1, 'Alpha Carrier', 'Normal')

        st.write("Prediction Results:")
        st.dataframe(input_df)

else:
    st.write("Or enter values manually:")

    input_data = {}
    for col in feature_cols:
        if col == 'sex':
            val = st.selectbox(f"{col} (male=1, female=0)", options=[0, 1])
        else:
            val = st.number_input(f"{col}", value=0.0)
        input_data[col] = val

    if st.button("Predict"):
        input_df = pd.DataFrame([input_data])
        X_scaled = scaler.transform(input_df)
        pred = model.predict(X_scaled)[0]
        label = "Alpha Carrier" if pred == 1 else "Normal"
        st.success(f"Prediction: {label}")

