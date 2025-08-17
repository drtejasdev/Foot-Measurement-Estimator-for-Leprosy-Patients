
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load saved objects
try:
    kmeans = joblib.load("kmeans_model.joblib")
    scaler = joblib.load("input_scaler.joblib")
    label_encoders = joblib.load("label_encoders.joblib")
    cluster_means = joblib.load("cluster_means.joblib")

    st.success("Models and encoders loaded successfully!")
except FileNotFoundError:
    st.error("One or more saved model files not found. Please check and try again.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred loading models: {e}")
    st.stop()

# --- Load and preprocess data for SHAP background ---
# Removed SHAP related data loading and preprocessing
# --- End of data loading and preprocessing for SHAP ---

# Function to determine complications (copied from notebook)
def complication_from_row(r):
    complications = []

    # WHO baseline
    if r["Grade"] == 1:
        complications.append("Sensory loss (neuropathy)")
    elif r["Grade"] == 2:
        complications.append("Ulcer / Visible deformity")

    # Diabetes
    if str(r["Diabeties"]).lower() in ["yes","y","1","true"]:
        complications.append("Diabetes-associated ulcer risk")

    # Age
    if r["Patient Age"] >= 60:
        complications.append("Elderly-related complication (delayed healing, mobility issue)")

    # Foot-shape anomaly (Assuming this is not directly from input features, so using a placeholder logic for demo)
    # In a real scenario, 'foot_shape_anomaly' would be derived from foot measurements or clinical assessment
    # For this demo, we will not include 'foot_shape_anomaly' logic unless it is a user input or derivable from inputs.
    # if r.get("foot_shape_anomaly",0) == 1:
    #     complications.append("Foot deformity / abnormal biomechanics → plantar ulcer")


    return "; ".join(complications)


# Streamlit UI
st.title("👣 Foot Measurement Estimator for Leprosy Patients") # Updated title

# Collect user input
age = st.number_input("Enter Patient Age", min_value=0, max_value=120, value=50)
gender = st.selectbox("Select Gender", list(label_encoders['Patient Gender'].classes_))
diabeties = st.selectbox("Diabeties Status", list(label_encoders['Diabeties'].classes_))
grade = st.selectbox("Grade of Leprosy", list(label_encoders['Grade'].classes_))


if st.button("Predict and Analyze"):
    try:
        # Create input DataFrame
        input_df = pd.DataFrame({
            'Patient Age': [age],
            'Patient Gender': [gender],
            'Diabeties': [diabeties],
            'Grade': [grade]
        })

        # Encode categorical features
        input_df_encoded = input_df.copy()
        for col in ['Patient Gender', 'Diabeties', 'Grade']:
             le = label_encoders[col]
             input_df_encoded[col] = le.transform(input_df_encoded[col].astype(str))

        # Scale inputs
        input_scaled = scaler.transform(input_df_encoded)

        # Predict cluster
        cluster = kmeans.predict(input_scaled)[0]

        st.markdown(f"### 🧠 Predicted Cluster: {cluster}")

        st.markdown("### 📏 Estimated Average Foot Measurements:")

        cluster_output = cluster_means.loc[cluster][[
            'Length of Foot Right',
            'Length of Foot Left',
            'Ball Girth Right',
            'Ball Girth Left',
            'In Step Right',
            'In Step Left'
        ]]

        st.dataframe(cluster_output.to_frame(name="Average Value"))

        # --- Display Complication Information ---
        st.markdown("### ⚠️ Potential Further Disease Complications:")

        # Apply the complication logic to the single input row
        # Need to use the original input values for the complication function
        complications = complication_from_row(input_df.iloc[0])

        if complications:
            st.write(complications)
        else:
            st.write("Based on the provided information, no immediate complications are predicted according to the defined criteria.")
        # --- End of Complication Display ---


        # Removed SHAP calculation and display
        # --- SHAP Calculation and Display within the Streamlit app ---
        # --- End of SHAP Calculation and Display ---

    except Exception as e:
        st.error(f"Prediction failed: {e}")
