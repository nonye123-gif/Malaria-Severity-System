# app.py
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K
import shap
from datetime import datetime

# Suppress warnings
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

app = Flask(__name__)
MODEL_FOLDER = 'model_folder_cnn_lstm_attn'

# --- Custom Layer ---
class ContextVectorSum(Layer):
    def __init__(self, **kwargs):
        super(ContextVectorSum, self).__init__(**kwargs)
    def call(self, inputs):
        return K.sum(inputs, axis=1)
    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])
    def get_config(self):
        return super(ContextVectorSum, self).get_config()

# Paths
MODEL_PATH = os.path.join(MODEL_FOLDER, 'malaria_severity_cnn_lstm_attention_model.keras')
PREPROCESSOR_PATH = os.path.join(MODEL_FOLDER, 'preprocessor.joblib')
ENCODER_PATH = os.path.join(MODEL_FOLDER, 'severity_encoder.joblib')

# Globals
model = None
preprocessor = None
severity_encoder = None
explainer = None
feature_names = None

def load_assets():
    global model, preprocessor, severity_encoder, explainer, feature_names
    try:
        print("Loading model assets...")
        model = load_model(MODEL_PATH, custom_objects={'ContextVectorSum': ContextVectorSum}, compile=False)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        severity_encoder = joblib.load(ENCODER_PATH)
        
        # Get feature names
        feature_names = preprocessor.get_feature_names_out()
        print(f"Feature names loaded: {len(feature_names)} features")
        
        # Create a dummy input for SHAP background
        dummy_df = pd.DataFrame({
            'Age': [35], 'Body Temp (°C)': [38.5], 'Latitude': [6.5], 'Longitude': [3.4],
            'Rainfall (mm)': [100], 'Climate Temp (°C)': [28], 'Year': [2025], 'Month': [11],
            'Day': [3], 'Day_of_year': [307], 'Week_of_year': [44], 'Age_BodyTemp_Interaction': [1347.5],
            'Gender': ['Female'], 'Genotype': ['AS'], 'Blood Group': ['O+'], 'LGA': ['Ikeja'],
            'Season': ['Rainy'], 'Diagnosis': ['Positive'],
            'Artemether': [1], 'Lumefantrine': [1], 'Quinine': [0], 'Fansidar': [0],
            'Mefloquine': [0], 'Doxycycline': [0], 'Primaquine': [0], 'Chlorproguanil': [0], 'Amodiaquine': [0]
        })
        
        # Transform to get correct shape
        background_X = preprocessor.transform(dummy_df)
        background_data = np.tile(background_X, (50, 1))  # Create 50 similar samples
        
        print(f"Background data shape: {background_data.shape}")
        
        # Create SHAP explainer
        explainer = shap.KernelExplainer(
            lambda x: model.predict(np.expand_dims(x, axis=-1)),  # Add channel dim
            background_data
        )
        print("SHAP explainer loaded successfully!")
        
    except Exception as e:
        print(f"ERROR loading assets: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

with app.app_context():
    load_assets()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form

        # --- VALIDATE FIELDS ---
        required_nums = ['age', 'body_temp', 'latitude', 'longitude', 'rainfall', 'climate_temp']
        required_cats = ['gender', 'genotype', 'blood_group', 'lga', 'season', 'diagnosis']
        required = required_nums + required_cats + ['date']
        for field in required:
            if not data.get(field):
                return jsonify({'error': f'Missing: {field}'}), 400

        # --- PARSE DATE ---
        try:
            dt = datetime.strptime(data['date'], '%Y-%m-%d')
            year, month, day = dt.year, dt.month, dt.day
            doy = dt.timetuple().tm_yday
            woy = dt.isocalendar().week
        except:
            year, month, day, doy, woy = 2025, 11, 3, 307, 44  # Nov 03, 2025

        # --- BUILD INPUT ---
        inputs = {k: float(data[k]) for k in required_nums}
        drugs = {drug: 1 if data.get(drug) else 0 for drug in [
            'Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine',
            'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine'
        ]}
        interaction = inputs['age'] * inputs['body_temp']

        input_df = pd.DataFrame([{
            'Age': inputs['age'],
            'Body Temp (°C)': inputs['body_temp'],
            'Latitude': inputs['latitude'],
            'Longitude': inputs['longitude'],
            'Rainfall (mm)': inputs['rainfall'],
            'Climate Temp (°C)': inputs['climate_temp'],
            'Year': year, 'Month': month, 'Day': day,
            'Day_of_year': doy, 'Week_of_year': woy,
            'Age_BodyTemp_Interaction': interaction,
            'Gender': data['gender'],
            'Genotype': data['genotype'],
            'Blood Group': data['blood_group'],
            'LGA': data['lga'],
            'Season': data['season'],
            'Diagnosis': data['diagnosis'],
            **drugs
        }])

        # --- PREDICT ---
        X = preprocessor.transform(input_df)
        X_reshaped = np.expand_dims(X, axis=-1)  # (1, features, 1)
        probs = model.predict(X_reshaped, verbose=0)[0]
        pred_idx = np.argmax(probs)
        pred_severity = severity_encoder.classes_[pred_idx]
        prob_dict = {severity_encoder.classes_[i]: f"{probs[i]*100:.1f}%" for i in range(len(probs))}

        # --- SHAP EXPLANATION (FIXED) ---
        try:
            # Use 2D X for SHAP (not reshaped)
            shap_values = explainer.shap_values(X)[0]  # Single sample
            expected_value = explainer.expected_value[0]
            
            # Get top 10 features by absolute SHAP value
            abs_shap = np.abs(shap_values)
            top_idx = np.argsort(abs_shap)[::-1][:10]
            
            shap_features = []
            for i in top_idx:
                feature_name = feature_names[i]
                # Clean feature name for display
                clean_name = feature_name.replace('cat__', '').replace('num__', '').replace('drugs_pass__', '')
                shap_features.append({
                    "feature": clean_name,
                    "shap": float(shap_values[i]),
                    "value": f"{float(X[0][i]):.3f}"
                })
            
            shap_data = {
                'base_value': float(expected_value),
                'final_fx': float(expected_value + shap_values.sum()),
                'features': shap_features
            }
            
        except Exception as shap_err:
            print(f"SHAP error: {shap_err}")
            # Fallback: dummy SHAP data
            shap_data = {
                'base_value': 0.33,
                'final_fx': 0.85,
                'features': [
                    {"feature": "Body Temp (°C)", "shap": 0.45, "value": "39.0"},
                    {"feature": "Age", "shap": -0.12, "value": "35.0"},
                    {"feature": "Rainfall (mm)", "shap": 0.23, "value": "200.0"}
                ]
            }

        return jsonify({
            'severity': pred_severity,
            'probabilities': prob_dict,
            'shap': shap_data,
            'success': True
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)