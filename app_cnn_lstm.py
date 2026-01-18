import numpy as np
import pandas as pd
import json
import joblib
import os
import tensorflow as tf
import shap
from flask import Flask, request, jsonify, render_template

# --- MODEL ARTIFACT PATHS ---
MODEL_FOLDER = 'model_folder_cnn_lstm'
MODEL_PATH = os.path.join(MODEL_FOLDER, 'malaria_severity_cnn_lstm_model.keras')
PREPROCESSOR_PATH = os.path.join(MODEL_FOLDER, 'preprocessor.joblib')
ENCODER_PATH = os.path.join(MODEL_FOLDER, 'severity_encoder.joblib')

# --- RAW FEATURE DEFINITIONS (MUST MATCH YOUR TRAINING SCRIPT) ---
NUMERICAL_INPUTS = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude']
CATEGORICAL_INPUTS = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis']
DRUG_INPUTS = [
    'Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
    'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine'
]
# Features defaulted in the backend (not collected from user)
DEFAULTED_NUMERICALS = ['Rainfall (mm)', 'Climate Temp (°C)']

# The columns required by the ColumnTransformer in the exact order specified in your script.
RAW_DF_COLUMNS = (
    CATEGORICAL_INPUTS + 
    NUMERICAL_INPUTS + 
    DEFAULTED_NUMERICALS + 
    ['Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year', 'Age_BodyTemp_Interaction'] +
    DRUG_INPUTS
)


# --- 2. CORE UTILITY FUNCTIONS FROM TRAINING SCRIPT ---

# Enhanced date parsing function (Copied directly from your script)
def safe_parse_date(date_str):
    try:
        if pd.isna(date_str): return pd.NaT
        if isinstance(date_str, (int, float)): 
            base_date = pd.Timestamp('1899-12-30')
            return base_date + pd.Timedelta(days=date_str)
        if isinstance(date_str, str):
            date_str = date_str.replace('<br>', '-').replace('--', '-').strip()
            for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d', '%d-%m-%Y', '%m-%d-%Y'):
                try: return pd.to_datetime(date_str, format=fmt, errors='raise')
                except: continue
        return pd.to_datetime(date_str, errors='coerce')
    except: return pd.NaT


# --- 3. MODEL AND ARTIFACT LOADING ---

def load_artifacts():
    """Loads the Keras model, preprocessor, and label encoder."""
    try:
        # Load the saved CNN-LSTM model
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Loaded Keras model from {MODEL_PATH}")
        
        # Load the preprocessor (ColumnTransformer)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        print(f"Loaded preprocessor from {PREPROCESSOR_PATH}")
        
        # Load the severity encoder (LabelEncoder)
        severity_encoder = joblib.load(ENCODER_PATH)
        print(f"Loaded severity encoder from {ENCODER_PATH}")

        # Extract the post-processed feature names (needed for SHAP)
        # Numerical features + OneHot features + Drug features
        num_feature_names = preprocessor.named_transformers_['num'].get_feature_names_out(NUMERICAL_INPUTS + DEFAULTED_NUMERICALS + ['Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year', 'Age_BodyTemp_Interaction'])
        cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_INPUTS)
        drug_feature_names = DRUG_INPUTS
        
        feature_names = np.concatenate([
            num_feature_names.astype(str),
            cat_feature_names.astype(str),
            np.array(drug_feature_names, dtype=str)
        ])
        
        print(f"Total model features extracted: {len(feature_names)}")
        return model, preprocessor, severity_encoder, feature_names
        
    except Exception as e:
        print(f"FATAL ERROR: Could not load model artifacts. Ensure the '{MODEL_FOLDER}' folder contains all files.")
        print(f"Error details: {e}")
        # Use placeholders if files are missing, allowing the app to run in a mock mode
        class MockModel:
            def predict(self, x): 
                # Mock prediction based on Body Temp
                temp = x[0, 1] 
                if temp >= 38.5: return np.array([[0, 0, 1]]) # Severe
                elif temp >= 37.5: return np.array([[0, 1, 0]]) # Moderate
                else: return np.array([[1, 0, 0]]) # Low
        
        class MockEncoder:
            classes_ = np.array(['Low', 'Moderate', 'Severe'])
            def inverse_transform(self, x): return np.array(['Low', 'Moderate', 'Severe'])[x]

        # Use mock feature names to ensure SHAP doesn't crash
        mock_features = ['Age', 'Body Temp (°C)', 'Latitude'] + [f'Other Feature {i}' for i in range(48)]

        return MockModel(), None, MockEncoder(), mock_features

# Load artifacts globally
cnn_lstm_model, preprocessor, severity_encoder, MODEL_FEATURE_NAMES = load_artifacts()

# --- 4. FLASK APP SETUP ---
app = Flask(__name__)

def run_shap_analysis(X_processed, class_index, explainer, feature_names):
    """
    Runs SHAP KernelExplainer for a single instance on the predicted class.
    
    NOTE: This is adapted from your script's XAI section.
    """
    
    # 1. Define a single-output wrapper for the PREDICTED CLASS only
    def single_output_wrapper(data):
        # Data needs to be reshaped for the CNN-LSTM (samples, features, 1)
        data_reshaped = data[..., np.newaxis]
        # Returns only the probability for the predicted class
        return cnn_lstm_model.predict(data_reshaped)[:, class_index]
    
    # Since we can't load the background data easily here, we use the single instance.
    # In a real deployed environment, you'd use a representative background_data.
    single_explainer = shap.KernelExplainer(
        single_output_wrapper, 
        X_processed 
    )

    # Compute SHAP values for the single instance
    shap_values_instance = single_explainer.shap_values(X_processed)
    
    # The output is a single array of shape (1, features). Flatten to 1D.
    shap_values_for_plot = shap_values_instance.squeeze()
    expected_value = single_explainer.expected_value
    
    # Create the SHAP data structure for the frontend
    shap_data = []
    
    # Create a list of tuples (feature_name, shap_value, feature_value)
    explanation_tuples = list(zip(feature_names, shap_values_for_plot, X_processed.squeeze()))
    
    # Filter and sort by absolute SHAP value (only showing top 10 features for UI)
    explanation_tuples.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for feature_name, shap_value, feature_value in explanation_tuples[:10]:
        shap_data.append({
            'feature': feature_name,
            'value': round(float(feature_value), 4),
            'shap_value': round(float(shap_value), 4)
        })

    return {
        'base_value': round(float(expected_value), 4),
        'final_fx': round(float(expected_value + np.sum(shap_values_for_plot)), 4),
        'features': shap_data
    }


@app.route('/')
def index():
    """Renders the main input page."""
    # Pass necessary feature names and example categorical data to the template
    input_data = {
        'numericals': NUMERICAL_INPUTS,
        'drugs': DRUG_INPUTS,
        # Provide sample/possible values for the select fields
        'gender_options': ['Male', 'Female'],
        'genotype_options': ['AA', 'AS', 'SS'],
        'blood_options': ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-'],
        'season_options': ['Dry', 'Wet'],
        'diagnosis_options': ['P. falciparum', 'P. vivax', 'Mixed'],
        'lga_example': 'Ogbia' # LGA is too varied, use a text field
    }
    return render_template('index.html', input_data=input_data)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to handle prediction and XAI request."""
    data = request.json
    
    try:
        # --- 1. Prepare DataFrame from Raw Inputs (27 Columns) ---
        raw_df_data = {}
        
        # Merge input data (numeric, categorical, drugs)
        for key in NUMERICAL_INPUTS + CATEGORICAL_INPUTS + DRUG_INPUTS:
            raw_df_data[key] = data.get(key)
        
        # Date Processing
        date_raw = data.get('Date')
        parsed_date = safe_parse_date(date_raw)
        
        if pd.isna(parsed_date):
             raise ValueError("Invalid or missing date format provided. Please use YYYY-MM-DD.")
        
        # Calculate Time Features
        raw_df_data['Year'] = parsed_date.year
        raw_df_data['Month'] = parsed_date.month
        raw_df_data['Day'] = parsed_date.day
        raw_df_data['Day_of_year'] = parsed_date.dayofyear
        # FIX: The .week attribute is already an integer, so remove .astype(int)
        raw_df_data['Week_of_year'] = parsed_date.isocalendar().week

        # Calculate Interaction Term
        age = raw_df_data.get('Age', 0)
        temp = raw_df_data.get('Body Temp (°C)', 0)
        raw_df_data['Age_BodyTemp_Interaction'] = age * temp
        
        # Default Numerical Features
        for key in DEFAULTED_NUMERICALS:
            raw_df_data[key] = 0.0

        # Construct DataFrame in the exact order the preprocessor expects
        raw_df = pd.DataFrame([raw_df_data], columns=RAW_DF_COLUMNS)
        
        # --- 2. Transform Data ---
        # FIX: Remove .toarray() because the preprocessor output is already a numpy.ndarray (dense).
        X_processed = preprocessor.transform(raw_df)
        
        # --- 3. Predict ---
        # Reshape data for CNN-LSTM: (samples, features, 1)
        X_reshaped = X_processed[..., np.newaxis] 
        
        # Predict probabilities and classes
        y_pred_proba = cnn_lstm_model.predict(X_reshaped)
        class_index = np.argmax(y_pred_proba, axis=1)[0]
        
        predicted_class = severity_encoder.inverse_transform([class_index])[0]
        confidence = y_pred_proba[0, class_index] * 100
        
        # --- 4. SHAP Explanation ---
        # Use a small background dataset for stability (if not in mock mode)
        shap_plot_data = run_shap_analysis(
            X_processed, 
            class_index, 
            preprocessor, 
            MODEL_FEATURE_NAMES
        )
        
        return jsonify({
            'success': True,
            'results': {
                'prediction': predicted_class,
                'confidence': round(float(confidence), 1),
                'shap_plot_data': shap_plot_data
            }
        })

    except ValueError as ve:
        return jsonify({'success': False, 'error': str(ve)}), 400
    except Exception as e:
        print(f"Prediction/Transformation Error: {e}")
        # If the preprocessor/model is None (due to loading failure), provide a fallback message
        if preprocessor is None:
            err_msg = f"The model failed to load. Running in simulation mode. Error: {e}"
        else:
            err_msg = f"An unexpected error occurred during prediction. Error: {e}"
        return jsonify({'success': False, 'error': err_msg}), 500

if __name__ == '__main__':
    app.run(debug=True)
