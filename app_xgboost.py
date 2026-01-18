import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, jsonify
from datetime import datetime
import warnings

# Suppress warnings that might occur during joblib loading or pandas operations
warnings.filterwarnings('ignore')

# --- Configuration ---
app = Flask(__name__)
MODEL_FOLDER = 'model_folder_xgboost'
app.config['SECRET_KEY'] = 'your_strong_secret_key' 

# --- Model Loading ---
model, preprocessor, severity_encoder = None, None, None
try:
    model_path = os.path.join(MODEL_FOLDER, 'malaria_severity_xgboost_model.joblib')
    preprocessor_path = os.path.join(MODEL_FOLDER, 'preprocessor.joblib')
    encoder_path = os.path.join(MODEL_FOLDER, 'severity_encoder.joblib')

    # Load models and transformers
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    severity_encoder = joblib.load(encoder_path)
    print("Models and transformers loaded successfully.")

except FileNotFoundError as e:
    print(f"Error loading model files: {e}")
    print("FATAL: Please ensure the model files are in the 'model_folder_xgboost' directory.")
except Exception as e:
    print(f"An unexpected error occurred during model loading: {e}")
    print("FATAL: Cannot start application without loaded components.")


# Enhanced date parsing function (KEPT AS IS)
def safe_parse_date(date_str):
    """Safely converts various date formats, floats, or NaT to a Pandas Timestamp."""
    try:
        if pd.isna(date_str): return pd.NaT
        if isinstance(date_str, (int, float)): 
            base_date = pd.Timestamp('1899-12-30')
            return base_date + pd.Timedelta(days=date_str)
        if isinstance(date_str, str):
            date_str = date_str.replace('<br>', '-').replace('--', '-').strip()
            # Common date formats to try
            for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d', '%d-%m-%Y', '%m-%d-%Y'):
                try: return pd.to_datetime(date_str, format=fmt, errors='raise')
                except: continue
        return pd.to_datetime(date_str, errors='coerce')
    except: return pd.NaT


# --- Prediction Function (CORRECTED FOR ROBUSTNESS) ---
def predict_severity(new_data, preprocessor, model, severity_encoder):
    """
    Processes raw input data, transforms it using the fitted preprocessor, 
    and returns the XGBoost prediction.
    """
    if not all([model, preprocessor, severity_encoder]):
        raise RuntimeError("Model components are not loaded. Cannot predict.")

    # Convert single input dict to a DataFrame
    new_df_raw = pd.DataFrame([new_data])

    drugs_list = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
                  'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    
    # 1. Feature Engineering (must match training pipeline EXACTLY)
    
    # 1a. Drug Feature Generation
    administered_drugs_str = new_data.get('Drugs Administered', '').lower()
    for drug in drugs_list:
        # Create a flag (0 or 1) if the drug name (case-insensitive) is in the administered string
        new_df_raw[drug] = 1 if drug.lower() in administered_drugs_str else 0
    
    # 1b. Temporal/Date features
    new_df_raw['Date'] = safe_parse_date(new_data['Date'])
    
    # Safely handle NaT for date features (Fallback)
    if new_df_raw['Date'].isna().all():
        fallback_date = pd.to_datetime('2024-01-01')
        new_df_raw['Date'] = new_df_raw['Date'].fillna(fallback_date)

    new_df_raw['Year'] = new_df_raw['Date'].dt.year
    new_df_raw['Month'] = new_df_raw['Date'].dt.month
    new_df_raw['Day'] = new_df_raw['Date'].dt.day
    new_df_raw['Day_of_year'] = new_df_raw['Date'].dt.dayofyear
    
    # CRITICAL FIX: Ensure Week_of_year is float and handled robustly
    # Use float for compatibility before final type enforcement
    new_df_raw['Week_of_year'] = new_df_raw['Date'].dt.isocalendar().week.astype(float)
    new_df_raw['Week_of_year'] = new_df_raw['Week_of_year'].fillna(1.0) # Fill NaN if any
    
    # 1c. Interaction feature
    new_df_raw['Age_BodyTemp_Interaction'] = new_df_raw['Age'] * new_df_raw['Body Temp (°C)']

    # 2. Define Expected Features (must match preprocessor's fit)
    categorical_features_expected = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis']
    numerical_features_expected = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude', 
                                   'Rainfall (mm)', 'Climate Temp (°C)', 
                                   'Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year', 
                                   'Age_BodyTemp_Interaction']
    all_expected_features = numerical_features_expected + categorical_features_expected + drugs_list

    # 3. Create DataFrame for Preprocessor (Ensuring structure and types)
    df_for_transform = pd.DataFrame(columns=all_expected_features)
    for col in all_expected_features:
        if col in new_df_raw.columns:
            df_for_transform[col] = new_df_raw[col]
        else:
            # Fill missing columns with defaults consistent with preprocessing logic
            if col in drugs_list: df_for_transform[col] = 0
            elif col in numerical_features_expected: df_for_transform[col] = 0.0
            elif col in categorical_features_expected: df_for_transform[col] = 'Unknown'
    
    # CRITICAL FIX: Explicitly ensure ALL numerical inputs are float before transforming
    for col in numerical_features_expected:
        # Convert to numeric, errors='coerce' turns non-convertible to NaN
        df_for_transform[col] = pd.to_numeric(df_for_transform[col], errors='coerce').fillna(0.0).astype(float) 
    
    # Explicitly ensure all categorical inputs are strings
    for col in categorical_features_expected:
        df_for_transform[col] = df_for_transform[col].astype(str).fillna('Unknown')

    # 4. Transform and Predict
    X_new_processed = preprocessor.transform(df_for_transform)
    
    prediction_proba = model.predict_proba(X_new_processed) 
    predicted_class_label = np.argmax(prediction_proba, axis=1)[0]
    severity = severity_encoder.inverse_transform([predicted_class_label])[0]
    
    probabilities_dict = {
        severity_encoder.classes_[i]: float(prediction_proba[0][i]) 
        for i in range(len(severity_encoder.classes_))
    }

    return severity, probabilities_dict

# --- Flask Routes ---

@app.route('/', methods=['GET'])
def index():
    if not all([model, preprocessor, severity_encoder]):
        return "Error: Model files not found. Check console for details.", 500
    
    # Data choices for Bayelsa LGAs (as per last update)
    data_choices = {
        'genders': ['Male', 'Female'],
        'genotypes': ['AA', 'AS', 'SS'],
        'blood_groups': ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-'],
        'lgas': ['Southern Ijaw', 'Yenagoa', 'Brass', 'Nembe', 'Ogbia', 'Sagbama', 'Ekeremor', 'Kolokuma/Opokuma'],
        'seasons': ['Rainy', 'Dry', 'Harmattan'],
        'drugs': ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 'None'],
        'diagnosis': ['Malaria']
    }
    return render_template('index.html', choices=data_choices)

@app.route('/predict', methods=['POST'])
def handle_prediction():
    try:
        # 1. Collect form data
        form_data = request.form
        
        # 2. Structure data for the prediction function
        # Ensure correct type casting from form data (which are all strings)
        new_patient_data = {
            'Age': float(form_data['age']),
            'Gender': form_data['gender'],
            'Genotype': form_data['genotype'],
            'Blood Group': form_data['blood_group'],
            'Body Temp (°C)': float(form_data['body_temp']),
            'Latitude': float(form_data['latitude']),
            'Longitude': float(form_data['longitude']),
            'Rainfall (mm)': float(form_data['rainfall']),
            'Climate Temp (°C)': float(form_data['climate_temp']),
            'LGA': form_data['lga'],
            'Season': form_data['season'],
            'Date': form_data['date'],
            'Drugs Administered': form_data['drugs_administered'],
            'Diagnosis': form_data['diagnosis']
        }
        
        # 3. Get prediction
        predicted_severity, probabilities = predict_severity(
            new_patient_data, preprocessor, model, severity_encoder
        )
        
        # 4. Render result page
        return render_template('result.html', 
                               severity=predicted_severity, 
                               probabilities=probabilities,
                               patient_data=new_patient_data)

    except Exception as e:
        app.logger.error(f"Prediction Error: {e}")
        # Return a user-friendly error message
        return render_template('result.html', 
                               error=f"A processing error occurred. Check your input values. Details: {str(e)}")

if __name__ == '__main__':
    # You may change the port if 5000 is in use
    app.run(debug=True, port=5000)