#cnn_lstm_attn.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

# --- Deep Learning and XAI Imports ---
import tensorflow as tf
from tensorflow.keras.layers import Input, Dropout, Conv1D, MaxPooling1D, LSTM, Dense, Flatten, Activation, Multiply, Reshape, Layer
from tensorflow.keras.models import Model 
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
import shap

# Suppress TF warnings
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)
warnings.filterwarnings('ignore')

# --- Custom Layer for Attention Sum ---
class ContextVectorSum(Layer):
    def __init__(self, **kwargs):
        super(ContextVectorSum, self).__init__(**kwargs)

    def call(self, inputs):
        return K.sum(inputs, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])

    def get_config(self):
        return super(ContextVectorSum, self).get_config()

# Folder paths
VISUALIZATION_FOLDER = 'stacked_charts_cnn_lstm_attn'
MODEL_FOLDER = 'model_folder_cnn_lstm_attn'
os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# --- Date Parser ---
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

# --- Load & Preprocess ---
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    print("Dataset Info:")
    print(f"Shape: {df.shape}")
    
    if 'Severity' not in df.columns:
        raise ValueError("The 'Severity' column is missing.")
    
    df['Severity'] = df['Severity'].replace('Mild', 'Low')

    df['Date'] = df['Date'].apply(safe_parse_date)
    mode_date = df['Date'].mode()[0] if not df['Date'].mode().empty else pd.to_datetime('2023-01-01')
    df['Date'] = df['Date'].fillna(mode_date)

    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Day_of_year'] = df['Date'].dt.dayofyear
    df['Week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
    
    plt.figure(figsize=(12, 6))
    df['Year'].value_counts().sort_index().plot(kind='bar')
    plt.title('Case Distribution by Year')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'year_distribution.png'))
    plt.close()
    
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())
    
    drugs = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
             'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    for drug in drugs:
        df[drug] = df['Drugs Administered'].str.contains(drug, case=False, na=False).astype(int)
    
    df['Age_BodyTemp_Interaction'] = df['Age'] * df['Body Temp (°C)']
    leakage_features = ['Outcome', 'Drugs Administered', 'High_Risk_Age', 'Hyperpyrexia', 'Symptom_Score']
    df_processed = df.drop(columns=leakage_features, errors='ignore')

    categorical_features = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis'] 
    numerical_features = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude', 
                          'Rainfall (mm)', 'Climate Temp (°C)', 
                          'Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year',
                          'Age_BodyTemp_Interaction']
    feature_cols_for_model = categorical_features + numerical_features + drugs 

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('drugs_pass', 'passthrough', drugs) 
        ],
        remainder='drop' 
    )
    
    X_sparse = preprocessor.fit_transform(df_processed[feature_cols_for_model])
    X = X_sparse.toarray() if hasattr(X_sparse, 'toarray') else X_sparse
    
    severity_encoder = LabelEncoder()
    df_processed['Severity_encoded'] = severity_encoder.fit_transform(df_processed['Severity'])
    y_labels = df_processed['Severity_encoded'] 
    y = tf.keras.utils.to_categorical(y_labels)

    class_weights_array = compute_class_weight('balanced', classes=np.unique(y_labels), y=y_labels)
    class_weight_dict = dict(enumerate(class_weights_array))
    print(f"\nClass weights: {class_weight_dict}")

    num_feature_names = numerical_features
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    feature_names = np.concatenate([num_feature_names, cat_feature_names, drugs])
    
    plt.figure(figsize=(8, 6))
    sns.countplot(x=df_processed['Severity'], order=severity_encoder.classes_)
    plt.title('Severity Distribution Before SMOTE')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'severity_distribution_before_smote.png'))
    plt.close()
    
    return X, y, y_labels, feature_names, class_weight_dict, preprocessor, severity_encoder

# --- Model ---
def build_cnn_lstm_model(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    x = Conv1D(filters=64, kernel_size=3, activation='relu')(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.3)(x)
    lstm_out = LSTM(100, return_sequences=True)(x)
    lstm_out = Dropout(0.3)(lstm_out)

    # Attention
    attention_weights = Dense(1, activation='tanh')(lstm_out)
    attention_weights = Flatten()(attention_weights)
    attention_weights = Activation('softmax')(attention_weights)
    attention_weights = Reshape((lstm_out.shape[1], 1))(attention_weights)
    context_vector = Multiply()([lstm_out, attention_weights])
    context_vector = ContextVectorSum(name='context_vector_sum')(context_vector)

    outputs = Dense(num_classes, activation='softmax')(context_vector)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model

def train_cnn_lstm_model(X_train, y_train, class_weight_dict):
    input_dim = X_train.shape[1]
    num_classes = y_train.shape[1]
    X_train_reshaped = X_train[..., np.newaxis] 
    input_shape = (input_dim, 1)
    
    model = build_cnn_lstm_model(input_shape, num_classes)
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train_reshaped, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    history = model.fit(
        X_train_part, y_train_part,
        epochs=100, batch_size=32,
        class_weight=class_weight_dict,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping], verbose=1
    )
    
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'cnn_lstm_attention_training_loss.png'))
    plt.close()
    
    return model

# --- Evaluation & Plots ---
def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('True')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'confusion_matrix_cnn_lstm_attention.png'))
    plt.close()

def plot_roc_curves(y_test_one_hot, y_score, classes):
    plt.figure(figsize=(10, 8))
    for i in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_test_one_hot[:, i], y_score[:, i])
        plt.plot(fpr, tpr, label=f'{classes[i]} (AUC = {auc(fpr, tpr):.2f})')
    plt.plot([0, 1], [0, 1], 'k--'); plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curves'); plt.legend()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'roc_curves_cnn_lstm_attention.png'))
    plt.close()

def evaluate_model(model, X_test, y_test, y_test_labels, classes):
    X_test_reshaped = X_test[..., np.newaxis]
    y_pred_proba = model.predict(X_test_reshaped)
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    
    print(classification_report(y_test_labels, y_pred_classes, target_names=classes))
    plot_confusion_matrix(y_test_labels, y_pred_classes, classes)
    plot_roc_curves(y_test, y_pred_proba, classes)

# --- SHAP ---
def explain_predictions_shap(model, X_test, feature_names, severity_encoder):
    print("\n--- SHAP Analysis ---")
    background_data = X_test[np.random.choice(X_test.shape[0], 20, replace=False)]
    X_sample = X_test[np.random.choice(X_test.shape[0], 50, replace=False)]

    def wrapper(x): return model.predict(x[..., np.newaxis])
    explainer = shap.KernelExplainer(wrapper, background_data)
    shap_values = explainer.shap_values(X_sample)

    shap_values_combined = np.stack(shap_values, axis=0)
    shap.summary_plot(shap_values_combined, X_sample, feature_names=feature_names,
                       class_names=severity_encoder.classes_, show=False)
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'shap_summary_plot_attention.png'))
    plt.close()

# --- Main ---
if __name__ == "__main__":
    X, y, y_labels, feature_names, class_weight_dict, preprocessor, severity_encoder = load_and_preprocess_data(
        'complete_malaria_dataset_3000.csv')

    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
        X, y, y_labels, test_size=0.2, random_state=42, stratify=y_labels)

    sm = SMOTE(random_state=42)
    X_train_res, y_train_res_labels = sm.fit_resample(X_train, y_train_labels)
    y_train_res = tf.keras.utils.to_categorical(y_train_res_labels)

    model = train_cnn_lstm_model(X_train_res, y_train_res, class_weight_dict)
    evaluate_model(model, X_test, y_test, y_test_labels, severity_encoder.classes_)
    explain_predictions_shap(model, X_test, feature_names, severity_encoder)

    model.save(os.path.join(MODEL_FOLDER, 'malaria_severity_cnn_lstm_attention_model.keras'))
    joblib.dump(preprocessor, os.path.join(MODEL_FOLDER, 'preprocessor.joblib'))
    joblib.dump(severity_encoder, os.path.join(MODEL_FOLDER, 'severity_encoder.joblib'))
    
    # Save background for SHAP
    joblib.dump(X_train_res[:50], os.path.join(MODEL_FOLDER, 'X_train_background.joblib'))
    print("SHAP background saved!")
    print("Model and assets saved successfully!")