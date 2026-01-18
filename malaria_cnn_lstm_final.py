import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
# --- Deep Learning and XAI Imports ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping
import shap

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
warnings.filterwarnings('ignore')

# Define folder paths
VISUALIZATION_FOLDER = 'stacked_charts_cnn_lstm'
MODEL_FOLDER = 'model_folder_cnn_lstm'

# Create folders if they don't exist
os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# Enhanced date parsing function (KEPT AS IS)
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

# Load and preprocess data (KEPT AS IS)
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    print("Dataset Info:")
    print(f"Shape: {df.shape}")
    
    if 'Severity' not in df.columns:
        raise ValueError("The 'Severity' column is missing.")
    
    df['Severity'] = df['Severity'].replace('Mild', 'Low')

    print("\nProcessing dates...")
    df['Date'] = df['Date'].apply(safe_parse_date)
    mode_date = df['Date'].mode()[0] if not df['Date'].mode().empty else pd.to_datetime('2023-01-01')
    df['Date'] = df['Date'].fillna(mode_date)

    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Day_of_year'] = df['Date'].dt.dayofyear
    df['Week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
    
    # Visualization kept minimal for cleaner output
    plt.figure(figsize=(12, 6))
    df['Year'].value_counts().sort_index().plot(kind='bar')
    plt.title('Case Distribution by Year')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'year_distribution.png'))
    plt.close()
    
    print("\nHandling missing values...")
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
            else:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
    
    # Create drug features (KEPT AS IS)
    drugs = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
             'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    
    for drug in drugs:
        df[drug] = df['Drugs Administered'].str.contains(drug, case=False, na=False).astype(int)
    
    df['Age_BodyTemp_Interaction'] = df['Age'] * df['Body Temp (°C)']

    # Data Leakage Prevention 
    leakage_features = ['Outcome', 'Drugs Administered', 'High_Risk_Age', 'Hyperpyrexia', 'Symptom_Score']
    df_processed = df.drop(columns=leakage_features, errors='ignore')

    # Define features for preprocessing
    categorical_features = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis'] 
    numerical_features = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude', 
                          'Rainfall (mm)', 'Climate Temp (°C)', 
                          'Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year',
                          'Age_BodyTemp_Interaction']
    
    feature_cols_for_model = categorical_features + numerical_features + drugs 

    # Create a robust preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('drugs_pass', 'passthrough', drugs) 
        ],
        remainder='drop' 
    )
    
    # Apply preprocessing
    X_sparse = preprocessor.fit_transform(df_processed[feature_cols_for_model])
    X = X_sparse.toarray() if hasattr(X_sparse, 'toarray') else X_sparse # Convert to dense array
    
    severity_encoder = LabelEncoder()
    df_processed['Severity_encoded'] = severity_encoder.fit_transform(df_processed['Severity'])
    y_labels = df_processed['Severity_encoded'] 
    
    # One-hot encode targets for CNN-LSTM
    y = tf.keras.utils.to_categorical(y_labels)

    # Calculate class weights 
    class_weights_array = compute_class_weight('balanced', classes=np.unique(y_labels), y=y_labels)
    class_weight_dict = dict(enumerate(class_weights_array))
    print(f"\nClass weights: {class_weight_dict}")

    # Get feature names after one-hot encoding
    num_feature_names = numerical_features
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    drug_feature_names_processed = drugs 
    
    feature_names = np.concatenate([
        np.array(num_feature_names, dtype=str),
        cat_feature_names.astype(str),
        np.array(drug_feature_names_processed, dtype=str)
    ])
    
    # Visualize class distribution before SMOTE
    plt.figure(figsize=(8, 6))
    sns.countplot(x=df_processed['Severity'], order=severity_encoder.classes_)
    plt.title('Severity Distribution Before SMOTE')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'severity_distribution_before_smote.png'))
    plt.close()
    
    return X, y, y_labels, feature_names, class_weight_dict, preprocessor, severity_encoder

# --- Deep Learning Model ---
def build_cnn_lstm_model(input_shape, num_classes):
    """Builds a 1D CNN-LSTM model for tabular data."""
    model = Sequential([
        # CNN layer to capture local patterns across features
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        
        # LSTM layer to learn dependencies across the downsampled feature vector
        LSTM(100, return_sequences=False),
        Dropout(0.3),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def train_cnn_lstm_model(X_train, y_train, class_weight_dict):
    input_dim = X_train.shape[1]
    num_classes = y_train.shape[1]
    
    # Reshape data for CNN-LSTM: (samples, timesteps, features)
    X_train_reshaped = X_train[..., np.newaxis] 
    input_shape = (input_dim, 1) # (features, 1)
    
    model = build_cnn_lstm_model(input_shape, num_classes)
    
    # Split data for early stopping validation
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train_reshaped, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    # Train the model
    history = model.fit(
        X_train_part, y_train_part,
        epochs=100,
        batch_size=32,
        class_weight=class_weight_dict,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Save training plot
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'cnn_lstm_training_loss.png'))
    plt.close()
    
    return model

# Plot confusion matrix (ADAPTED)
def plot_confusion_matrix(y_true, y_pred, classes, model_type="CNN-LSTM"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix ({model_type})')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'confusion_matrix_cnn_lstm.png'))
    plt.close()
    print("Visualization saved: confusion_matrix_cnn_lstm.png")
    
# Plot ROC curves (KEPT AS IS)
def plot_roc_curves(y_test_one_hot, y_score, classes, model_type="CNN-LSTM"):
    plt.figure(figsize=(10, 8))
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    n_classes = len(classes)
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_one_hot[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    colors = ['blue', 'red', 'green']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{classes[i]} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Multi-class ROC Curves ({model_type})')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'roc_curves_cnn_lstm.png'))
    plt.close()
    print("Visualization saved: roc_curves_cnn_lstm.png")

# Plot Precision-Recall curves (KEPT AS IS)
def plot_pr_curves(y_test_one_hot, y_score, classes, model_type="CNN-LSTM"):
    plt.figure(figsize=(10, 8))
    precision = dict()
    recall = dict()
    average_precision = dict()
    n_classes = len(classes)
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_test_one_hot[:, i], y_score[:, i])
        average_precision[i] = auc(recall[i], precision[i])
    
    colors = ['blue', 'red', 'green']
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                 label=f'{classes[i]} (AP = {average_precision[i]:.2f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curves ({model_type})')
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'pr_curves_cnn_lstm.png'))
    plt.close()
    print("Visualization saved: pr_curves_cnn_lstm.png")

# NEW FUNCTION: Calculate global metrics with confidence intervals
def calculate_global_metrics(y_true, y_pred, y_score, classes, model_name="CNN-LSTM"):
    """
    Calculate global precision, recall, F1-score, and AUC with confidence intervals
    using both micro and macro averaging methods.
    """
    print("\n" + "="*80)
    print("GLOBAL MODEL METRICS (Independent of Classification Report)")
    print("="*80)
    
    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Global Accuracy
    global_accuracy = accuracy_score(y_true, y_pred)
    
    # ------------------- Micro Average -------------------
    print("\n📊 MICRO AVERAGE (Sample-wise):")
    print("-"*50)
    
    # Flatten all predictions for micro averaging
    y_true_micro = []
    y_pred_micro = []
    
    for i in range(len(classes)):
        y_true_binary = (y_true == i).astype(int)
        y_pred_binary = (y_pred == i).astype(int)
        y_true_micro.extend(y_true_binary)
        y_pred_micro.extend(y_pred_binary)
    
    # Micro precision, recall, F1
    micro_precision = precision_score(y_true_micro, y_pred_micro, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_micro, y_pred_micro, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_micro, y_pred_micro, average='micro', zero_division=0)
    
    # Micro AUC (One-vs-Rest)
    micro_auc = roc_auc_score(tf.keras.utils.to_categorical(y_true, num_classes=len(classes)), 
                              y_score, average='micro', multi_class='ovr')
    
    print(f"Micro Precision: {micro_precision:.4f}")
    print(f"Micro Recall:    {micro_recall:.4f}")
    print(f"Micro F1-Score:  {micro_f1:.4f}")
    print(f"Micro AUC:       {micro_auc:.4f}")
    
    # ------------------- Macro Average -------------------
    print("\n📊 MACRO AVERAGE (Class-wise):")
    print("-"*50)
    
    # Calculate per-class metrics
    class_metrics = []
    for i, class_name in enumerate(classes):
        y_true_binary = (y_true == i).astype(int)
        y_pred_binary = (y_pred == i).astype(int)
        
        precision_i = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall_i = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1_i = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # AUC for this class
        if len(np.unique(y_score[:, i])) > 1:
            auc_i = roc_auc_score(y_true_binary, y_score[:, i])
        else:
            auc_i = np.nan
        
        class_metrics.append({
            'class': class_name,
            'precision': precision_i,
            'recall': recall_i,
            'f1': f1_i,
            'auc': auc_i
        })
    
    # Calculate macro averages
    macro_precision = np.mean([m['precision'] for m in class_metrics if not np.isnan(m['precision'])])
    macro_recall = np.mean([m['recall'] for m in class_metrics if not np.isnan(m['recall'])])
    macro_f1 = np.mean([m['f1'] for m in class_metrics if not np.isnan(m['f1'])])
    
    # Macro AUC using One-vs-Rest
    macro_auc = roc_auc_score(tf.keras.utils.to_categorical(y_true, num_classes=len(classes)), 
                              y_score, average='macro', multi_class='ovr')
    
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1-Score:  {macro_f1:.4f}")
    print(f"Macro AUC:       {macro_auc:.4f}")
    
    # ------------------- Weighted Average -------------------
    print("\n📊 WEIGHTED AVERAGE (Class-size weighted):")
    print("-"*50)
    
    # Get class frequencies for weighting
    class_counts = np.bincount(y_true)
    class_weights = class_counts / len(y_true)
    
    weighted_precision = np.average([m['precision'] for m in class_metrics if not np.isnan(m['precision'])], 
                                    weights=class_weights)
    weighted_recall = np.average([m['recall'] for m in class_metrics if not np.isnan(m['recall'])], 
                                 weights=class_weights)
    weighted_f1 = np.average([m['f1'] for m in class_metrics if not np.isnan(m['f1'])], 
                             weights=class_weights)
    weighted_auc = roc_auc_score(tf.keras.utils.to_categorical(y_true, num_classes=len(classes)), 
                                 y_score, average='weighted', multi_class='ovr')
    
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print(f"Weighted F1-Score:  {weighted_f1:.4f}")
    print(f"Weighted AUC:       {weighted_auc:.4f}")
    
    # ------------------- Confidence Intervals (Bootstrapping) -------------------
    print("\n📊 CONFIDENCE INTERVALS (95% via Bootstrapping, n=500):")
    print("-"*50)
    
    def bootstrap_metric(metric_func, y_true, y_pred, y_score, n_bootstrap=500):
        """Calculate bootstrap confidence intervals for a metric."""
        n_samples = len(y_true)
        metrics = []
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            metric_val = metric_func(y_true[indices], y_pred[indices], y_score[indices])
            metrics.append(metric_val)
        
        lower = np.percentile(metrics, 2.5)
        upper = np.percentile(metrics, 97.5)
        mean = np.mean(metrics)
        std = np.std(metrics)
        
        return mean, std, lower, upper
    
    # Helper functions for bootstrapping
    def calc_macro_precision(y_true, y_pred, y_score):
        precision_scores = []
        for i in range(len(classes)):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)
            prec = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            if not np.isnan(prec):
                precision_scores.append(prec)
        return np.mean(precision_scores) if precision_scores else np.nan
    
    def calc_macro_recall(y_true, y_pred, y_score):
        recall_scores = []
        for i in range(len(classes)):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)
            rec = recall_score(y_true_binary, y_pred_binary, zero_division=0)
            if not np.isnan(rec):
                recall_scores.append(rec)
        return np.mean(recall_scores) if recall_scores else np.nan
    
    def calc_macro_f1(y_true, y_pred, y_score):
        f1_scores = []
        for i in range(len(classes)):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)
            f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            if not np.isnan(f1):
                f1_scores.append(f1)
        return np.mean(f1_scores) if f1_scores else np.nan
    
    def calc_macro_auc(y_true, y_pred, y_score):
        y_true_cat = tf.keras.utils.to_categorical(y_true, num_classes=len(classes))
        return roc_auc_score(y_true_cat, y_score, average='macro', multi_class='ovr')
    
    # Calculate bootstrap CIs
    print("Calculating bootstrap confidence intervals...")
    
    # Macro Precision CI
    prec_mean, prec_std, prec_lower, prec_upper = bootstrap_metric(
        calc_macro_precision, y_true, y_pred, y_score, n_bootstrap=500
    )
    print(f"Macro Precision: {prec_mean:.4f} ± {prec_std:.4f} [{prec_lower:.4f}, {prec_upper:.4f}]")
    
    # Macro Recall CI
    rec_mean, rec_std, rec_lower, rec_upper = bootstrap_metric(
        calc_macro_recall, y_true, y_pred, y_score, n_bootstrap=500
    )
    print(f"Macro Recall:    {rec_mean:.4f} ± {rec_std:.4f} [{rec_lower:.4f}, {rec_upper:.4f}]")
    
    # Macro F1 CI
    f1_mean, f1_std, f1_lower, f1_upper = bootstrap_metric(
        calc_macro_f1, y_true, y_pred, y_score, n_bootstrap=500
    )
    print(f"Macro F1-Score:  {f1_mean:.4f} ± {f1_std:.4f} [{f1_lower:.4f}, {f1_upper:.4f}]")
    
    # Macro AUC CI
    auc_mean, auc_std, auc_lower, auc_upper = bootstrap_metric(
        calc_macro_auc, y_true, y_pred, y_score, n_bootstrap=500
    )
    print(f"Macro AUC:       {auc_mean:.4f} ± {auc_std:.4f} [{auc_lower:.4f}, {auc_upper:.4f}]")
    
    # ------------------- Summary Statistics -------------------
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)
    
    summary_stats = {
        'Global Accuracy': global_accuracy,
        'Micro Precision': micro_precision,
        'Micro Recall': micro_recall,
        'Micro F1-Score': micro_f1,
        'Micro AUC': micro_auc,
        'Macro Precision': macro_precision,
        'Macro Recall': macro_recall,
        'Macro F1-Score': macro_f1,
        'Macro AUC': macro_auc,
        'Weighted Precision': weighted_precision,
        'Weighted Recall': weighted_recall,
        'Weighted F1-Score': weighted_f1,
        'Weighted AUC': weighted_auc
    }
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(list(summary_stats.items()), columns=['Metric', 'Value'])
    
    # Print summary table
    print("\n{:<25} {:<10}".format('Metric', 'Value'))
    print("-"*35)
    for metric, value in summary_stats.items():
        print("{:<25} {:<10.4f}".format(metric, value))
    
    # Save summary to CSV
    summary_df.to_csv(os.path.join(VISUALIZATION_FOLDER, f'global_metrics_summary_{model_name}.csv'), index=False)
    print(f"\n✅ Global metrics summary saved to: global_metrics_summary_{model_name}.csv")
    
    # Visualize global metrics
    plt.figure(figsize=(12, 8))
    metrics_to_plot = ['Global Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-Score', 'Macro AUC']
    values_to_plot = [summary_stats[m] for m in metrics_to_plot]
    
    bars = plt.bar(metrics_to_plot, values_to_plot, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6B8F71'])
    plt.ylim([0, 1.1])
    plt.title(f'Global Model Performance Metrics - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Score', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'global_metrics_chart_{model_name}.png'), dpi=300)
    plt.close()
    print(f"✅ Global metrics chart saved to: global_metrics_chart_{model_name}.png")
    
    return summary_stats

# NEW FUNCTION: Plot comprehensive metrics bar chart
def plot_metrics_comparison(y_true, y_pred, y_score, classes, model_name="CNN-LSTM"):
    """
    Create a comprehensive bar chart comparing all performance metrics:
    Accuracy, Precision, Recall, F1-Score, and AUC
    """
    
    # Calculate metrics for each class
    metrics_dict = {}
    
    # Calculate overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    metrics_dict['Overall'] = {
        'Accuracy': accuracy,
        'Precision': np.nan,
        'Recall': np.nan,
        'F1-Score': np.nan,
        'AUC': np.nan
    }
    
    # Calculate class-wise metrics
    for i, class_name in enumerate(classes):
        # For binary metrics per class
        y_true_binary = (y_true == i).astype(int)
        y_pred_binary = (y_pred == i).astype(int)
        
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # Calculate AUC for this class
        if len(np.unique(y_score[:, i])) > 1:
            auc_score = roc_auc_score(y_true_binary, y_score[:, i])
        else:
            auc_score = np.nan
        
        metrics_dict[class_name] = {
            'Accuracy': np.nan,  # Accuracy is not defined per class
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'AUC': auc_score
        }
    
    # Calculate macro averages (excluding 'Overall')
    macro_metrics = {}
    for metric in ['Precision', 'Recall', 'F1-Score', 'AUC']:
        values = [metrics_dict[cls][metric] for cls in classes 
                 if not np.isnan(metrics_dict[cls][metric])]
        if values:
            macro_metrics[metric] = np.mean(values)
        else:
            macro_metrics[metric] = np.nan
    
    metrics_dict['Macro Avg'] = {
        'Accuracy': accuracy,  # Use overall accuracy
        'Precision': macro_metrics.get('Precision', np.nan),
        'Recall': macro_metrics.get('Recall', np.nan),
        'F1-Score': macro_metrics.get('F1-Score', np.nan),
        'AUC': macro_metrics.get('AUC', np.nan)
    }
    
    # Prepare data for plotting
    categories = ['Overall'] + list(classes) + ['Macro Avg']
    metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    
    # Create DataFrame for easier plotting
    metrics_df = pd.DataFrame(index=categories, columns=metrics_list)
    for cat in categories:
        for metric in metrics_list:
            metrics_df.loc[cat, metric] = metrics_dict[cat][metric]
    
    # Convert to float
    metrics_df = metrics_df.astype(float)
    
    # Create the bar chart
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Set width of bars
    bar_width = 0.15
    x = np.arange(len(categories))
    
    # Colors for different metrics
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6B8F71']
    
    # Plot bars for each metric
    for i, metric in enumerate(metrics_list):
        bars = ax.bar(x + i * bar_width, metrics_df[metric].values, 
                     width=bar_width, label=metric, color=colors[i])
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Customize the chart
    ax.set_xlabel('Category', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Performance Metrics Comparison - {model_name}', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x + bar_width * 2)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_ylim([0, 1.1])
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add a table with the metrics for reference
    cell_text = []
    for cat in categories:
        row = [f"{metrics_df.loc[cat, metric]:.3f}" if not np.isnan(metrics_df.loc[cat, metric]) 
               else "N/A" for metric in metrics_list]
        cell_text.append(row)
    
    table = plt.table(cellText=cell_text,
                     rowLabels=categories,
                     colLabels=metrics_list,
                     loc='bottom',
                     bbox=[0, -0.5, 1, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.4)
    
    # Save the figure
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'metrics_comparison_{model_name.lower().replace("-", "_")}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved: metrics_comparison_{model_name.lower().replace('-', '_')}.png")
    
    # Print summary statistics
    print(f"\n📊 Performance Metrics Summary ({model_name}):")
    print("="*60)
    print(f"{'Category':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC':<10}")
    print("-"*60)
    for cat in categories:
        acc = f"{metrics_df.loc[cat, 'Accuracy']:.3f}" if not np.isnan(metrics_df.loc[cat, 'Accuracy']) else "N/A"
        prec = f"{metrics_df.loc[cat, 'Precision']:.3f}" if not np.isnan(metrics_df.loc[cat, 'Precision']) else "N/A"
        rec = f"{metrics_df.loc[cat, 'Recall']:.3f}" if not np.isnan(metrics_df.loc[cat, 'Recall']) else "N/A"
        f1 = f"{metrics_df.loc[cat, 'F1-Score']:.3f}" if not np.isnan(metrics_df.loc[cat, 'F1-Score']) else "N/A"
        auc_val = f"{metrics_df.loc[cat, 'AUC']:.3f}" if not np.isnan(metrics_df.loc[cat, 'AUC']) else "N/A"
        print(f"{cat:<15} {acc:<10} {prec:<10} {rec:<10} {f1:<10} {auc_val:<10}")
    
    return metrics_df

# Evaluate model (ADAPTED for Deep Learning)
def evaluate_model(model, X_test, y_test_one_hot, y_test_labels, severity_classes, model_type="CNN-LSTM"):
    # Reshape X_test for the model
    X_test_reshaped = X_test[..., np.newaxis]
    
    # Predict probabilities and classes
    y_pred_proba = model.predict(X_test_reshaped, verbose=0)
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    
    print(f"\nClassification Report ({model_type}):")
    print(classification_report(y_test_labels, y_pred_classes, 
                                target_names=severity_classes))
    
    plot_confusion_matrix(y_test_labels, y_pred_classes, severity_classes, model_type)
    plot_roc_curves(y_test_one_hot, y_pred_proba, severity_classes, model_type)
    plot_pr_curves(y_test_one_hot, y_pred_proba, severity_classes, model_type)
    
    # NEW: Calculate comprehensive global metrics
    print(f"\n{'='*80}")
    print(f"COMPREHENSIVE GLOBAL METRICS EVALUATION")
    print(f"{'='*80}")
    
    # Call the global metrics calculation
    global_metrics = calculate_global_metrics(
        y_test_labels, y_pred_classes, y_pred_proba, 
        severity_classes, model_name=model_type
    )
    
    # NEW: Add comprehensive metrics comparison
    print(f"\nGenerating comprehensive metrics comparison for {model_type}...")
    metrics_df = plot_metrics_comparison(
        y_test_labels, y_pred_classes, y_pred_proba, 
        severity_classes, model_name=model_type
    )
    
    return metrics_df, global_metrics

# --- XAI (SHAP) Analysis ---
def explain_predictions_shap(model, X_test, feature_names, severity_encoder):
    """
    Computes and plots SHAP values using KernelExplainer, forcing explanation
    per class to avoid dimension mismatch errors.
    """
    print("\n--- Generating SHAP Explanations (XAI) using KernelExplainer (Class-Specific) ---")
    
    X_test_2d = X_test # X_test is already 2D (samples, features)

    # Use a small, representative subset of the test data as the background dataset
    background_indices = np.random.choice(X_test_2d.shape[0], 20, replace=False)
    background_data = X_test_2d[background_indices]
    
    # Use a small random sample for computing the actual SHAP values
    sample_indices = np.random.choice(X_test_2d.shape[0], 50, replace=False)
    X_sample_for_shap = X_test_2d[sample_indices]

    # --- 1. Compute SHAP Values for ALL Classes (required for summary plot) ---
    # The primary wrapper returns probabilities for all 3 classes (3D model output)
    def multi_output_wrapper(data):
        return model.predict(data[..., np.newaxis], verbose=0)

    print("Computing SHAP values for 50 samples (Summary Plot)...")
    multi_explainer = shap.KernelExplainer(
        multi_output_wrapper, 
        background_data 
    )
    
    # shap_values_list is a list of 3 arrays: [Array(50, 51), Array(50, 51), Array(50, 51)]
    # Use l1_reg="aic" for slightly optimized KernelExplainer performance
    shap_values_list = multi_explainer.shap_values(X_sample_for_shap, l1_reg="aic")
    
    
    # --- 2. Plot SHAP summary (Global Feature Importance) ---
    
    # CRITICAL FIX: Combine the list of SHAP arrays into one 3D array for plotting.
    # This forces the structure expected by the summary_plot function: (n_classes, n_samples, n_features)
    try:
        shap_values_combined = np.stack(shap_values_list, axis=0)
        
        # Use the combined array for the Summary Plot
        shap.summary_plot(
            shap_values_combined, 
            X_sample_for_shap, 
            feature_names=feature_names, 
            class_names=severity_encoder.classes_, 
            show=False
        )
        plt.title('SHAP Multi-Class Summary Plot (Global Feature Importance)')
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'shap_summary_plot.png'))
        plt.close()
        print("Visualization saved: shap_summary_plot.png")
        
    except ValueError as e:
        # This block executes if stacking fails (though it shouldn't now)
        print(f"FATAL: Failed to stack SHAP values for summary plot: {e}")
        print("Summary plot skipped.")
        
    
    # --- 3. Compute and Plot Force Plot (Local Explanation) ---
    sample_index = 0
    X_single_sample_2d = X_test_2d[sample_index:sample_index+1]
    
    # Get the predicted class index using the multi-output wrapper
    predicted_proba = multi_output_wrapper(X_single_sample_2d)
    class_index = np.argmax(predicted_proba)
    predicted_class_name = severity_encoder.classes_[class_index]
    
    print(f"\nSHAP Force Plot for Sample {sample_index} (Predicted Class: {predicted_class_name})")
    
    # Define a single-output wrapper for the PREDICTED CLASS only
    def single_output_wrapper(data):
        # Returns only the probability for the predicted class
        return model.predict(data[..., np.newaxis], verbose=0)[:, class_index]
    
    # Initialize a new explainer specific to the predicted class
    single_explainer = shap.KernelExplainer(
        single_output_wrapper, 
        background_data 
    )

    # Compute SHAP values for the single instance using the single-output explainer
    # shap_values_instance is now a single array of shape (1, features)
    shap_values_instance = single_explainer.shap_values(X_single_sample_2d)
    
    # The output is a single array of shape (1, features). Use squeeze() to flatten to 1D.
    shap_values_for_plot = shap_values_instance.squeeze()
    
    # Get the expected value (base value) from the single explainer
    expected_value = single_explainer.expected_value
    
    # Plotting requires the single SHAP array and the input vector
    shap.force_plot(
        expected_value, 
        shap_values_for_plot, 
        X_test_2d[sample_index], 
        feature_names=feature_names,
        matplotlib=True,
        show=False
    )
    plt.title(f'SHAP Force Plot for Sample {sample_index} ({predicted_class_name})')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'shap_force_plot_sample.png'))
    plt.close()
    print("Visualization saved: shap_force_plot_sample.png")

    print("SHAP analysis complete.")
    
# Main execution
if __name__ == "__main__":
    print("Starting malaria severity prediction pipeline (CNN-LSTM Classifier with SHAP)...")
    print("="*60)
    
    X, y, y_labels, feature_names, class_weight_dict, preprocessor, severity_encoder = \
        None, None, None, None, None, None, None

    try:
        print("\nLoading and preprocessing data...")
        # NOTE: You must have 'complete_malaria_dataset_3000.csv' in the 'model_folder' directory
        X, y, y_labels, feature_names, class_weight_dict, preprocessor, severity_encoder = load_and_preprocess_data(
            'complete_malaria_dataset_3000.csv')
        
        print(f"Data shape after preprocessing (2D): {X.shape}")
    except Exception as e:
        print(f"Error during data loading: {e}")
        import traceback
        traceback.print_exc()
        print("\nProgram terminated due to errors during data loading.")
        exit()

    print("\nSplitting data...")
    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
        X, y, y_labels, test_size=0.2, random_state=42, stratify=y_labels
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    print("\nApplying SMOTE to training data...")
    # NOTE: SMOTE is applied to 2D data (X_train) and 1D labels (y_train_labels)
    # We will need to re-one-hot-encode the labels after SMOTE
    sm = SMOTE(random_state=42) 
    X_train_res, y_train_res_labels = sm.fit_resample(X_train, y_train_labels)
    
    # Re-one-hot encode the resampled labels
    y_train_res = tf.keras.utils.to_categorical(y_train_res_labels)
    
    print(f"Train shape after SMOTE: {X_train_res.shape}, {y_train_res.shape}")

    # Visualize class distribution after SMOTE
    plt.figure(figsize=(8, 6))
    sns.countplot(x=severity_encoder.inverse_transform(y_train_res_labels), 
                  order=severity_encoder.classes_)
    plt.title('Severity Distribution After SMOTE')
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'severity_distribution_after_smote.png'))
    plt.close()
    print("Visualization saved: severity_distribution_after_smote.png")

    # --- Build and Train CNN-LSTM Model ---
    print("\n--- Building and Training CNN-LSTM Model ---")
    cnn_lstm_model = train_cnn_lstm_model(X_train_res, y_train_res, class_weight_dict)
    print("CNN-LSTM training complete.")
    
    print("\nEvaluating the CNN-LSTM model...")
    severity_classes = severity_encoder.classes_
    metrics_df, global_metrics = evaluate_model(cnn_lstm_model, X_test, y_test, y_test_labels, severity_classes, model_type="CNN-LSTM") 

    # --- XAI Integration ---
    explain_predictions_shap(cnn_lstm_model, X_test, feature_names, severity_encoder)

    # Save the model
    cnn_lstm_model.save(os.path.join(MODEL_FOLDER, 'malaria_severity_cnn_lstm_model.keras'))
    joblib.dump(preprocessor, os.path.join(MODEL_FOLDER, 'preprocessor.joblib'))
    joblib.dump(severity_encoder, os.path.join(MODEL_FOLDER, 'severity_encoder.joblib'))
    print(f"\nSaved CNN-LSTM model, preprocessor, and encoder to '{MODEL_FOLDER}'")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    # Final summary display
    print("\n" + "="*80)
    print("FINAL MODEL PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Metric':<25} {'Value':<10}")
    print("-"*35)
    key_metrics = ['Global Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-Score', 'Macro AUC']
    for metric in key_metrics:
        print(f"{metric:<25} {global_metrics.get(metric, 'N/A'):<10.4f}")
    print("="*80)