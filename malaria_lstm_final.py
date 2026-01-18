import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout, LayerNormalization, Attention, Reshape
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from imblearn.over_sampling import SMOTE
import joblib
import os
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Define folder paths
VISUALIZATION_FOLDER = 'stacked_charts'
MODEL_FOLDER = 'model_folder'

# Create folders if they don't exist
os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# Enhanced date parsing function (copied from dataset generation for consistency)
def safe_parse_date(date_str):
    try:
        if pd.isna(date_str):
            return pd.NaT
        
        if isinstance(date_str, (int, float)):
            base_date = pd.Timestamp('1899-12-30')
            return base_date + pd.Timedelta(days=date_str)
        
        if isinstance(date_str, str):
            date_str = date_str.replace('<br>', '-').replace('--', '-').strip()
            
            for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d', '%d-%m-%Y', '%m-%d-%Y'):
                try:
                    return pd.to_datetime(date_str, format=fmt, errors='raise')
                except:
                    continue
        
        return pd.to_datetime(date_str, errors='coerce')
    except:
        return pd.NaT

# Load and preprocess data with robust date handling and visualizations
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    
    print("Dataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    if 'Severity' not in df.columns:
        raise ValueError(
            "The 'Severity' column is missing from the dataset. "
            "Please ensure your CSV file contains a column named 'Severity' "
            "for the target variable."
        )
    
    # Replace 'Mild' with 'Low' to ensure consistency with dataset generation
    df['Severity'] = df['Severity'].replace('Mild', 'Low')

    if df['Severity'].isnull().all():
        raise ValueError(
            "The 'Severity' column contains only missing values after preprocessing. "
            "Cannot encode an empty target variable."
        )
    
    print("\nProcessing dates...")
    df['Date'] = df['Date'].apply(safe_parse_date)
    
    invalid_dates = df[df['Date'].isna()]
    print(f"Found {len(invalid_dates)} rows with invalid dates")
    
    if not invalid_dates.empty:
        print("Sample of rows with invalid dates:")
        print(invalid_dates[['Patient ID', 'Date']].head())
        
        # Fill invalid dates with mode, but only if there are valid dates to compute mode from
        if not df['Date'].mode().empty:
            mode_date = df['Date'].mode()[0]
            print(f"\nFilling invalid dates with: {mode_date}")
            df['Date'] = df['Date'].fillna(mode_date)
        else:
            print("\nNo valid dates to compute mode. Dropping rows with invalid dates.")
            df.dropna(subset=['Date'], inplace=True) # Drop if no mode can be found

    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Day_of_year'] = df['Date'].dt.dayofyear
    df['Week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
    
    # Visualize date distribution
    plt.figure(figsize=(12, 6))
    df['Year'].value_counts().sort_index().plot(kind='bar')
    plt.title('Case Distribution by Year')
    plt.xlabel('Year')
    plt.ylabel('Number of Cases')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'year_distribution.png'))
    plt.close()
    print("Visualization saved: year_distribution.png")
    
    print("\nHandling missing values...")
    missing_report = df.isnull().sum()
    print("Missing values per column:")
    print(missing_report[missing_report > 0])
    
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                print(f"Filled missing {col} with mode: {mode_val}")
            else:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f"Filled missing {col} with median: {median_val}")
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title('Missing Values After Handling')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'missing_values_after.png'))
    plt.close()
    print("Visualization saved: missing_values_after.png")
    
    # Create drug features (still needed for the model input)
    drugs = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
             'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    
    print("\nCreating drug features...")
    for drug in drugs:
        df[drug] = df['Drugs Administered'].str.contains(drug, case=False, na=False).astype(int)
        print(f"- Created {drug} feature: {df[drug].sum()} cases")
    
    df['Age_BodyTemp_Interaction'] = df['Age'] * df['Body Temp (°C)']
    print(f"- Created Age_BodyTemp_Interaction feature.")

    # --- Data Leakage Prevention ---
    # Features to be removed to avoid data leakage
    leakage_features = ['Outcome', 'Drugs Administered', 'High_Risk_Age', 'Hyperpyrexia']
    
    # If 'Symptom_Score' is still present in the loaded CSV (e.g., from older data), remove it
    if 'Symptom_Score' in df.columns:
        leakage_features.append('Symptom_Score')
        print("Warning: 'Symptom_Score' found in input data and will be removed to prevent leakage.")

    # Drop leakage features from the DataFrame
    df_processed = df.drop(columns=leakage_features, errors='ignore')
    print(f"Removed leakage features: {leakage_features}")

    # Define features for preprocessing (excluding leakage features)
    # Diagnosis is kept as it's consistently 'Malaria' in the generated data
    categorical_features = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis'] 
    numerical_features = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude', 
                          'Rainfall (mm)', 'Climate Temp (°C)', 
                          'Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year',
                          'Age_BodyTemp_Interaction']
    
    # Ensure drug features are added to the list of features for the model,
    # but the original 'Drugs Administered' column is dropped.
    feature_cols_for_model = categorical_features + numerical_features + drugs 

    # Create a robust preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('drugs_pass', 'passthrough', drugs) # Pass through the newly created drug binary features
        ],
        remainder='drop' # Drop any other columns not specified
    )
    
    # Apply preprocessing
    X = preprocessor.fit_transform(df_processed[feature_cols_for_model])
    
    severity_encoder = LabelEncoder()
    df_processed['Severity_encoded'] = severity_encoder.fit_transform(df_processed['Severity'])
    y = df_processed['Severity_encoded'] 
    
    class_weights = compute_class_weight('balanced', classes=np.unique(df_processed['Severity_encoded']), 
                                         y=df_processed['Severity_encoded'])
    class_weights = dict(enumerate(class_weights))
    print(f"\nClass weights: {class_weights}")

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
    plt.xlabel('Severity')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'severity_distribution_before_smote.png'))
    plt.close()
    print("Visualization saved: severity_distribution_before_smote.png")

    return X, y, df_processed, feature_names, class_weights, preprocessor, severity_encoder

# Plot training history - SEPARATE charts for each metric
def plot_training_history(history, model_type="LSTM"):
    """
    Plot each training metric in a separate chart instead of combined subplots.
    This creates individual PNG files for each metric.
    """
    
    metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
    
    for metric in metrics:
        # Create a new figure for each metric
        plt.figure(figsize=(10, 6))
        
        # Plot training and validation metrics
        plt.plot(history.history[metric], label=f'Training {metric}', linewidth=2)
        plt.plot(history.history[f'val_{metric}'], label=f'Validation {metric}', linewidth=2)
        
        # Customize the plot
        plt.title(f'Training and Validation {metric.capitalize()} ({model_type})', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel(metric.capitalize(), fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Add value annotations for the final epoch
        train_final = history.history[metric][-1]
        val_final = history.history[f'val_{metric}'][-1]
        
        # Position text in the top right corner
        plt.text(0.95, 0.95, f'Final Train: {train_final:.4f}\nFinal Val: {val_final:.4f}', 
                transform=plt.gca().transAxes, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=10)
        
        # Save individual plot
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'training_{metric}_{model_type.lower()}.png'), dpi=300)
        plt.close()
        print(f"Training history plot saved: training_{metric}_{model_type.lower()}.png")
    
    # Optional: Also create a summary/comparison plot (side-by-side metrics)
    create_training_summary_plot(history, model_type)

# Optional: Create a summary plot showing all metrics together for comparison
def create_training_summary_plot(history, model_type="LSTM"):
    """
    Create a summary plot with all metrics in one figure (but as separate line plots, not subplots).
    This is optional and kept for those who want a quick overview.
    """
    metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))  # 2x3 grid for 5 metrics (one spot empty)
    axes = axes.flatten()
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        ax.plot(history.history[metric], label=f'Train {metric}', color=colors[idx], linewidth=2)
        ax.plot(history.history[f'val_{metric}'], label=f'Val {metric}', color=colors[idx], 
                linestyle='--', linewidth=2)
        ax.set_title(f'{metric.capitalize()}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epochs')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Remove the empty subplot (6th one)
    fig.delaxes(axes[5])
    
    fig.suptitle(f'Training History Summary ({model_type})', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'training_summary_{model_type.lower()}.png'), dpi=300)
    plt.close()
    print(f"Training summary plot saved: training_summary_{model_type.lower()}.png")

# Plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, classes, model_type="LSTM_Attention"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix ({model_type})')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'confusion_matrix_{model_type.lower()}.png'))
    plt.close()
    print(f"Visualization saved: confusion_matrix_{model_type.lower()}.png")

# Plot ROC curves
def plot_roc_curves(y_test_labels, y_score, classes, model_type="LSTM_Attention"):
    plt.figure(figsize=(10, 8))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    n_classes = len(classes)
    
    y_test_one_hot = to_categorical(y_test_labels, num_classes=n_classes)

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
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'roc_curves_{model_type.lower()}.png'))
    plt.close()
    print(f"Visualization saved: roc_curves_{model_type.lower()}.png")

# Plot Precision-Recall curves
def plot_pr_curves(y_test_labels, y_score, classes, model_type="LSTM_Attention"):
    plt.figure(figsize=(10, 8))
    
    precision = dict()
    recall = dict()
    average_precision = dict()
    n_classes = len(classes)

    y_test_one_hot = to_categorical(y_test_labels, num_classes=n_classes)
    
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
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, f'pr_curves_{model_type.lower()}.png'))
    plt.close()
    print(f"Visualization saved: pr_curves_{model_type.lower()}.png")

# NEW FUNCTION: Calculate global metrics with confidence intervals
def calculate_global_metrics(y_true, y_pred, y_score, classes, model_name="LSTM_Attention"):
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
    micro_auc = roc_auc_score(to_categorical(y_true, num_classes=len(classes)), 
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
    macro_auc = np.mean([m['auc'] for m in class_metrics if not np.isnan(m['auc'])])
    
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
    weighted_auc = roc_auc_score(to_categorical(y_true, num_classes=len(classes)), 
                                 y_score, average='weighted', multi_class='ovr')
    
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall:    {weighted_recall:.4f}")
    print(f"Weighted F1-Score:  {weighted_f1:.4f}")
    print(f"Weighted AUC:       {weighted_auc:.4f}")
    
    # ------------------- Confidence Intervals (Bootstrapping) -------------------
    print("\n📊 CONFIDENCE INTERVALS (95% via Bootstrapping, n=1000):")
    print("-"*50)
    
    def bootstrap_metric(metric_func, y_true, y_pred, y_score, n_bootstrap=1000):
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
        auc_scores = []
        for i in range(len(classes)):
            y_true_binary = (y_true == i).astype(int)
            if len(np.unique(y_score[:, i])) > 1:
                auc_val = roc_auc_score(y_true_binary, y_score[:, i])
                if not np.isnan(auc_val):
                    auc_scores.append(auc_val)
        return np.mean(auc_scores) if auc_scores else np.nan
    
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
def plot_metrics_comparison(y_true, y_pred, y_score, classes, model_name="LSTM_Attention"):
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

# Evaluate model
def evaluate_model(model, X_test, y_test_labels, severity_classes, model_type="LSTM_Attention"):
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    
    print(f"\nClassification Report ({model_type}):")
    print(classification_report(y_test_labels, y_pred_classes, 
                                target_names=severity_classes))
    
    plot_confusion_matrix(y_test_labels, y_pred_classes, severity_classes, model_type)
    plot_roc_curves(y_test_labels, y_pred_proba, severity_classes, model_type)
    plot_pr_curves(y_test_labels, y_pred_proba, severity_classes, model_type)
    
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

# Function to build the LSTM model with Attention
def build_lstm_model_with_attention(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    
    # LSTM Layer
    # Using return_sequences=True to pass sequence to Attention layer
    lstm_out = LSTM(units=128, return_sequences=True)(inputs) 
    lstm_out = LayerNormalization()(lstm_out)
    lstm_out = Dropout(0.3)(lstm_out)
    
    # Attention Mechanism
    # Query, Key, Value are all from the LSTM output
    attention_output = Attention(name='attention_layer')([lstm_out, lstm_out])
    
    # Flatten the attention output for Dense layers
    attention_output = tf.keras.layers.Flatten()(attention_output) # Flatten after attention

    # Dense layers for classification
    x = Dense(128, activation='relu')(attention_output)
    x = Dropout(0.4)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax', name='classification_output')(x)
    
    model = Model(inputs=inputs, outputs=output)
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                           tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.AUC(name='auc')])
    return model

# Test model on new data
def test_model(model, new_data, preprocessor, severity_encoder):
    new_df_raw = pd.DataFrame([new_data])

    # Re-create drug features for the new data point
    drugs_list = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 'Mefloquine', 
                  'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    for drug in drugs_list:
        new_df_raw[drug] = 1 if drug in new_data.get('Drugs Administered', '') else 0
    
    # Add date-derived features
    new_df_raw['Date'] = safe_parse_date(new_data['Date'])
    new_df_raw['Year'] = new_df_raw['Date'].dt.year
    new_df_raw['Month'] = new_df_raw['Date'].dt.month
    new_df_raw['Day'] = new_df_raw['Date'].dt.day
    new_df_raw['Day_of_year'] = new_df_raw['Date'].dt.dayofyear
    new_df_raw['Week_of_year'] = new_df_raw['Date'].dt.isocalendar().week.astype(int)
    
    # Add engineered interaction feature
    new_df_raw['Age_BodyTemp_Interaction'] = new_df_raw['Age'] * new_df_raw['Body Temp (°C)']

    # Define features that the preprocessor expects (excluding leakage features)
    categorical_features_expected = ['Gender', 'Genotype', 'Blood Group', 'LGA', 'Season', 'Diagnosis']
    numerical_features_expected = ['Age', 'Body Temp (°C)', 'Latitude', 'Longitude', 
                                   'Rainfall (mm)', 'Climate Temp (°C)', 
                                   'Year', 'Month', 'Day', 'Day_of_year', 'Week_of_year', 
                                   'Age_BodyTemp_Interaction']
    
    # Combine all expected features for the preprocessor
    all_expected_features = numerical_features_expected + categorical_features_expected + drugs_list

    # Create a DataFrame with all expected columns, filling missing ones with defaults
    df_for_transform = pd.DataFrame(columns=all_expected_features)
    for col in all_expected_features:
        if col in new_df_raw.columns:
            df_for_transform[col] = new_df_raw[col]
        else:
            if col in drugs_list:
                df_for_transform[col] = 0 # Default for drug flags
            elif col in numerical_features_expected:
                df_for_transform[col] = 0.0 # Default for numerical
            elif col in categorical_features_expected:
                df_for_transform[col] = 'Unknown' # Default for categorical
    
    # Ensure correct dtypes before transformation
    for col in numerical_features_expected:
        df_for_transform[col] = pd.to_numeric(df_for_transform[col], errors='coerce').fillna(0.0)
    for col in categorical_features_expected:
        df_for_transform[col] = df_for_transform[col].astype(str).fillna('Unknown')

    # Transform the new data using the fitted preprocessor
    X_new_processed = preprocessor.transform(df_for_transform)
    
    # Reshape for LSTM input: (samples, timesteps, features)
    X_new_lstm_input = X_new_processed.reshape(X_new_processed.shape[0], 1, X_new_processed.shape[1])

    # Predict using the LSTM model
    prediction_proba = model.predict(X_new_lstm_input, verbose=0) 
    predicted_class_label = np.argmax(prediction_proba, axis=1)[0]
    severity = severity_encoder.inverse_transform([predicted_class_label])[0]
    
    probabilities_dict = {
        severity_encoder.classes_[i]: float(prediction_proba[0][i]) 
        for i in range(len(severity_encoder.classes_))
    }

    return {
        'severity': severity,
        'probabilities': probabilities_dict
    }

# Main execution
if __name__ == "__main__":
    print("Starting malaria severity prediction pipeline (LSTM + Attention)...")
    print("="*60)
    
    X_2d, y_labels, df, feature_names, class_weights, preprocessor, severity_encoder = \
        None, None, None, None, None, None, None

    try:
        print("\nLoading and preprocessing data...")
        # Ensure the path matches where your dataset generation script saves the CSV
        X_2d, y_labels, df, feature_names, class_weights, preprocessor, severity_encoder = load_and_preprocess_data(
            os.path.join(MODEL_FOLDER, 'complete_malaria_dataset_3000.csv')
        )
        print(f"Data shape after preprocessing (2D): {X_2d.shape}")
        print(f"Target shape (labels): {y_labels.shape}")
        print(f"Feature names: {feature_names[:10]}... (total: {len(feature_names)})")
    except Exception as e:
        print(f"Error during data loading: {e}")
        import traceback
        traceback.print_exc()
        print("\nProgram terminated due to errors during data loading.")
        exit() # Exit if data loading fails

    print("\nSplitting data...")
    X_train_2d, X_test_2d, y_train_labels, y_test_labels = train_test_split(
        X_2d, y_labels, test_size=0.2, random_state=42, stratify=y_labels
    )
    print(f"Train shape (2D): {X_train_2d.shape}, Test shape (2D): {X_test_2d.shape}")

    print("\nApplying SMOTE to training data...")
    sm = SMOTE(random_state=42) 
    X_train_res, y_train_res_labels = sm.fit_resample(X_train_2d, y_train_labels)
    print(f"Train shape after SMOTE: {X_train_res.shape}, {y_train_res_labels.shape}")

    # Visualize class distribution after SMOTE
    plt.figure(figsize=(8, 6))
    sns.countplot(x=severity_encoder.inverse_transform(y_train_res_labels), 
                  order=severity_encoder.classes_)
    plt.title('Severity Distribution After SMOTE')
    plt.xlabel('Severity')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALIZATION_FOLDER, 'severity_distribution_after_smote.png'))
    plt.close()
    print("Visualization saved: severity_distribution_after_smote.png")

    # Reshape data for LSTM input: (samples, timesteps, features)
    # For tabular data, timesteps is usually 1
    num_features = X_train_res.shape[1]
    X_train_lstm_input = X_train_res.reshape(X_train_res.shape[0], 1, num_features)
    X_test_lstm_input = X_test_2d.reshape(X_test_2d.shape[0], 1, num_features)
    
    # Convert y to one-hot encoding for LSTM training
    y_train_one_hot = to_categorical(y_train_res_labels, num_classes=len(severity_encoder.classes_))
    y_test_one_hot = to_categorical(y_test_labels, num_classes=len(severity_encoder.classes_))

    # --- Build and Train LSTM Model with Attention ---
    print("\n--- Building and Training LSTM Model with Attention ---")
    lstm_model = build_lstm_model_with_attention(input_shape=(1, num_features), 
                                                num_classes=len(severity_encoder.classes_))
    
    lstm_callbacks = [
        EarlyStopping(patience=15, restore_best_weights=True, monitor='val_loss', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=7, min_lr=1e-7, verbose=1),
        ModelCheckpoint(os.path.join(MODEL_FOLDER, 'best_lstm_attention_model.keras'), save_best_only=True, 
                        monitor='val_loss', verbose=1)
    ]
    
    lstm_history = lstm_model.fit(
        X_train_lstm_input, y_train_one_hot,
        epochs=200, 
        batch_size=32,
        validation_split=0.2,
        class_weight=class_weights,
        callbacks=lstm_callbacks,
        verbose=1
    )
    
    plot_training_history(lstm_history, model_type="LSTM_Attention")

    print("\nEvaluating the LSTM model with Attention...")
    severity_classes = severity_encoder.classes_
    metrics_df, global_metrics = evaluate_model(lstm_model, X_test_lstm_input, y_test_labels, severity_classes, model_type="LSTM_Attention") 
    
    print("\nTesting with new patient data (LSTM + Attention pipeline)...")
    new_patient = {
        'Age': 8,
        'Gender': 'Male',
        'Genotype': 'AS',
        'Blood Group': 'O+',
        'Body Temp (°C)': 40.2,
        'Latitude': 4.92,
        'Longitude': 6.26,
        'Rainfall (mm)': 320.0,
        'Climate Temp (°C)': 29.8,
        'LGA': 'Yenagoa',
        'Season': 'Rainy',
        'Date': '2023-07-15',
        'Drugs Administered': 'Artemether, Lumefantrine', 
        'Diagnosis': 'Malaria' 
    }
    
    result = test_model(lstm_model, new_patient, preprocessor, severity_encoder)
    print("\nNew Patient Prediction:")
    print(f"Predicted Severity: {result['severity']}")
    print(f"Probabilities:")
    for cls, prob in result['probabilities'].items():
        print(f"- {cls}: {prob:.4f}")
    
    # Save the LSTM model
    lstm_model.save(os.path.join(MODEL_FOLDER, 'malaria_severity_lstm_attention_model.keras'))
    print(f"\nSaved LSTM model to '{MODEL_FOLDER}/malaria_severity_lstm_attention_model.keras'")
    
    # Save preprocessor and encoder
    joblib.dump(preprocessor, os.path.join(MODEL_FOLDER, 'preprocessor.joblib'))
    joblib.dump(severity_encoder, os.path.join(MODEL_FOLDER, 'severity_encoder.joblib'))
    print("Saved preprocessor and encoder to model_folder")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)