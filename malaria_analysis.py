import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os
from plotly.subplots import make_subplots
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Create directory for saving plots
ANALYSIS_FOLDER = 'Analysis Plots'
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

# Set aesthetics
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plotly_template = "plotly_white"  # Better for saving as PNG

def save_plotly_figure(fig, filename, width=1200, height=800):
    """Save Plotly figure as PNG"""
    fig.write_image(os.path.join(ANALYSIS_FOLDER, f"{filename}.png"), 
                   width=width, height=height)
    print(f"✅ Saved: {filename}.png")

def save_matplotlib_figure(fig, filename, dpi=300):
    """Save Matplotlib figure as PNG"""
    fig.savefig(os.path.join(ANALYSIS_FOLDER, f"{filename}.png"), 
               dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"✅ Saved: {filename}.png")

def load_and_explore_data(file_path):
    """Load and perform initial exploration of the dataset"""
    df = pd.read_csv(file_path)
    
    print("="*60)
    print("DATASET EXPLORATION - MALARIA SEVERITY IN BAYELSA STATE")
    print("="*60)
    
    print(f"\n📊 Dataset Shape: {df.shape}")
    print(f"📊 Number of Records: {df.shape[0]}")
    print(f"📊 Number of Features: {df.shape[1]}")
    
    # Save basic dataset info
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Severity Distribution
    severity_counts = df['Severity'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    ax[0, 0].pie(severity_counts.values, labels=severity_counts.index, 
                 autopct='%1.1f%%', colors=colors, startangle=90)
    ax[0, 0].set_title('Malaria Severity Distribution')
    
    # 2. Missing Values
    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    if len(missing_values) > 0:
        ax[0, 1].bar(missing_values.index, missing_values.values)
        ax[0, 1].set_title('Missing Values by Column')
        ax[0, 1].tick_params(axis='x', rotation=45)
    else:
        ax[0, 1].text(0.5, 0.5, 'No Missing Values', 
                     ha='center', va='center', fontsize=12)
        ax[0, 1].set_title('Missing Values')
    
    # 3. Data Types
    dtype_counts = df.dtypes.value_counts()
    ax[1, 0].bar(range(len(dtype_counts)), dtype_counts.values)
    ax[1, 0].set_xticks(range(len(dtype_counts)))
    ax[1, 0].set_xticklabels([str(dt) for dt in dtype_counts.index])
    ax[1, 0].set_title('Data Types Distribution')
    
    # 4. Dataset Info Text
    info_text = f"""
    Total Records: {df.shape[0]}
    Total Features: {df.shape[1]}
    LGAs: {df['LGA'].nunique() if 'LGA' in df.columns else 'N/A'}
    Date Range: {df['Date'].min() if 'Date' in df.columns else 'N/A'} to {df['Date'].max() if 'Date' in df.columns else 'N/A'}
    """
    ax[1, 1].text(0.1, 0.5, info_text, fontsize=10, 
                  verticalalignment='center', fontfamily='monospace')
    ax[1, 1].axis('off')
    ax[1, 1].set_title('Dataset Summary')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "01_dataset_overview")
    
    print(f"\n🔍 Column Names and Data Types:")
    print(df.dtypes)
    
    print("\n📈 Missing Values:")
    missing_values = df.isnull().sum()
    missing_percentage = (missing_values / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Values': missing_values,
        'Percentage': missing_percentage
    })
    print(missing_df[missing_df['Missing Values'] > 0])
    
    print("\n🏷️ Target Variable Distribution (Severity):")
    print(df['Severity'].value_counts())
    print(df['Severity'].value_counts(normalize=True) * 100)
    
    return df

def analyze_geographic_distribution(df):
    """Analyze malaria cases by Local Government Area (LGA)"""
    print("\n" + "="*60)
    print("GEOGRAPHIC ANALYSIS - LOCAL GOVERNMENT AREAS")
    print("="*60)
    
    # LGA Analysis
    lga_stats = df.groupby('LGA').agg({
        'Severity': 'count',
        'Age': 'mean',
        'Body Temp (°C)': 'mean',
        'Latitude': 'first',
        'Longitude': 'first'
    }).rename(columns={'Severity': 'Total_Cases'})
    
    # Calculate severity distribution per LGA
    severity_by_lga = pd.crosstab(df['LGA'], df['Severity'], normalize='index') * 100
    lga_stats = pd.concat([lga_stats, severity_by_lga], axis=1)
    
    # Sort by total cases
    lga_stats = lga_stats.sort_values('Total_Cases', ascending=False)
    
    print("\n🏛️ Top 10 LGAs by Total Cases:")
    print(lga_stats[['Total_Cases', 'Age', 'Body Temp (°C)']].head(10))
    
    print("\n🏛️ Top 5 LGAs with Highest Severe Cases:")
    severe_lgas = lga_stats.sort_values('Severe', ascending=False)
    print(severe_lgas[['Severe', 'Moderate', 'Low']].head(5))
    
    return lga_stats

def create_geographic_visualizations(df, lga_stats):
    """Create and save geographic visualizations"""
    
    # 1. Top LGAs by Cases - Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    top_lgas = lga_stats.head(10).reset_index()
    bars = ax.bar(top_lgas['LGA'], top_lgas['Total_Cases'], color='steelblue')
    ax.set_xlabel('Local Government Area')
    ax.set_ylabel('Number of Cases')
    ax.set_title('Top 10 LGAs by Malaria Cases')
    ax.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "02_top_lgas_by_cases")
    
    # 2. Severity Distribution by LGA - Stacked Bar Chart
    fig, ax = plt.subplots(figsize=(14, 8))
    top_lgas = lga_stats.head(8).reset_index()
    
    bottom = np.zeros(len(top_lgas))
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    severity_order = ['Low', 'Moderate', 'Severe']
    
    for i, severity in enumerate(severity_order):
        values = top_lgas[severity] if severity in top_lgas.columns else np.zeros(len(top_lgas))
        ax.bar(top_lgas['LGA'], values, bottom=bottom, label=severity, color=colors[i])
        bottom += values
    
    ax.set_xlabel('Local Government Area')
    ax.set_ylabel('Percentage of Cases')
    ax.set_title('Severity Distribution Across Top LGAs (%)')
    ax.legend(title='Severity Level')
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "03_lga_severity_distribution")
    
    # 3. Geographic Scatter Plot (if coordinates available)
    if 'Latitude' in df.columns and 'Longitude' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create color mapping for severity
        severity_colors = {'Low': '#2ecc71', 'Moderate': '#f39c12', 'Severe': '#e74c3c'}
        
        for severity, color in severity_colors.items():
            subset = df[df['Severity'] == severity]
            ax.scatter(subset['Longitude'], subset['Latitude'], 
                      alpha=0.6, s=50, color=color, label=severity)
        
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title('Geographic Distribution of Malaria Cases by Severity')
        ax.legend(title='Severity')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_matplotlib_figure(fig, "04_geographic_distribution")
    
    # 4. Heatmap of Cases per LGA
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Prepare data for heatmap
    heatmap_data = lga_stats[['Total_Cases', 'Severe', 'Moderate', 'Low']].copy()
    
    # Normalize for better visualization
    heatmap_data_norm = heatmap_data.div(heatmap_data.max())
    
    im = ax.imshow(heatmap_data_norm.head(15).T, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(len(heatmap_data.head(15))))
    ax.set_xticklabels(heatmap_data.head(15).index, rotation=45, ha='right')
    ax.set_yticks(range(len(heatmap_data_norm.columns)))
    ax.set_yticklabels(heatmap_data_norm.columns)
    ax.set_title('Heatmap: Case Distribution by LGA (Normalized)')
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "05_lga_heatmap")
    
    # 5. Plotly visualization for interactive-like static plot
    fig = px.bar(
        lga_stats.head(10).reset_index(),
        x='LGA',
        y='Total_Cases',
        color='Severe',
        title='Top LGAs by Cases with Severity Indicator',
        labels={'Total_Cases': 'Total Cases', 'Severe': '% Severe Cases'},
        color_continuous_scale='Reds'
    )
    fig.update_layout(template=plotly_template, height=600)
    save_plotly_figure(fig, "06_interactive_lga_chart")
    
    return lga_stats

def analyze_demographic_factors(df):
    """Analyze demographic factors affecting malaria severity"""
    print("\n" + "="*60)
    print("DEMOGRAPHIC ANALYSIS")
    print("="*60)
    
    # Age Analysis
    print("\n👥 Age Distribution by Severity:")
    age_stats = df.groupby('Severity')['Age'].agg(['mean', 'median', 'std', 'min', 'max'])
    print(age_stats)
    
    # Gender Analysis
    print("\n🚻 Gender Distribution by Severity:")
    gender_severity = pd.crosstab(df['Gender'], df['Severity'], normalize='index') * 100
    print(gender_severity)
    
    # Blood Group Analysis
    print("\n🩸 Blood Group Distribution by Severity:")
    blood_severity = pd.crosstab(df['Blood Group'], df['Severity'], normalize='index') * 100
    print(blood_severity.sort_values('Severe', ascending=False))
    
    # Genotype Analysis
    print("\n🧬 Genotype Distribution by Severity:")
    genotype_severity = pd.crosstab(df['Genotype'], df['Severity'], normalize='index') * 100
    print(genotype_severity.sort_values('Severe', ascending=False))
    
    return age_stats, gender_severity, blood_severity, genotype_severity

def create_demographic_visualizations(df, age_stats, gender_severity, blood_severity, genotype_severity):
    """Create and save demographic visualizations"""
    
    # 1. Age Distribution by Severity - Box Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    data_by_severity = [df[df['Severity'] == severity]['Age'] for severity in df['Severity'].unique()]
    severity_labels = sorted(df['Severity'].unique())
    
    box = ax.boxplot(data_by_severity, labels=severity_labels, patch_artist=True)
    
    # Set colors for boxes
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_xlabel('Severity Level')
    ax.set_ylabel('Age')
    ax.set_title('Age Distribution by Malaria Severity')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "07_age_by_severity_boxplot")
    
    # 2. Gender Distribution - Grouped Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    gender_severity_percent = gender_severity.div(gender_severity.sum(axis=1), axis=0) * 100
    x = np.arange(len(gender_severity_percent.index))
    width = 0.25
    
    for i, severity in enumerate(gender_severity_percent.columns):
        offset = width * (i - 1)
        bars = ax.bar(x + offset, gender_severity_percent[severity], 
                     width, label=severity, color=colors[i])
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Gender')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Gender Distribution by Severity Level')
    ax.set_xticks(x)
    ax.set_xticklabels(gender_severity_percent.index)
    ax.legend(title='Severity')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "08_gender_severity_distribution")
    
    # 3. Blood Group Impact - Heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(blood_severity, cmap='Reds', aspect='auto')
    ax.set_xticks(range(len(blood_severity.columns)))
    ax.set_xticklabels(blood_severity.columns)
    ax.set_yticks(range(len(blood_severity.index)))
    ax.set_yticklabels(blood_severity.index)
    ax.set_title('Blood Group Impact on Malaria Severity (%)')
    
    # Add text annotations
    for i in range(len(blood_severity.index)):
        for j in range(len(blood_severity.columns)):
            text = ax.text(j, i, f'{blood_severity.iloc[i, j]:.1f}%',
                          ha="center", va="center", color="white", fontsize=9)
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    save_matplotlib_figure(fig, "09_blood_group_heatmap")
    
    # 4. Genotype Analysis - Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    genotype_severity_plot = genotype_severity.head(10)  # Top 10 genotypes
    
    x = np.arange(len(genotype_severity_plot.index))
    width = 0.25
    
    for i, severity in enumerate(genotype_severity_plot.columns):
        offset = width * (i - 1)
        bars = ax.bar(x + offset, genotype_severity_plot[severity], 
                     width, label=severity, color=colors[i])
    
    ax.set_xlabel('Genotype')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Genotype Distribution by Severity Level')
    ax.set_xticks(x)
    ax.set_xticklabels(genotype_severity_plot.index, rotation=45, ha='right')
    ax.legend(title='Severity')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "10_genotype_severity_distribution")
    
    # 5. Combined Demographic Dashboard
    fig = plt.figure(figsize=(16, 12))
    
    # Subplot 1: Age Histogram
    ax1 = plt.subplot(2, 2, 1)
    for severity in df['Severity'].unique():
        subset = df[df['Severity'] == severity]
        ax1.hist(subset['Age'], bins=20, alpha=0.5, label=severity, 
                density=True)
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Density')
    ax1.set_title('Age Distribution by Severity')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Gender Pie Chart
    ax2 = plt.subplot(2, 2, 2)
    gender_counts = df['Gender'].value_counts()
    ax2.pie(gender_counts.values, labels=gender_counts.index, 
            autopct='%1.1f%%', colors=['#3498db', '#9b59b6'])
    ax2.set_title('Gender Distribution')
    
    # Subplot 3: Blood Group Bar Chart
    ax3 = plt.subplot(2, 2, 3)
    blood_counts = df['Blood Group'].value_counts().head(8)
    bars = ax3.bar(blood_counts.index, blood_counts.values, color='coral')
    ax3.set_xlabel('Blood Group')
    ax3.set_ylabel('Count')
    ax3.set_title('Top Blood Groups')
    ax3.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    # Subplot 4: Genotype Distribution
    ax4 = plt.subplot(2, 2, 4)
    genotype_counts = df['Genotype'].value_counts().head(8)
    bars = ax4.bar(genotype_counts.index, genotype_counts.values, color='mediumseagreen')
    ax4.set_xlabel('Genotype')
    ax4.set_ylabel('Count')
    ax4.set_title('Top Genotypes')
    ax4.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.suptitle('Demographic Analysis Dashboard', fontsize=16, y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "11_demographic_dashboard")
    
    return fig

def analyze_climate_seasonal_factors(df):
    """Analyze climate and seasonal factors"""
    print("\n" + "="*60)
    print("CLIMATE & SEASONAL ANALYSIS")
    print("="*60)
    
    # Season Analysis
    print("\n🌧️ Season-wise Distribution:")
    season_stats = pd.crosstab(df['Season'], df['Severity'], normalize='index') * 100
    print(season_stats)
    
    # Rainfall Analysis
    print("\n🌧️ Rainfall Impact on Severity:")
    rain_stats = df.groupby('Severity')['Rainfall (mm)'].agg(['mean', 'median', 'std'])
    print(rain_stats)
    
    # Temperature Analysis
    print("\n🌡️ Temperature Analysis:")
    temp_stats = df.groupby('Severity')['Climate Temp (°C)'].agg(['mean', 'median', 'std'])
    print(temp_stats)
    
    # Body Temperature Analysis
    print("\n🤒 Body Temperature by Severity:")
    body_temp_stats = df.groupby('Severity')['Body Temp (°C)'].agg(['mean', 'median', 'std'])
    print(body_temp_stats)
    
    # Monthly Analysis
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
            df['Month'] = df['Date'].dt.month_name()
            print("\n📅 Monthly Distribution:")
            monthly_stats = pd.crosstab(df['Month'], df['Severity'], normalize='index') * 100
            print(monthly_stats)
        except:
            print("⚠️ Could not parse dates")
    
    return season_stats, rain_stats, temp_stats, body_temp_stats

def create_climate_visualizations(df, season_stats, rain_stats, temp_stats, body_temp_stats):
    """Create and save climate and seasonal visualizations"""
    
    # 1. Seasonal Analysis - Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    season_stats_plot = season_stats.sort_index()
    x = np.arange(len(season_stats_plot.index))
    width = 0.25
    
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    for i, severity in enumerate(season_stats_plot.columns):
        offset = width * (i - 1)
        bars = ax.bar(x + offset, season_stats_plot[severity], 
                     width, label=severity, color=colors[i])
    
    ax.set_xlabel('Season')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Seasonal Distribution of Malaria Severity')
    ax.set_xticks(x)
    ax.set_xticklabels(season_stats_plot.index)
    ax.legend(title='Severity')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "12_seasonal_severity_distribution")
    
    # 2. Climate Factors Comparison - Box Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Rainfall by Severity
    data_rain = [df[df['Severity'] == severity]['Rainfall (mm)'] for severity in df['Severity'].unique()]
    axes[0, 0].boxplot(data_rain, labels=sorted(df['Severity'].unique()), patch_artist=True)
    axes[0, 0].set_title('Rainfall by Severity Level')
    axes[0, 0].set_ylabel('Rainfall (mm)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Set colors for boxes
    for patch, color in zip(axes[0, 0].patches, colors):
        patch.set_facecolor(color)
    
    # Climate Temperature by Severity
    data_temp = [df[df['Severity'] == severity]['Climate Temp (°C)'] for severity in df['Severity'].unique()]
    axes[0, 1].boxplot(data_temp, labels=sorted(df['Severity'].unique()), patch_artist=True)
    axes[0, 1].set_title('Climate Temperature by Severity Level')
    axes[0, 1].set_ylabel('Temperature (°C)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Set colors for boxes
    for patch, color in zip(axes[0, 1].patches, colors):
        patch.set_facecolor(color)
    
    # Body Temperature by Severity
    data_body_temp = [df[df['Severity'] == severity]['Body Temp (°C)'] for severity in df['Severity'].unique()]
    axes[1, 0].boxplot(data_body_temp, labels=sorted(df['Severity'].unique()), patch_artist=True)
    axes[1, 0].set_title('Body Temperature by Severity Level')
    axes[1, 0].set_ylabel('Body Temperature (°C)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Set colors for boxes
    for patch, color in zip(axes[1, 0].patches, colors):
        patch.set_facecolor(color)
    
    # Monthly Distribution (if available)
    if 'Month' in df.columns:
        monthly_counts = df['Month'].value_counts()
        axes[1, 1].bar(monthly_counts.index, monthly_counts.values, color='steelblue')
        axes[1, 1].set_title('Monthly Case Distribution')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Number of Cases')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
    else:
        # Correlation scatter plot
        axes[1, 1].scatter(df['Rainfall (mm)'], df['Body Temp (°C)'], 
                          c=df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}),
                          cmap='RdYlBu_r', alpha=0.6)
        axes[1, 1].set_xlabel('Rainfall (mm)')
        axes[1, 1].set_ylabel('Body Temperature (°C)')
        axes[1, 1].set_title('Rainfall vs Body Temperature')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Climate Factors Analysis', fontsize=16, y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "13_climate_factors_analysis")
    
    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Select numerical features for correlation
    numerical_features = ['Age', 'Body Temp (°C)', 'Rainfall (mm)', 
                         'Climate Temp (°C)', 'Latitude', 'Longitude']
    numerical_features = [f for f in numerical_features if f in df.columns]
    
    # Add severity as numerical
    df_corr = df[numerical_features].copy()
    df_corr['Severity_numeric'] = df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2})
    
    correlation_matrix = df_corr.corr()
    
    im = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    
    # Set ticks and labels
    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.columns)))
    ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(correlation_matrix.columns)
    
    # Add correlation values
    for i in range(len(correlation_matrix.columns)):
        for j in range(len(correlation_matrix.columns)):
            text = ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                          ha="center", va="center", 
                          color="white" if abs(correlation_matrix.iloc[i, j]) > 0.5 else "black",
                          fontsize=8)
    
    ax.set_title('Correlation Heatmap: Environmental Factors & Severity')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "14_correlation_heatmap")
    
    # 4. Scatter Plot Matrix (if Plotly is available)
    try:
        numerical_for_scatter = ['Age', 'Body Temp (°C)', 'Rainfall (mm)', 'Climate Temp (°C)']
        numerical_for_scatter = [f for f in numerical_for_scatter if f in df.columns]
        
        if len(numerical_for_scatter) >= 2:
            fig = px.scatter_matrix(
                df,
                dimensions=numerical_for_scatter,
                color='Severity',
                title='Scatter Plot Matrix: Climate & Demographic Factors',
                labels={col: col for col in numerical_for_scatter},
                opacity=0.7
            )
            fig.update_layout(height=800)
            save_plotly_figure(fig, "15_scatter_plot_matrix")
    except Exception as e:
        print(f"⚠️ Could not create scatter plot matrix: {e}")
    
    return fig

def analyze_medical_factors(df):
    """Analyze medical treatment factors"""
    print("\n" + "="*60)
    print("MEDICAL TREATMENT ANALYSIS")
    print("="*60)
    
    # Drugs Analysis
    drugs = ['Artemether', 'Lumefantrine', 'Quinine', 'Fansidar', 
             'Mefloquine', 'Doxycycline', 'Primaquine', 'Chlorproguanil', 'Amodiaquine']
    
    drug_effectiveness = {}
    available_drugs = []
    
    for drug in drugs:
        if drug in df.columns:
            available_drugs.append(drug)
            # Calculate effectiveness (percentage of low severity cases when drug was administered)
            drug_stats = df[df[drug] == 1]['Severity'].value_counts(normalize=True).to_dict()
            drug_effectiveness[drug] = drug_stats.get('Low', 0) * 100
    
    print(f"\n💊 Available Drugs in Dataset: {available_drugs}")
    
    if available_drugs:
        print("\n💊 Drug Effectiveness (Percentage of Low Severity Cases):")
        for drug, effectiveness in drug_effectiveness.items():
            print(f"{drug}: {effectiveness:.1f}%")
    
    # Diagnosis Analysis
    if 'Diagnosis' in df.columns:
        print("\n🏥 Top 5 Diagnoses:")
        print(df['Diagnosis'].value_counts().head())
    
    return drug_effectiveness, available_drugs

def create_medical_visualizations(df, drug_effectiveness, available_drugs):
    """Create and save medical treatment visualizations"""
    
    # 1. Drug Usage Distribution
    if available_drugs:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        drug_counts = {}
        for drug in available_drugs:
            if drug in df.columns:
                drug_counts[drug] = df[drug].sum()
        
        # Sort drugs by usage
        sorted_drugs = sorted(drug_counts.items(), key=lambda x: x[1], reverse=True)
        drugs_names = [d[0] for d in sorted_drugs]
        drugs_values = [d[1] for d in sorted_drugs]
        
        bars = ax.bar(range(len(drugs_names)), drugs_values, color='teal')
        ax.set_xlabel('Drugs')
        ax.set_ylabel('Number of Administrations')
        ax.set_title('Drug Usage Frequency')
        ax.set_xticks(range(len(drugs_names)))
        ax.set_xticklabels(drugs_names, rotation=45, ha='right')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        save_matplotlib_figure(fig, "16_drug_usage_frequency")
    
    # 2. Drug Effectiveness Chart
    if drug_effectiveness:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Sort by effectiveness
        sorted_effectiveness = sorted(drug_effectiveness.items(), key=lambda x: x[1], reverse=True)
        drug_names = [d[0] for d in sorted_effectiveness]
        effectiveness_values = [d[1] for d in sorted_effectiveness]
        
        # Create gradient colors based on effectiveness
        colors = plt.cm.RdYlGn(effectiveness_values / max(effectiveness_values))
        
        bars = ax.bar(range(len(drug_names)), effectiveness_values, color=colors)
        ax.set_xlabel('Drugs')
        ax.set_ylabel('Effectiveness (%)')
        ax.set_title('Drug Effectiveness (Percentage of Low Severity Cases)')
        ax.set_xticks(range(len(drug_names)))
        ax.set_xticklabels(drug_names, rotation=45, ha='right')
        ax.set_ylim([0, 100])
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        save_matplotlib_figure(fig, "17_drug_effectiveness")
    
    # 3. Diagnosis Distribution
    if 'Diagnosis' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        diagnosis_counts = df['Diagnosis'].value_counts().head(10)
        
        bars = ax.bar(diagnosis_counts.index, diagnosis_counts.values, color='purple')
        ax.set_xlabel('Diagnosis')
        ax.set_ylabel('Number of Cases')
        ax.set_title('Top 10 Diagnoses')
        ax.tick_params(axis='x', rotation=45, ha='right')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        save_matplotlib_figure(fig, "18_diagnosis_distribution")
    
    # 4. Treatment Outcome Analysis
    if 'Outcome' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        outcome_by_severity = pd.crosstab(df['Outcome'], df['Severity'], normalize='index') * 100
        
        x = np.arange(len(outcome_by_severity.index))
        width = 0.25
        
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        
        for i, severity in enumerate(outcome_by_severity.columns):
            offset = width * (i - 1)
            bars = ax.bar(x + offset, outcome_by_severity[severity], 
                         width, label=severity, color=colors[i])
        
        ax.set_xlabel('Outcome')
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Treatment Outcome by Severity Level')
        ax.set_xticks(x)
        ax.set_xticklabels(outcome_by_severity.index)
        ax.legend(title='Severity')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_matplotlib_figure(fig, "19_treatment_outcome_analysis")
    
    # 5. Combined Medical Dashboard
    fig = plt.figure(figsize=(16, 10))
    
    # Create dashboard layout
    if available_drugs and 'Diagnosis' in df.columns:
        # Subplot 1: Drug Usage
        ax1 = plt.subplot(2, 2, 1)
        if available_drugs:
            drug_counts = {drug: df[drug].sum() for drug in available_drugs[:5]}
            ax1.pie(drug_counts.values(), labels=drug_counts.keys(), 
                   autopct='%1.1f%%', startangle=90)
            ax1.set_title('Top 5 Drug Usage')
        
        # Subplot 2: Diagnosis Pie
        ax2 = plt.subplot(2, 2, 2)
        diagnosis_counts = df['Diagnosis'].value_counts().head(5)
        ax2.pie(diagnosis_counts.values, labels=diagnosis_counts.index, 
               autopct='%1.1f%%', startangle=90)
        ax2.set_title('Top 5 Diagnoses')
        
        # Subplot 3: Effectiveness Bar
        ax3 = plt.subplot(2, 2, 3)
        if drug_effectiveness:
            top_effective = sorted(drug_effectiveness.items(), key=lambda x: x[1], reverse=True)[:5]
            bars = ax3.bar([d[0] for d in top_effective], [d[1] for d in top_effective], 
                          color='green')
            ax3.set_xlabel('Drugs')
            ax3.set_ylabel('Effectiveness (%)')
            ax3.set_title('Top 5 Most Effective Drugs')
            ax3.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom')
        
        # Subplot 4: Severity vs Diagnosis
        ax4 = plt.subplot(2, 2, 4)
        if 'Diagnosis' in df.columns:
            top_diagnoses = df['Diagnosis'].value_counts().head(5).index
            diagnosis_severity = df[df['Diagnosis'].isin(top_diagnoses)]
            severity_counts = diagnosis_severity.groupby('Diagnosis')['Severity'].value_counts().unstack()
            severity_counts.plot(kind='bar', ax=ax4, stacked=True, 
                               color=['#2ecc71', '#f39c12', '#e74c3c'])
            ax4.set_xlabel('Diagnosis')
            ax4.set_ylabel('Number of Cases')
            ax4.set_title('Severity Distribution by Diagnosis')
            ax4.legend(title='Severity')
            ax4.tick_params(axis='x', rotation=45)
    
    plt.suptitle('Medical Treatment Analysis Dashboard', fontsize=16, y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "20_medical_dashboard")
    
    return fig

def generate_comprehensive_report(df, lga_stats):
    """Generate and save comprehensive insights report"""
    print("\n" + "="*60)
    print("COMPREHENSIVE INSIGHTS REPORT - BAYELSA MALARIA DATA")
    print("="*60)
    
    # Create summary figure
    fig = plt.figure(figsize=(15, 10))
    
    # 1. Top Insights Section
    ax1 = plt.subplot(2, 2, 1)
    ax1.axis('off')
    
    insights_text = "🔑 KEY INSIGHTS:\n\n"
    
    # Most affected LGA
    if not lga_stats.empty:
        top_lga = lga_stats.index[0]
        top_cases = int(lga_stats.iloc[0]['Total_Cases'])
        insights_text += f"1. 📍 Most affected LGA: {top_lga}\n   Cases: {top_cases}\n\n"
    
    # Highest severe cases LGA
    if 'Severe' in lga_stats.columns:
        severe_lga = lga_stats.sort_values('Severe', ascending=False).index[0]
        severe_percentage = lga_stats.loc[severe_lga, 'Severe']
        insights_text += f"2. ⚠️ Highest severe cases: {severe_lga}\n   Severe cases: {severe_percentage:.1f}%\n\n"
    
    # Demographic insights
    if 'Age' in df.columns:
        age_by_severity = df.groupby('Severity')['Age'].mean()
        insights_text += f"3. 👥 Average age by severity:\n   Low: {age_by_severity['Low']:.1f}yrs\n   Moderate: {age_by_severity['Moderate']:.1f}yrs\n   Severe: {age_by_severity['Severe']:.1f}yrs\n\n"
    
    # Temperature correlation
    if 'Body Temp (°C)' in df.columns:
        correlation = df['Body Temp (°C)'].corr(df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}))
        insights_text += f"4. 🌡️ Body temp correlation: {correlation:.3f}\n\n"
    
    ax1.text(0.05, 0.95, insights_text, fontsize=10, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax1.set_title('Key Insights', fontsize=14, fontweight='bold')
    
    # 2. Recommendations Section
    ax2 = plt.subplot(2, 2, 2)
    ax2.axis('off')
    
    recommendations_text = "💡 RECOMMENDATIONS:\n\n"
    recommendations_text += "1. 🎯 Focus interventions in high-risk LGAs\n\n"
    recommendations_text += "2. 🏥 Strengthen healthcare in severe case areas\n\n"
    recommendations_text += "3. 📢 Target vulnerable demographics\n\n"
    recommendations_text += "4. 💊 Optimize drug distribution\n\n"
    recommendations_text += "5. 🌧️ Prepare for seasonal spikes"
    
    ax2.text(0.05, 0.95, recommendations_text, fontsize=10, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax2.set_title('Recommendations', fontsize=14, fontweight='bold')
    
    # 3. Statistical Summary
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    
    stats_text = "📊 STATISTICAL SUMMARY:\n\n"
    stats_text += f"Total cases analyzed: {len(df):,}\n\n"
    
    severity_dist = df['Severity'].value_counts()
    for severity, count in severity_dist.items():
        percentage = (count / len(df)) * 100
        stats_text += f"{severity}: {count:,} ({percentage:.1f}%)\n"
    
    stats_text += f"\nLGAs covered: {df['LGA'].nunique() if 'LGA' in df.columns else 'N/A'}\n"
    
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
            stats_text += f"Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}"
        except:
            stats_text += "Date range: Not available"
    
    ax3.text(0.05, 0.95, stats_text, fontsize=10, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    ax3.set_title('Statistical Summary', fontsize=14, fontweight='bold')
    
    # 4. Severity Distribution Pie Chart
    ax4 = plt.subplot(2, 2, 4)
    
    severity_counts = df['Severity'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    wedges, texts, autotexts = ax4.pie(severity_counts.values, labels=severity_counts.index,
                                       autopct='%1.1f%%', colors=colors, startangle=90)
    
    # Make the percentages white and bold
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    ax4.set_title('Severity Distribution', fontsize=14, fontweight='bold')
    
    plt.suptitle('Comprehensive Malaria Analysis Report - Bayelsa State', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "21_comprehensive_report")
    
    # Print insights to console
    print("\n" + insights_text)
    print(recommendations_text)
    print("\n" + stats_text)

def main():
    """Main function to run the complete analysis"""
    
    print("🚀 Starting Comprehensive Malaria Data Analysis for Bayelsa State")
    print(f"📁 All plots will be saved in: {ANALYSIS_FOLDER}")
    print("="*60)
    
    try:
        # Load the data
        file_path = 'complete_malaria_dataset_3000.csv'  # Update with your file path
        df = load_and_explore_data(file_path)
        
        # 1. Geographic Analysis
        print("\n📍 Analyzing Geographic Distribution...")
        lga_stats = analyze_geographic_distribution(df)
        create_geographic_visualizations(df, lga_stats)
        
        # 2. Demographic Analysis
        print("\n👥 Analyzing Demographic Factors...")
        age_stats, gender_severity, blood_severity, genotype_severity = analyze_demographic_factors(df)
        create_demographic_visualizations(df, age_stats, gender_severity, blood_severity, genotype_severity)
        
        # 3. Climate & Seasonal Analysis
        print("\n🌦️ Analyzing Climate & Seasonal Factors...")
        season_stats, rain_stats, temp_stats, body_temp_stats = analyze_climate_seasonal_factors(df)
        create_climate_visualizations(df, season_stats, rain_stats, temp_stats, body_temp_stats)
        
        # 4. Medical Treatment Analysis
        print("\n💊 Analyzing Medical Treatment Factors...")
        drug_effectiveness, available_drugs = analyze_medical_factors(df)
        create_medical_visualizations(df, drug_effectiveness, available_drugs)
        
        # 5. Generate Comprehensive Report
        print("\n📊 Generating Comprehensive Report...")
        generate_comprehensive_report(df, lga_stats)
        
        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETE!")
        print("="*60)
        print(f"📈 All visualizations have been saved as PNG files in: {ANALYSIS_FOLDER}/")
        print(f"📊 Total plots generated: ~21 different visualizations")
        print("\n📋 Summary of saved files:")
        print("   Geographic Analysis: 6 plots")
        print("   Demographic Analysis: 5 plots")
        print("   Climate Analysis: 4 plots")
        print("   Medical Analysis: 5 plots")
        print("   Comprehensive Report: 1 plot")
        print("\n🎯 Use these insights for targeted malaria intervention strategies!")
        
    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found!")
        print("Please ensure the CSV file is in the current directory.")
    except Exception as e:
        print(f"❌ An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Install required packages if needed
    required_packages = ['plotly', 'kaleido']
    import subprocess
    import sys
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    main()