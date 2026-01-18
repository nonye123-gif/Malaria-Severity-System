import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Create directory for saving plots
ANALYSIS_FOLDER = 'Analysis Plots'
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

# Set aesthetics
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plotly_template = "plotly_white"

def save_plotly_figure(fig, filename, width=1200, height=800):
    """Save Plotly figure as PNG"""
    try:
        fig.write_image(os.path.join(ANALYSIS_FOLDER, f"{filename}.png"), 
                       width=width, height=height, engine='kaleido')
        print(f"✅ Saved: {filename}.png")
    except Exception as e:
        print(f"⚠️ Could not save {filename}.png: {e}")
        # Try alternative method
        try:
            fig.write_html(os.path.join(ANALYSIS_FOLDER, f"{filename}.html"))
            print(f"✅ Saved: {filename}.html instead")
        except:
            print(f"❌ Failed to save {filename}")

def save_matplotlib_figure(fig, filename, dpi=300):
    """Save Matplotlib figure as PNG"""
    try:
        fig.savefig(os.path.join(ANALYSIS_FOLDER, f"{filename}.png"), 
                   dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"✅ Saved: {filename}.png")
    except Exception as e:
        print(f"⚠️ Could not save {filename}.png: {e}")

def load_and_explore_data(file_path):
    """Load and perform initial exploration of the dataset"""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"❌ Error: File '{file_path}' not found!")
        print("Please ensure the CSV file is in the current directory.")
        return None
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None
    
    print("="*60)
    print("DATASET EXPLORATION - MALARIA SEVERITY IN BAYELSA STATE")
    print("="*60)
    
    print(f"\n📊 Dataset Shape: {df.shape}")
    print(f"📊 Number of Records: {df.shape[0]}")
    print(f"📊 Number of Features: {df.shape[1]}")
    
    # Check for required columns
    required_columns = ['Severity', 'LGA']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"⚠️ Missing required columns: {missing_columns}")
        return None
    
    # Save basic dataset info
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Severity Distribution
    severity_counts = df['Severity'].value_counts()
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    axes[0, 0].pie(severity_counts.values, labels=severity_counts.index, 
                   autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0, 0].set_title('Malaria Severity Distribution')
    
    # 2. Missing Values
    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    if len(missing_values) > 0:
        axes[0, 1].bar(missing_values.index, missing_values.values, color='coral')
        axes[0, 1].set_title('Missing Values by Column')
        axes[0, 1].tick_params(axis='x', rotation=45)
    else:
        axes[0, 1].text(0.5, 0.5, 'No Missing Values', 
                       ha='center', va='center', fontsize=12)
        axes[0, 1].set_title('Missing Values')
    
    # 3. Data Types
    dtype_counts = df.dtypes.value_counts()
    axes[1, 0].bar(range(len(dtype_counts)), dtype_counts.values, color='steelblue')
    axes[1, 0].set_xticks(range(len(dtype_counts)))
    axes[1, 0].set_xticklabels([str(dt) for dt in dtype_counts.index])
    axes[1, 0].set_title('Data Types Distribution')
    
    # 4. Dataset Info Text
    info_text = f"""Dataset Summary:
    
Total Records: {df.shape[0]:,}
Total Features: {df.shape[1]}
LGAs: {df['LGA'].nunique()}
"""
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            date_min = df['Date'].min()
            date_max = df['Date'].max()
            if pd.notna(date_min) and pd.notna(date_max):
                info_text += f"Date Range: {date_min.strftime('%Y-%m-%d')} to {date_max.strftime('%Y-%m-%d')}"
        except:
            info_text += "Date Range: Not available"
    
    axes[1, 1].text(0.1, 0.5, info_text, fontsize=10, 
                    verticalalignment='center', fontfamily='monospace')
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Dataset Summary')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "01_dataset_overview")
    
    return df

def analyze_geographic_distribution(df):
    """Analyze malaria cases by Local Government Area (LGA)"""
    print("\n" + "="*60)
    print("GEOGRAPHIC ANALYSIS - LOCAL GOVERNMENT AREAS")
    print("="*60)
    
    # Build aggregation dictionary dynamically
    agg_dict = {'Severity': 'count'}
    
    # Add available columns to aggregation
    if 'Age' in df.columns:
        agg_dict['Age'] = 'mean'
    
    if 'Body Temp (°C)' in df.columns:
        agg_dict['Body Temp (°C)'] = 'mean'
    elif 'Latitude' in df.columns:
        agg_dict['Latitude'] = 'mean'
    
    # Perform groupby with available columns
    if len(agg_dict) > 1:  # At least 'Severity' plus one other column
        lga_stats = df.groupby('LGA').agg(agg_dict).rename(columns={'Severity': 'Total_Cases'})
    else:
        # Just count cases by LGA
        lga_stats = df.groupby('LGA').size().to_frame('Total_Cases')
    
    # Calculate severity distribution per LGA if we have enough data
    if 'Severity' in df.columns and not df.empty:
        try:
            severity_by_lga = pd.crosstab(df['LGA'], df['Severity'], normalize='index') * 100
            lga_stats = pd.concat([lga_stats, severity_by_lga], axis=1)
        except:
            print("⚠️ Could not calculate severity distribution by LGA")
    
    # Sort by total cases
    lga_stats = lga_stats.sort_values('Total_Cases', ascending=False)
    
    print("\n🏛️ Top 10 LGAs by Total Cases:")
    print(lga_stats[['Total_Cases']].head(10))
    
    if 'Severe' in lga_stats.columns:
        print("\n🏛️ Top 5 LGAs with Highest Severe Cases:")
        severe_lgas = lga_stats.sort_values('Severe', ascending=False)
        print(severe_lgas[['Severe', 'Moderate', 'Low']].head(5))
    
    return lga_stats

def create_basic_geographic_plots(df, lga_stats):
    """Create basic geographic visualizations"""
    
    # 1. Top LGAs by Cases - Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if not lga_stats.empty:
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
    else:
        ax.text(0.5, 0.5, 'No LGA data available', 
                ha='center', va='center', fontsize=12)
        ax.set_title('LGA Analysis')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "02_top_lgas_by_cases")
    
    # 2. Severity Distribution by LGA - Stacked Bar Chart
    fig, ax = plt.subplots(figsize=(14, 8))
    
    if not lga_stats.empty and all(severity in lga_stats.columns for severity in ['Low', 'Moderate', 'Severe']):
        top_lgas = lga_stats.head(8).reset_index()
        
        bottom = np.zeros(len(top_lgas))
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        severity_order = ['Low', 'Moderate', 'Severe']
        
        for i, severity in enumerate(severity_order):
            values = top_lgas[severity]
            ax.bar(top_lgas['LGA'], values, bottom=bottom, label=severity, color=colors[i])
            bottom += values
        
        ax.set_xlabel('Local Government Area')
        ax.set_ylabel('Percentage of Cases')
        ax.set_title('Severity Distribution Across Top LGAs (%)')
        ax.legend(title='Severity Level')
        ax.tick_params(axis='x', rotation=45)
    else:
        ax.text(0.5, 0.5, 'Insufficient data for stacked chart', 
                ha='center', va='center', fontsize=12)
        ax.set_title('Severity Distribution by LGA')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "03_lga_severity_distribution")

def create_geographic_visualizations(df, lga_stats):
    """Create comprehensive geographic visualizations"""
    
    print("\n🗺️ Creating Geographic Visualizations...")
    
    # Check for geographic coordinates
    has_coordinates = 'Latitude' in df.columns and 'Longitude' in df.columns
    has_geo_data = has_coordinates or not lga_stats.empty
    
    if not has_geo_data:
        print("⚠️ No geographic data found for mapping")
        return
    
    # 1. Create scatter plot if coordinates exist
    if has_coordinates:
        create_coordinate_based_plots(df)
    
    # 2. Create LGA-based plots
    create_lga_based_plots(df, lga_stats)
    
    # 3. Create interactive maps
    create_interactive_maps(df, lga_stats)
    
    # 4. Create comprehensive dashboards
    create_geographic_dashboards(df, lga_stats)

def create_coordinate_based_plots(df):
    """Create plots based on latitude/longitude coordinates"""
    
    # 1. Basic Scatter Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create color mapping for severity
    severity_colors = {'Low': '#2ecc71', 'Moderate': '#f39c12', 'Severe': '#e74c3c'}
    
    for severity, color in severity_colors.items():
        if severity in df['Severity'].unique():
            subset = df[df['Severity'] == severity]
            ax.scatter(subset['Longitude'], subset['Latitude'], 
                      alpha=0.6, s=50, color=color, label=severity)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Geographic Distribution of Malaria Cases by Severity')
    ax.legend(title='Severity')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "04_geographic_scatter")
    
    # 2. Density Heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create hexbin plot for density
    hexbin = ax.hexbin(df['Longitude'], df['Latitude'], 
                       gridsize=30, cmap='YlOrRd', 
                       mincnt=1)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Malaria Case Density Heatmap')
    
    # Add colorbar
    cb = plt.colorbar(hexbin, ax=ax)
    cb.set_label('Case Density')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "05_case_density_heatmap")
    
    # 3. Bubble Map with Age/Severity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Subplot 1: Size by Age
    scatter1 = ax1.scatter(df['Longitude'], df['Latitude'], 
                          c=df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}),
                          s=df['Age']/2 if 'Age' in df.columns else 30, 
                          cmap='RdYlGn_r', alpha=0.6)
    ax1.set_xlabel('Longitude')
    ax1.set_ylabel('Latitude')
    ax1.set_title('Cases by Severity')
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Color by Temperature if available
    if 'Body Temp (°C)' in df.columns:
        scatter2 = ax2.scatter(df['Longitude'], df['Latitude'], 
                              c=df['Body Temp (°C)'], cmap='coolwarm',
                              s=30, alpha=0.6)
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.set_title('Cases by Body Temperature')
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter2, ax=ax2, label='Body Temp (°C)')
    else:
        # Alternative: Color by gender
        if 'Gender' in df.columns:
            gender_colors = {'Male': 'blue', 'Female': 'pink'}
            for gender, color in gender_colors.items():
                subset = df[df['Gender'] == gender]
                ax2.scatter(subset['Longitude'], subset['Latitude'], 
                          color=color, s=30, alpha=0.6, label=gender)
            ax2.set_xlabel('Longitude')
            ax2.set_ylabel('Latitude')
            ax2.set_title('Cases by Gender')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "06_bubble_maps")

def create_lga_based_plots(df, lga_stats):
    """Create plots based on LGA data"""
    
    if lga_stats.empty:
        return
    
    # 1. LGA Heatmap
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Prepare data for heatmap (top 15 LGAs)
    top_lgas = lga_stats.head(15)
    
    # Create matrix for heatmap
    heatmap_data = top_lgas[['Total_Cases']].copy()
    if all(col in top_lgas.columns for col in ['Low', 'Moderate', 'Severe']):
        severity_data = top_lgas[['Low', 'Moderate', 'Severe']]
        
        # Create subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Heatmap 1: Total Cases
        im1 = axes[0].imshow(heatmap_data.T, cmap='YlOrRd', aspect='auto')
        axes[0].set_xticks(range(len(heatmap_data)))
        axes[0].set_xticklabels(heatmap_data.index, rotation=45, ha='right')
        axes[0].set_yticks([0])
        axes[0].set_yticklabels(['Total Cases'])
        axes[0].set_title('Total Cases by LGA')
        plt.colorbar(im1, ax=axes[0])
        
        # Heatmap 2: Severity Distribution
        im2 = axes[1].imshow(severity_data.T, cmap='RdYlGn', aspect='auto')
        axes[1].set_xticks(range(len(severity_data)))
        axes[1].set_xticklabels(severity_data.index, rotation=45, ha='right')
        axes[1].set_yticks(range(len(severity_data.columns)))
        axes[1].set_yticklabels(severity_data.columns)
        axes[1].set_title('Severity Distribution by LGA (%)')
        plt.colorbar(im2, ax=axes[1], label='Percentage')
    else:
        # Simple heatmap if no severity data
        im = ax.imshow(heatmap_data.T, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(heatmap_data)))
        ax.set_xticklabels(heatmap_data.index, rotation=45, ha='right')
        ax.set_yticks([0])
        ax.set_yticklabels(['Total Cases'])
        ax.set_title('Total Cases by LGA')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "07_lga_heatmaps")
    
    # 2. Radial Plot of LGAs
    if len(lga_stats) >= 5:
        create_radial_lga_plot(lga_stats)

def create_radial_lga_plot(lga_stats):
    """Create radial plot for LGA comparison"""
    
    top_lgas = lga_stats.head(8).reset_index()
    
    # Prepare data for radar chart
    categories = ['Total_Cases']
    if all(col in top_lgas.columns for col in ['Low', 'Moderate', 'Severe']):
        categories.extend(['Low', 'Moderate', 'Severe'])
    
    # Normalize data for radar chart
    radar_data = top_lgas[categories].copy()
    for col in radar_data.columns:
        if radar_data[col].max() > 0:
            radar_data[col] = radar_data[col] / radar_data[col].max() * 100
    
    # Create radar chart
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # Close the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_lgas)))
    
    for idx, (_, row) in enumerate(top_lgas.iterrows()):
        values = radar_data.iloc[idx].tolist()
        values += values[:1]  # Close the circle
        ax.plot(angles, values, 'o-', linewidth=2, label=row['LGA'], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 110)
    ax.set_title('LGA Comparison Radar Chart', size=16, y=1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "08_lga_radar_chart")

def create_interactive_maps(df, lga_stats):
    """Create interactive map visualizations"""
    
    has_coordinates = 'Latitude' in df.columns and 'Longitude' in df.columns
    
    if has_coordinates:
        # 1. Interactive Scatter Map
        try:
            # Prepare hover data
            hover_data = {'LGA': True, 'Age': True}
            if 'Gender' in df.columns:
                hover_data['Gender'] = True
            if 'Body Temp (°C)' in df.columns:
                hover_data['Body Temp (°C)'] = True
            
            fig = px.scatter_mapbox(
                df.head(500),  # Limit for performance
                lat='Latitude',
                lon='Longitude',
                color='Severity',
                hover_name='LGA',
                hover_data=hover_data,
                color_discrete_map={'Low': '#2ecc71', 'Moderate': '#f39c12', 'Severe': '#e74c3c'},
                title='Malaria Cases in Bayelsa State',
                zoom=8,
                height=700
            )
            
            fig.update_layout(
                mapbox_style="carto-positron",
                mapbox_center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
                margin={"r":0,"t":40,"l":0,"b":0}
            )
            save_plotly_figure(fig, "09_interactive_scatter_map")
        except Exception as e:
            print(f"⚠️ Could not create interactive scatter map: {e}")
        
        # 2. Density Heatmap
        try:
            fig = px.density_mapbox(
                df.head(500),
                lat='Latitude',
                lon='Longitude',
                z=df.head(500)['Severity'].map({'Low': 1, 'Moderate': 2, 'Severe': 3}),
                radius=20,
                center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
                zoom=8,
                mapbox_style="carto-positron",
                title='Malaria Severity Heatmap',
                height=700
            )
            save_plotly_figure(fig, "10_density_heatmap")
        except Exception as e:
            print(f"⚠️ Could not create density heatmap: {e}")
    
    # 3. Choropleth-style LGA Map
    if not lga_stats.empty:
        try:
            # Prepare hover data
            hover_data_dict = {'Total_Cases': True}
            if 'Age' in lga_stats.columns:
                hover_data_dict['Age'] = True
            
            fig = px.choropleth(
                lga_stats.reset_index(),
                locations='LGA',
                locationmode='geojson-id',
                color='Total_Cases',
                hover_name='LGA',
                hover_data=hover_data_dict,
                title='Malaria Cases by LGA',
                color_continuous_scale='YlOrRd',
                labels={'Total_Cases': 'Total Cases'},
                height=600
            )
            
            fig.update_geos(
                visible=False,
                projection_type="mercator"
            )
            
            save_plotly_figure(fig, "11_lga_choropleth")
        except Exception as e:
            print(f"⚠️ Could not create choropleth map: {e}")

def create_geographic_dashboards(df, lga_stats):
    """Create comprehensive geographic dashboards"""
    
    # 1. Matplotlib Dashboard
    create_matplotlib_dashboard(df, lga_stats)
    
    # 2. Plotly Interactive Dashboard
    create_plotly_interactive_dashboard(df, lga_stats)

def create_matplotlib_dashboard(df, lga_stats):
    """Create matplotlib-based dashboard"""
    
    has_coordinates = 'Latitude' in df.columns and 'Longitude' in df.columns
    
    fig = plt.figure(figsize=(20, 12))
    
    # Define grid layout
    if has_coordinates and not lga_stats.empty:
        # Layout with map and LGA data
        gs = fig.add_gridspec(3, 4)
        
        # Map plot
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        scatter = ax1.scatter(df['Longitude'], df['Latitude'], 
                            c=df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}),
                            cmap='RdYlGn_r', alpha=0.6, s=20)
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        ax1.set_title('Case Distribution')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='Severity')
        
        # Density plot
        ax2 = fig.add_subplot(gs[0:2, 2:])
        hexbin = ax2.hexbin(df['Longitude'], df['Latitude'], 
                           gridsize=20, cmap='YlOrRd', mincnt=1)
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.set_title('Case Density')
        plt.colorbar(hexbin, ax=ax2, label='Density')
        
        # Top LGAs bar chart
        ax3 = fig.add_subplot(gs[2, 0:2])
        top_lgas = lga_stats.head(8).reset_index()
        bars = ax3.bar(top_lgas['LGA'], top_lgas['Total_Cases'], color='steelblue')
        ax3.set_xlabel('LGA')
        ax3.set_ylabel('Cases')
        ax3.set_title('Top LGAs')
        ax3.tick_params(axis='x', rotation=45)
        
        # Severity distribution
        ax4 = fig.add_subplot(gs[2, 2:])
        severity_counts = df['Severity'].value_counts()
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        ax4.pie(severity_counts.values, labels=severity_counts.index,
               autopct='%1.1f%%', colors=colors, startangle=90)
        ax4.set_title('Severity Distribution')
        
    elif not lga_stats.empty:
        # Layout without map
        gs = fig.add_gridspec(2, 3)
        
        # Top LGAs
        ax1 = fig.add_subplot(gs[0, 0])
        top_lgas = lga_stats.head(10).reset_index()
        bars = ax1.barh(top_lgas['LGA'], top_lgas['Total_Cases'], color='steelblue')
        ax1.set_xlabel('Cases')
        ax1.set_title('Top LGAs')
        
        # Severity pie chart
        ax2 = fig.add_subplot(gs[0, 1])
        severity_counts = df['Severity'].value_counts()
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        ax2.pie(severity_counts.values, labels=severity_counts.index,
               autopct='%1.1f%%', colors=colors, startangle=90)
        ax2.set_title('Severity Distribution')
        
        # Age distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(df['Age'], bins=30, color='lightblue', alpha=0.7)
        ax3.set_xlabel('Age')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Age Distribution')
        ax3.grid(True, alpha=0.3)
        
        # Severity by LGA heatmap
        ax4 = fig.add_subplot(gs[1, :])
        if all(col in lga_stats.columns for col in ['Low', 'Moderate', 'Severe']):
            severity_data = lga_stats[['Low', 'Moderate', 'Severe']].head(10)
            im = ax4.imshow(severity_data.T, cmap='RdYlGn', aspect='auto')
            ax4.set_xticks(range(len(severity_data)))
            ax4.set_xticklabels(severity_data.index, rotation=45, ha='right')
            ax4.set_yticks(range(3))
            ax4.set_yticklabels(['Low', 'Moderate', 'Severe'])
            ax4.set_title('Severity Distribution by LGA')
            plt.colorbar(im, ax=ax4, label='Percentage')
    
    plt.suptitle('Geographic Analysis Dashboard - Bayelsa Malaria', 
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_matplotlib_figure(fig, "12_geographic_dashboard")

def create_plotly_interactive_dashboard(df, lga_stats):
    """Create interactive Plotly dashboard"""
    
    try:
        has_coordinates = 'Latitude' in df.columns and 'Longitude' in df.columns
        
        if has_coordinates:
            # Create dashboard with map
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('Case Density Map', 'Top LGAs', 'Severity Distribution',
                               'Age Distribution', 'Case Timeline', 'Severity by LGA'),
                specs=[
                    [{'type': 'scattermapbox'}, {'type': 'bar'}, {'type': 'pie'}],
                    [{'type': 'histogram'}, {'type': 'scatter'}, {'type': 'heatmap'}]
                ],
                vertical_spacing=0.1,
                horizontal_spacing=0.1
            )
            
            # 1. Density Map
            fig.add_trace(
                go.Densitymapbox(
                    lat=df['Latitude'].head(500),
                    lon=df['Longitude'].head(500),
                    z=df.head(500)['Severity'].map({'Low': 1, 'Moderate': 2, 'Severe': 3}),
                    radius=15,
                    colorscale='Hot',
                    showscale=True,
                    opacity=0.7
                ),
                row=1, col=1
            )
            
            fig.update_mapboxes(
                row=1, col=1,
                style="carto-positron",
                center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
                zoom=8
            )
            
        else:
            # Create dashboard without map
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('Severity Distribution', 'Top LGAs', 'Age by Severity',
                               'Age Distribution', 'Gender Distribution', 'Severity by LGA'),
                vertical_spacing=0.1,
                horizontal_spacing=0.1
            )
            
            # 1. Severity Pie Chart
            severity_counts = df['Severity'].value_counts()
            colors = ['#2ecc71', '#f39c12', '#e74c3c']
            
            fig.add_trace(
                go.Pie(
                    labels=severity_counts.index,
                    values=severity_counts.values,
                    marker=dict(colors=colors),
                    hole=0.3,
                    textinfo='label+percent',
                    name='Severity'
                ),
                row=1, col=1
            )
        
        # 2. Top LGAs Bar Chart
        if not lga_stats.empty:
            top_lgas = lga_stats.head(10).reset_index()
            fig.add_trace(
                go.Bar(
                    x=top_lgas['LGA'],
                    y=top_lgas['Total_Cases'],
                    name='Total Cases',
                    marker_color='steelblue',
                    text=top_lgas['Total_Cases'],
                    textposition='auto'
                ),
                row=1, col=2
            )
        
        # 3. Age Distribution Histogram
        fig.add_trace(
            go.Histogram(
                x=df['Age'],
                nbinsx=30,
                name='Age Distribution',
                marker_color='lightblue',
                opacity=0.7
            ),
            row=2, col=1
        )
        
        # 4. Severity by LGA Heatmap
        if not lga_stats.empty and all(col in lga_stats.columns for col in ['Low', 'Moderate', 'Severe']):
            top_lgas_heat = lga_stats.head(8).reset_index()
            severity_data = top_lgas_heat[['Low', 'Moderate', 'Severe']].values.T
            
            fig.add_trace(
                go.Heatmap(
                    z=severity_data,
                    x=top_lgas_heat['LGA'],
                    y=['Low', 'Moderate', 'Severe'],
                    colorscale='RdYlGn',
                    showscale=True,
                    name='Severity by LGA'
                ),
                row=2, col=3
            )
        
        # Update layout
        fig.update_layout(
            height=900,
            showlegend=True,
            title_text="Interactive Malaria Analysis Dashboard - Bayelsa State",
            template=plotly_template
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="LGA", row=1, col=2, tickangle=45)
        fig.update_yaxes(title_text="Cases", row=1, col=2)
        fig.update_xaxes(title_text="Age", row=2, col=1)
        fig.update_yaxes(title_text="Count", row=2, col=1)
        
        if not has_coordinates:
            fig.update_xaxes(title_text="LGA", row=2, col=3, tickangle=45)
            fig.update_yaxes(title_text="Severity", row=2, col=3)
        
        save_plotly_figure(fig, "13_interactive_dashboard")
        
    except Exception as e:
        print(f"⚠️ Could not create interactive dashboard: {e}")

def analyze_demographic_factors(df):
    """Analyze demographic factors"""
    print("\n" + "="*60)
    print("DEMOGRAPHIC ANALYSIS")
    print("="*60)
    
    # Age Analysis
    print("\n👥 Age Statistics:")
    age_stats = df['Age'].describe()
    print(age_stats)
    
    # Gender Analysis
    if 'Gender' in df.columns:
        print("\n🚻 Gender Distribution:")
        gender_dist = df['Gender'].value_counts()
        print(gender_dist)
    
    # Severity by Age
    print("\n📊 Age by Severity:")
    age_by_severity = df.groupby('Severity')['Age'].agg(['mean', 'median', 'std'])
    print(age_by_severity)
    
    return age_stats

def create_demographic_visualizations(df):
    """Create demographic visualizations"""
    
    # 1. Age Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram
    ax1.hist(df['Age'], bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Age Distribution')
    ax1.grid(True, alpha=0.3)
    
    # Box plot by severity
    data_by_severity = [df[df['Severity'] == severity]['Age'] 
                       for severity in sorted(df['Severity'].unique())]
    
    box = ax2.boxplot(data_by_severity, labels=sorted(df['Severity'].unique()), patch_artist=True)
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    ax2.set_xlabel('Severity Level')
    ax2.set_ylabel('Age')
    ax2.set_title('Age Distribution by Severity')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "14_demographic_analysis")
    
    # 2. Gender Analysis if available
    if 'Gender' in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Gender Distribution
        gender_counts = df['Gender'].value_counts()
        ax1.pie(gender_counts.values, labels=gender_counts.index, 
               autopct='%1.1f%%', colors=['#3498db', '#9b59b6'], startangle=90)
        ax1.set_title('Gender Distribution')
        
        # Gender by Severity
        gender_severity = pd.crosstab(df['Gender'], df['Severity'], normalize='index') * 100
        gender_severity.plot(kind='bar', ax=ax2, color=['#2ecc71', '#f39c12', '#e74c3c'])
        ax2.set_xlabel('Gender')
        ax2.set_ylabel('Percentage (%)')
        ax2.set_title('Severity Distribution by Gender')
        ax2.legend(title='Severity')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_matplotlib_figure(fig, "15_gender_analysis")

def analyze_climate_factors(df):
    """Analyze climate-related factors"""
    print("\n" + "="*60)
    print("CLIMATE ANALYSIS")
    print("="*60)
    
    climate_data = {}
    
    # Body Temperature
    if 'Body Temp (°C)' in df.columns:
        print("\n🌡️ Body Temperature Statistics:")
        temp_stats = df['Body Temp (°C)'].describe()
        print(temp_stats)
        climate_data['temperature'] = temp_stats
    
    # Rainfall
    if 'Rainfall (mm)' in df.columns:
        print("\n🌧️ Rainfall Statistics:")
        rain_stats = df['Rainfall (mm)'].describe()
        print(rain_stats)
        climate_data['rainfall'] = rain_stats
    
    # Season
    if 'Season' in df.columns:
        print("\n🌤️ Season Distribution:")
        season_dist = df['Season'].value_counts()
        print(season_dist)
        climate_data['season'] = season_dist
    
    return climate_data

def create_climate_visualizations(df, climate_data):
    """Create climate-related visualizations"""
    
    # 1. Temperature Analysis
    if 'temperature' in climate_data and 'Body Temp (°C)' in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        ax1.hist(df['Body Temp (°C)'], bins=30, color='coral', alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Body Temperature (°C)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Body Temperature Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Temperature by Severity
        data_by_severity = [df[df['Severity'] == severity]['Body Temp (°C)'] 
                           for severity in sorted(df['Severity'].unique())]
        
        box = ax2.boxplot(data_by_severity, labels=sorted(df['Severity'].unique()), patch_artist=True)
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        for patch, color in zip(box['boxes'], colors):
            patch.set_facecolor(color)
        
        ax2.set_xlabel('Severity Level')
        ax2.set_ylabel('Body Temperature (°C)')
        ax2.set_title('Body Temperature by Severity')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_matplotlib_figure(fig, "16_temperature_analysis")
    
    # 2. Rainfall Analysis
    if 'rainfall' in climate_data and 'Rainfall (mm)' in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        ax1.hist(df['Rainfall (mm)'], bins=30, color='lightblue', alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Rainfall (mm)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Rainfall Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Scatter plot: Rainfall vs Temperature
        if 'Body Temp (°C)' in df.columns:
            scatter = ax2.scatter(df['Rainfall (mm)'], df['Body Temp (°C)'],
                                 c=df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}),
                                 cmap='RdYlGn_r', alpha=0.6, s=30)
            ax2.set_xlabel('Rainfall (mm)')
            ax2.set_ylabel('Body Temperature (°C)')
            ax2.set_title('Rainfall vs Body Temperature')
            ax2.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax2, label='Severity')
        
        plt.tight_layout()
        save_matplotlib_figure(fig, "17_rainfall_analysis")

def generate_comprehensive_report(df, lga_stats):
    """Generate comprehensive insights report"""
    print("\n" + "="*60)
    print("COMPREHENSIVE INSIGHTS REPORT")
    print("="*60)
    
    # Create summary figure
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Key Insights
    ax1 = plt.subplot(2, 2, 1)
    ax1.axis('off')
    
    insights_text = "🔑 KEY INSIGHTS:\n\n"
    
    if not lga_stats.empty:
        # Most affected LGA
        top_lga = lga_stats.index[0]
        top_cases = int(lga_stats.iloc[0]['Total_Cases'])
        insights_text += f"📍 Most affected LGA: {top_lga}\n   Total cases: {top_cases}\n\n"
        
        # Highest severe cases
        if 'Severe' in lga_stats.columns:
            severe_lga = lga_stats.sort_values('Severe', ascending=False).index[0]
            severe_percentage = lga_stats.loc[severe_lga, 'Severe']
            insights_text += f"⚠️ Highest severe cases: {severe_lga}\n   Severe cases: {severe_percentage:.1f}%\n\n"
    
    # Severity distribution
    severity_dist = df['Severity'].value_counts()
    total_cases = len(df)
    insights_text += f"📊 Severity Distribution:\n"
    for severity, count in severity_dist.items():
        percentage = (count / total_cases) * 100
        insights_text += f"   {severity}: {count} ({percentage:.1f}%)\n"
    
    ax1.text(0.05, 0.95, insights_text, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax1.set_title('Key Insights', fontsize=14, fontweight='bold')
    
    # 2. Demographic Summary
    ax2 = plt.subplot(2, 2, 2)
    ax2.axis('off')
    
    demo_text = "👥 DEMOGRAPHIC SUMMARY:\n\n"
    demo_text += f"Total cases: {total_cases:,}\n\n"
    demo_text += f"Age Statistics:\n"
    demo_text += f"  Mean: {df['Age'].mean():.1f} years\n"
    demo_text += f"  Median: {df['Age'].median():.1f} years\n"
    demo_text += f"  Range: {df['Age'].min():.0f} - {df['Age'].max():.0f} years\n\n"
    
    if 'Gender' in df.columns:
        gender_dist = df['Gender'].value_counts()
        demo_text += f"Gender Distribution:\n"
        for gender, count in gender_dist.items():
            percentage = (count / total_cases) * 100
            demo_text += f"  {gender}: {count} ({percentage:.1f}%)\n"
    
    ax2.text(0.05, 0.95, demo_text, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax2.set_title('Demographics', fontsize=14, fontweight='bold')
    
    # 3. Geographic Summary
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    
    geo_text = "🗺️ GEOGRAPHIC SUMMARY:\n\n"
    geo_text += f"LGAs covered: {df['LGA'].nunique()}\n\n"
    
    if 'Latitude' in df.columns and 'Longitude' in df.columns:
        geo_text += f"Geographic Coverage:\n"
        geo_text += f"  Latitude: {df['Latitude'].min():.3f} to {df['Latitude'].max():.3f}\n"
        geo_text += f"  Longitude: {df['Longitude'].min():.3f} to {df['Longitude'].max():.3f}\n\n"
    
    if not lga_stats.empty and len(lga_stats) >= 3:
        geo_text += f"Top 3 LGAs:\n"
        for i, (lga, row) in enumerate(lga_stats.head(3).iterrows()):
            geo_text += f"  {i+1}. {lga}: {int(row['Total_Cases'])} cases\n"
    
    ax3.text(0.05, 0.95, geo_text, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    ax3.set_title('Geography', fontsize=14, fontweight='bold')
    
    # 4. Recommendations
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    rec_text = "💡 RECOMMENDATIONS:\n\n"
    rec_text += "1. 🎯 Focus interventions in high-risk LGAs\n\n"
    rec_text += "2. 🏥 Strengthen healthcare in areas with severe cases\n\n"
    rec_text += "3. 📢 Target awareness campaigns in vulnerable demographics\n\n"
    rec_text += "4. 🌧️ Prepare for seasonal spikes in transmission\n\n"
    rec_text += "5. 📊 Continue data collection for improved analysis"
    
    ax4.text(0.05, 0.95, rec_text, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    ax4.set_title('Recommendations', fontsize=14, fontweight='bold')
    
    plt.suptitle('Malaria Analysis Report - Bayelsa State\nComprehensive Insights and Recommendations', 
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    save_matplotlib_figure(fig, "18_comprehensive_report")
    
    # Print summary to console
    print("\n" + insights_text)
    print(demo_text)
    print(geo_text)
    print(rec_text)

def main():
    """Main function to run the complete analysis"""
    
    print("🚀 Starting Comprehensive Malaria Data Analysis for Bayelsa State")
    print(f"📁 All plots will be saved in: {ANALYSIS_FOLDER}")
    print("="*60)
    
    # Install required packages if needed
    try:
        import kaleido
    except ImportError:
        print("Installing required packages...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "plotly", "kaleido"])
    
    # Load data
    file_path = 'complete_malaria_dataset_3000.csv'  # Update with your file path
    df = load_and_explore_data(file_path)
    
    if df is None:
        print("❌ Analysis stopped due to data loading issues.")
        return
    
    # 1. Geographic Analysis
    print("\n📍 Step 1: Geographic Analysis...")
    lga_stats = analyze_geographic_distribution(df)
    create_basic_geographic_plots(df, lga_stats)
    create_geographic_visualizations(df, lga_stats)
    
    # 2. Demographic Analysis
    print("\n👥 Step 2: Demographic Analysis...")
    age_stats = analyze_demographic_factors(df)
    create_demographic_visualizations(df)
    
    # 3. Climate Analysis
    print("\n🌦️ Step 3: Climate Analysis...")
    climate_data = analyze_climate_factors(df)
    create_climate_visualizations(df, climate_data)
    
    # 4. Generate Comprehensive Report
    print("\n📊 Step 4: Generating Comprehensive Report...")
    generate_comprehensive_report(df, lga_stats)
    
    print("\n" + "="*60)
    print("✅ ANALYSIS COMPLETE!")
    print("="*60)
    print(f"\n📈 All visualizations have been saved to: {ANALYSIS_FOLDER}/")
    print("\n📋 Summary of Generated Plots:")
    print("   1. Dataset Overview (01_dataset_overview.png)")
    print("   2. Top LGAs by Cases (02_top_lgas_by_cases.png)")
    print("   3. LGA Severity Distribution (03_lga_severity_distribution.png)")
    print("   4. Geographic Scatter Plot (04_geographic_scatter.png)")
    print("   5. Case Density Heatmap (05_case_density_heatmap.png)")
    print("   6. Bubble Maps (06_bubble_maps.png)")
    print("   7. LGA Heatmaps (07_lga_heatmaps.png)")
    print("   8. LGA Radar Chart (08_lga_radar_chart.png)")
    print("   9. Interactive Scatter Map (09_interactive_scatter_map.png)")
    print("   10. Density Heatmap (10_density_heatmap.png)")
    print("   11. LGA Choropleth (11_lga_choropleth.png)")
    print("   12. Geographic Dashboard (12_geographic_dashboard.png)")
    print("   13. Interactive Dashboard (13_interactive_dashboard.png)")
    print("   14. Demographic Analysis (14_demographic_analysis.png)")
    print("   15. Gender Analysis (15_gender_analysis.png)")
    print("   16. Temperature Analysis (16_temperature_analysis.png)")
    print("   17. Rainfall Analysis (17_rainfall_analysis.png)")
    print("   18. Comprehensive Report (18_comprehensive_report.png)")
    print("\n🎯 Use these insights for targeted malaria intervention strategies!")

if __name__ == "__main__":
    main()