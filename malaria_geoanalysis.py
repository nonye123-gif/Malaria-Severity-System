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

# Try to import geospatial libraries
try:
    import geopandas as gpd
    from shapely.geometry import Point
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False
    print("⚠️ Geospatial libraries not available. Installing required packages...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "geopandas", "shapely", "contextily", "folium"])
    import geopandas as gpd
    from shapely.geometry import Point
    GEOSPATIAL_AVAILABLE = True

try:
    import folium
    from folium.plugins import HeatMap, MarkerCluster
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False

# Create directory for saving plots
ANALYSIS_FOLDER = 'Analysis Plots'
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

# Set aesthetics
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plotly_template = "plotly_white"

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

def save_folium_map(m, filename):
    """Save Folium map as HTML and PNG screenshot"""
    try:
        # Save as HTML
        m.save(os.path.join(ANALYSIS_FOLDER, f"{filename}.html"))
        print(f"✅ Saved: {filename}.html")
        
        # Try to save as PNG (requires selenium)
        try:
            from selenium import webdriver
            from webdriver_manager.chrome import ChromeDriverManager
            from selenium.webdriver.chrome.service import Service
            
            # Setup Chrome options
            options = webdriver.ChromeOptions()
            options.add_argument('--headless')
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            
            # Initialize driver
            driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
            
            # Open the HTML file
            html_path = os.path.abspath(os.path.join(ANALYSIS_FOLDER, f"{filename}.html"))
            driver.get(f'file:///{html_path}')
            
            # Wait for map to load
            import time
            time.sleep(2)
            
            # Take screenshot
            driver.save_screenshot(os.path.join(ANALYSIS_FOLDER, f"{filename}.png"))
            driver.quit()
            print(f"✅ Saved: {filename}.png")
        except:
            print(f"⚠️ Could not save PNG for {filename}. HTML file saved instead.")
            
    except Exception as e:
        print(f"⚠️ Could not save Folium map: {e}")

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
        'Latitude': 'mean',  # Use mean for coordinates
        'Longitude': 'mean'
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

def create_basic_geographic_plots(df, lga_stats):
    """Create basic geographic visualizations (non-map)"""
    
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
    
    return lga_stats

def create_advanced_geoplots(df, lga_stats):
    """Create advanced geographic visualizations including maps"""
    
    # Check if we have coordinates
    if 'Latitude' not in df.columns or 'Longitude' not in df.columns:
        print("⚠️ Latitude/Longitude columns not found. Cannot create maps.")
        return
    
    print("\n🗺️ Creating Advanced Geoplots...")
    
    # 1. Basic Scatter Plot with Matplotlib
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
    save_matplotlib_figure(fig, "04_geographic_distribution_scatter")
    
    # 2. Density Heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create hexbin plot for density
    hexbin = ax.hexbin(df['Longitude'], df['Latitude'], 
                       gridsize=30, cmap='YlOrRd', 
                       mincnt=1, bins='log')
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Malaria Case Density Heatmap')
    
    # Add colorbar
    cb = plt.colorbar(hexbin, ax=ax)
    cb.set_label('Log Scale Density')
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "05_case_density_heatmap")
    
    # 3. Bubble Map with Plotly
    fig = px.scatter_mapbox(
        df,
        lat='Latitude',
        lon='Longitude',
        color='Severity',
        size='Age',
        hover_name='LGA',
        hover_data=['Age', 'Gender', 'Body Temp (°C)', 'Rainfall (mm)'],
        color_discrete_map={'Low': '#2ecc71', 'Moderate': '#f39c12', 'Severe': '#e74c3c'},
        title='Malaria Cases in Bayelsa State - Interactive Map',
        zoom=8,
        height=700
    )
    
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox_center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
        margin={"r":0,"t":40,"l":0,"b":0}
    )
    save_plotly_figure(fig, "06_interactive_bubble_map")
    
    # 4. Choropleth-like Heatmap
    fig = px.density_mapbox(
        df,
        lat='Latitude',
        lon='Longitude',
        z=df['Severity'].map({'Low': 1, 'Moderate': 2, 'Severe': 3}),
        radius=20,
        center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
        zoom=8,
        mapbox_style="open-street-map",
        title='Malaria Severity Heatmap',
        height=700
    )
    save_plotly_figure(fig, "07_severity_heatmap")
    
    # 5. LGA-based Choropleth (if we had LGA boundaries)
    try:
        # Create a synthetic choropleth using aggregated data
        fig = px.choropleth(
            lga_stats.reset_index(),
            locations='LGA',
            locationmode='geojson-id',
            color='Total_Cases',
            hover_name='LGA',
            hover_data=['Total_Cases', 'Severe', 'Moderate', 'Low', 'Age'],
            title='Malaria Cases by LGA (Choropleth)',
            color_continuous_scale='YlOrRd',
            labels={'Total_Cases': 'Total Cases'},
            height=600
        )
        
        fig.update_geos(
            visible=False,
            projection_type="mercator",
            center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
            fitbounds="locations"
        )
        
        save_plotly_figure(fig, "08_lga_choropleth")
    except Exception as e:
        print(f"⚠️ Could not create choropleth: {e}")
    
    # 6. Create Folium Interactive Maps (if available)
    if FOLIUM_AVAILABLE:
        create_folium_maps(df, lga_stats)
    
    # 7. Multi-panel Geographic Dashboard
    create_geographic_dashboard(df, lga_stats)
    
    print("✅ Advanced geoplots created successfully!")

def create_folium_maps(df, lga_stats):
    """Create interactive Folium maps"""
    
    # Calculate center of the data
    center_lat = df['Latitude'].mean()
    center_lon = df['Longitude'].mean()
    
    # 1. Basic Marker Map
    print("🗺️ Creating Folium maps...")
    
    m1 = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles='OpenStreetMap')
    
    # Add markers for each case
    for idx, row in df.head(100).iterrows():  # Limit to 100 for performance
        # Color code by severity
        color = 'green' if row['Severity'] == 'Low' else 'orange' if row['Severity'] == 'Moderate' else 'red'
        
        # Create popup text
        popup_text = f"""
        <b>LGA:</b> {row['LGA']}<br>
        <b>Severity:</b> {row['Severity']}<br>
        <b>Age:</b> {row['Age']}<br>
        <b>Gender:</b> {row['Gender']}<br>
        <b>Temp:</b> {row['Body Temp (°C)']}°C
        """
        
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=5,
            popup=popup_text,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7
        ).add_to(m1)
    
    save_folium_map(m1, "09_folium_marker_map")
    
    # 2. Heatmap
    m2 = folium.Map(location=[center_lat, center_lon], zoom_start=9)
    
    # Prepare heatmap data
    heat_data = [[row['Latitude'], row['Longitude']] for idx, row in df.iterrows()]
    
    # Add heatmap
    HeatMap(heat_data, radius=15, blur=10, max_zoom=1).add_to(m2)
    
    save_folium_map(m2, "10_folium_heatmap")
    
    # 3. Clustered Marker Map
    m3 = folium.Map(location=[center_lat, center_lon], zoom_start=9)
    
    marker_cluster = MarkerCluster().add_to(m3)
    
    # Add markers to cluster
    for idx, row in df.head(200).iterrows():  # Limit for performance
        color = 'green' if row['Severity'] == 'Low' else 'orange' if row['Severity'] == 'Moderate' else 'red'
        
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=3,
            popup=f"{row['LGA']} - {row['Severity']}",
            color=color,
            fill=True,
            fill_color=color
        ).add_to(marker_cluster)
    
    save_folium_map(m3, "11_folium_clustered_map")
    
    # 4. Severity-specific maps
    for severity in ['Low', 'Moderate', 'Severe']:
        m_severity = folium.Map(location=[center_lat, center_lon], zoom_start=9)
        
        subset = df[df['Severity'] == severity].head(100)
        severity_color = 'green' if severity == 'Low' else 'orange' if severity == 'Moderate' else 'red'
        
        for idx, row in subset.iterrows():
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=6,
                popup=f"{row['LGA']} - Age: {row['Age']}",
                color=severity_color,
                fill=True,
                fill_color=severity_color,
                fill_opacity=0.7
            ).add_to(m_severity)
        
        save_folium_map(m_severity, f"12_folium_{severity.lower()}_cases")

def create_geographic_dashboard(df, lga_stats):
    """Create a comprehensive geographic dashboard"""
    
    fig = plt.figure(figsize=(20, 15))
    
    # Subplot 1: Scatter plot with severity
    ax1 = plt.subplot(3, 3, 1)
    scatter = ax1.scatter(df['Longitude'], df['Latitude'], 
                         c=df['Severity'].map({'Low': 0, 'Moderate': 1, 'Severe': 2}),
                         cmap='RdYlGn_r', alpha=0.6, s=30)
    ax1.set_xlabel('Longitude')
    ax1.set_ylabel('Latitude')
    ax1.set_title('Case Locations by Severity')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax1, label='Severity (0=Low, 1=Moderate, 2=Severe)')
    
    # Subplot 2: Case density hexbin
    ax2 = plt.subplot(3, 3, 2)
    hexbin = ax2.hexbin(df['Longitude'], df['Latitude'], 
                       gridsize=25, cmap='YlOrRd', mincnt=1)
    ax2.set_xlabel('Longitude')
    ax2.set_ylabel('Latitude')
    ax2.set_title('Case Density')
    plt.colorbar(hexbin, ax=ax2, label='Number of Cases')
    
    # Subplot 3: Age distribution across geography
    ax3 = plt.subplot(3, 3, 3)
    scatter_age = ax3.scatter(df['Longitude'], df['Latitude'], 
                             c=df['Age'], cmap='viridis', alpha=0.6, s=30)
    ax3.set_xlabel('Longitude')
    ax3.set_ylabel('Latitude')
    ax3.set_title('Age Distribution Across Geography')
    plt.colorbar(scatter_age, ax=ax3, label='Age')
    
    # Subplot 4: Temperature distribution
    if 'Body Temp (°C)' in df.columns:
        ax4 = plt.subplot(3, 3, 4)
        scatter_temp = ax4.scatter(df['Longitude'], df['Latitude'], 
                                  c=df['Body Temp (°C)'], cmap='coolwarm', alpha=0.6, s=30)
        ax4.set_xlabel('Longitude')
        ax4.set_ylabel('Latitude')
        ax4.set_title('Body Temperature Distribution')
        plt.colorbar(scatter_temp, ax=ax4, label='Body Temp (°C)')
    
    # Subplot 5: LGA case counts bar chart
    ax5 = plt.subplot(3, 3, 5)
    top_lgas = lga_stats.head(8).reset_index()
    bars = ax5.barh(top_lgas['LGA'], top_lgas['Total_Cases'], color='steelblue')
    ax5.set_xlabel('Number of Cases')
    ax5.set_title('Top LGAs by Case Count')
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax5.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width)}', ha='left', va='center')
    
    # Subplot 6: Severity by LGA heatmap
    ax6 = plt.subplot(3, 3, 6)
    severity_cols = ['Low', 'Moderate', 'Severe']
    severity_data = lga_stats[severity_cols].head(10)
    im = ax6.imshow(severity_data.T, cmap='RdYlGn_r', aspect='auto')
    ax6.set_xticks(range(len(severity_data)))
    ax6.set_xticklabels(severity_data.index, rotation=45, ha='right')
    ax6.set_yticks(range(len(severity_cols)))
    ax6.set_yticklabels(severity_cols)
    ax6.set_title('Severity Distribution by LGA')
    plt.colorbar(im, ax=ax6, label='Percentage')
    
    # Subplot 7: Rainfall vs Geography (if available)
    if 'Rainfall (mm)' in df.columns:
        ax7 = plt.subplot(3, 3, 7)
        scatter_rain = ax7.scatter(df['Longitude'], df['Latitude'], 
                                  c=df['Rainfall (mm)'], cmap='Blues', alpha=0.6, s=30)
        ax7.set_xlabel('Longitude')
        ax7.set_ylabel('Latitude')
        ax7.set_title('Rainfall Distribution')
        plt.colorbar(scatter_rain, ax=ax7, label='Rainfall (mm)')
    
    # Subplot 8: Monthly trends if date available
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
            df['Month'] = df['Date'].dt.month
            monthly_cases = df.groupby('Month').size()
            
            ax8 = plt.subplot(3, 3, 8)
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            ax8.plot(range(1, 13), [monthly_cases.get(i, 0) for i in range(1, 13)], 
                    marker='o', linewidth=2)
            ax8.set_xlabel('Month')
            ax8.set_ylabel('Number of Cases')
            ax8.set_title('Monthly Case Trends')
            ax8.set_xticks(range(1, 13))
            ax8.set_xticklabels(months)
            ax8.grid(True, alpha=0.3)
        except:
            # If date parsing fails, create empty subplot
            ax8 = plt.subplot(3, 3, 8)
            ax8.text(0.5, 0.5, 'Date data unavailable', 
                    ha='center', va='center', transform=ax8.transAxes)
            ax8.axis('off')
    
    # Subplot 9: Legend/Summary
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    summary_text = f"""
    GEOGRAPHIC ANALYSIS SUMMARY
    
    Total Cases: {len(df):,}
    Number of LGAs: {df['LGA'].nunique()}
    
    Most Affected LGA:
    {lga_stats.index[0] if len(lga_stats) > 0 else 'N/A'}
    
    Highest Severe Cases:
    {lga_stats.sort_values('Severe', ascending=False).index[0] if len(lga_stats) > 0 else 'N/A'}
    
    Geographic Coverage:
    Lat: {df['Latitude'].min():.2f} to {df['Latitude'].max():.2f}
    Lon: {df['Longitude'].min():.2f} to {df['Longitude'].max():.2f}
    """
    
    ax9.text(0.05, 0.95, summary_text, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.suptitle('Comprehensive Geographic Analysis Dashboard - Bayelsa Malaria Data', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "13_geographic_dashboard")
    
    # Create additional Plotly dashboard
    if len(df) > 0:
        create_plotly_geographic_dashboard(df, lga_stats)

def create_plotly_geographic_dashboard(df, lga_stats):
    """Create an interactive Plotly geographic dashboard"""
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Case Density Map', 'Severity Distribution', 
                       'Age vs Severity', 'Top LGAs Analysis'),
        specs=[[{'type': 'scattermapbox'}, {'type': 'bar'}],
               [{'type': 'scatter'}, {'type': 'bar'}]],
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    # 1. Density Map
    fig.add_trace(
        go.Densitymapbox(
            lat=df['Latitude'],
            lon=df['Longitude'],
            z=df['Severity'].map({'Low': 1, 'Moderate': 2, 'Severe': 3}),
            radius=15,
            colorscale='Hot',
            showscale=True
        ),
        row=1, col=1
    )
    
    fig.update_mapboxes(
        row=1, col=1,
        style="open-street-map",
        center={"lat": df['Latitude'].mean(), "lon": df['Longitude'].mean()},
        zoom=8
    )
    
    # 2. Severity Distribution by LGA (top 10)
    top_lgas = lga_stats.head(10).reset_index()
    
    fig.add_trace(
        go.Bar(
            x=top_lgas['LGA'],
            y=top_lgas['Total_Cases'],
            name='Total Cases',
            marker_color='steelblue'
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(
            x=top_lgas['LGA'],
            y=top_lgas['Severe'],
            name='Severe Cases',
            marker_color='red'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="LGA", row=1, col=2, tickangle=45)
    fig.update_yaxes(title_text="Number of Cases", row=1, col=2)
    
    # 3. Age vs Severity Scatter
    severity_colors = {'Low': '#2ecc71', 'Moderate': '#f39c12', 'Severe': '#e74c3c'}
    
    for severity in df['Severity'].unique():
        subset = df[df['Severity'] == severity]
        fig.add_trace(
            go.Scatter(
                x=subset['Longitude'],
                y=subset['Latitude'],
                mode='markers',
                name=severity,
                marker=dict(
                    size=subset['Age']/5,
                    color=severity_colors[severity],
                    opacity=0.6,
                    line=dict(width=0.5, color='white')
                ),
                text=subset.apply(lambda row: f"LGA: {row['LGA']}<br>Age: {row['Age']}<br>Severity: {row['Severity']}", axis=1),
                hoverinfo='text'
            ),
            row=2, col=1
        )
    
    fig.update_xaxes(title_text="Longitude", row=2, col=1)
    fig.update_yaxes(title_text="Latitude", row=2, col=1)
    
    # 4. Severity Percentage by LGA
    severity_percent = top_lgas[['Low', 'Moderate', 'Severe']].values
    
    for i, severity in enumerate(['Low', 'Moderate', 'Severe']):
        fig.add_trace(
            go.Bar(
                x=top_lgas['LGA'],
                y=top_lgas[severity],
                name=severity,
                marker_color=severity_colors[severity],
                opacity=0.7
            ),
            row=2, col=2
        )
    
    fig.update_xaxes(title_text="LGA", row=2, col=2, tickangle=45)
    fig.update_yaxes(title_text="Percentage (%)", row=2, col=2)
    fig.update_layout(barmode='stack', row=2, col=2)
    
    # Update layout
    fig.update_layout(
        height=1000,
        showlegend=True,
        title_text="Interactive Geographic Dashboard - Malaria Analysis",
        template=plotly_template
    )
    
    save_plotly_figure(fig, "14_interactive_geographic_dashboard")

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
    
    return age_stats, gender_severity

def create_demographic_visualizations(df, age_stats, gender_severity):
    """Create and save demographic visualizations"""
    
    # Age Distribution by Severity - Box Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    data_by_severity = [df[df['Severity'] == severity]['Age'] for severity in df['Severity'].unique()]
    severity_labels = sorted(df['Severity'].unique())
    
    box = ax.boxplot(data_by_severity, labels=severity_labels, patch_artist=True)
    
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_xlabel('Severity Level')
    ax.set_ylabel('Age')
    ax.set_title('Age Distribution by Malaria Severity')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_matplotlib_figure(fig, "15_age_by_severity_boxplot")
    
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
    
    ax1.text(0.05, 0.95, insights_text, fontsize=10, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax1.set_title('Key Insights', fontsize=14, fontweight='bold')
    
    # 2. Geographic Coverage
    ax2 = plt.subplot(2, 2, 2)
    
    if 'Latitude' in df.columns and 'Longitude' in df.columns:
        scatter = ax2.scatter(df['Longitude'], df['Latitude'], 
                            alpha=0.3, s=10, color='blue')
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.set_title('Geographic Coverage')
        ax2.grid(True, alpha=0.3)
    else:
        ax2.axis('off')
        ax2.text(0.5, 0.5, 'No geographic data available', 
                ha='center', va='center', fontsize=12)
    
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
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    ax4.set_title('Severity Distribution', fontsize=14, fontweight='bold')
    
    plt.suptitle('Comprehensive Malaria Analysis Report - Bayelsa State', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_matplotlib_figure(fig, "16_comprehensive_report")
    
    print("\n" + insights_text)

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
        create_basic_geographic_plots(df, lga_stats)
        
        # 2. Advanced Geoplots (including maps)
        print("\n🗺️ Creating Advanced Geoplots...")
        create_advanced_geoplots(df, lga_stats)
        
        # 3. Demographic Analysis
        print("\n👥 Analyzing Demographic Factors...")
        age_stats, gender_severity = analyze_demographic_factors(df)
        create_demographic_visualizations(df, age_stats, gender_severity)
        
        # 4. Generate Comprehensive Report
        print("\n📊 Generating Comprehensive Report...")
        generate_comprehensive_report(df, lga_stats)
        
        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETE!")
        print("="*60)
        print(f"📈 All visualizations have been saved in: {ANALYSIS_FOLDER}/")
        print("\n🗺️ GEOGRAPHIC VISUALIZATIONS CREATED:")
        print("   1. Basic scatter plots (PNG)")
        print("   2. Density heatmaps (PNG)")
        print("   3. Interactive bubble maps (Plotly PNG)")
        print("   4. Choropleth-style maps (Plotly PNG)")
        print("   5. Interactive Folium maps (HTML + PNG)")
        print("   6. Comprehensive geographic dashboard (PNG)")
        print("   7. Interactive Plotly dashboard (PNG)")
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
    required_packages = ['plotly', 'kaleido', 'geopandas', 'shapely', 'folium']
    import subprocess
    import sys
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    # Also install contextily for base maps
    try:
        import contextily
    except ImportError:
        print("Installing contextily...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "contextily"])
    
    main()