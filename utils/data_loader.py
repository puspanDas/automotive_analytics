"""
data_loader.py — Data ingestion utilities and sample automotive dataset generator.
"""

import pandas as pd
import numpy as np
import io
import csv
import streamlit as st
from datetime import datetime, timedelta
from utils import chunk_engine
from utils.feather_cache import write_feather_cache, read_feather_cache, is_cache_valid, clear_cache


def load_uploaded_file(uploaded_file):
    """Load a user-uploaded file (CSV, JSON, XLSX) into a pandas DataFrame.
    Uses Feather cache for zero-copy memory-mapped re-reads when available."""
    try:
        name = uploaded_file.name.lower()
        raw_bytes = uploaded_file.read()

        # Fast path: if feather cache matches, use zero-copy memory-mapped read
        if is_cache_valid(raw_bytes):
            df = read_feather_cache()
            if df is not None:
                return df, raw_bytes

        if name.endswith('.json'):
            df = pd.read_json(io.BytesIO(raw_bytes))
        elif name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(raw_bytes), engine='openpyxl')
        elif name.endswith('.csv'):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding='utf-8', engine='pyarrow')
            except Exception:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding='cp1252')
        else:
            st.error(f"Unsupported file format: {name}")
            return None, None

        # Write to feather cache for future zero-copy reads
        write_feather_cache(df, raw_bytes)

        return df, raw_bytes
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None, None


def load_uploaded_file_chunked(raw_bytes, filename, mode='chunk'):
    """
    Load an uploaded file using the chunk engine.
    Writes result to Feather cache for zero-copy re-reads.
    """
    try:
        name = filename.lower()

        # Fast path: feather cache hit
        if is_cache_valid(raw_bytes):
            df = read_feather_cache()
            if df is not None:
                metadata = {
                    'total_rows': len(df), 'sample_rows': len(df),
                    'columns': len(df.columns), 'strategy': 'feather_cache',
                    'file_size_mb': round(chunk_engine.get_file_size_mb(raw_bytes), 1),
                    'sampled': False,
                }
                return df, metadata

        # Chunk engine only supports CSV — other formats are always loaded fully
        if not name.endswith('.csv'):
            if name.endswith('.json'):
                df = pd.read_json(io.BytesIO(raw_bytes))
            elif name.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(io.BytesIO(raw_bytes), engine='openpyxl')
            else:
                st.error(f"Unsupported file format: {filename}")
                return None, None

            metadata = {
                'total_rows': len(df), 'sample_rows': len(df),
                'columns': len(df.columns), 'strategy': 'full_load',
                'file_size_mb': round(chunk_engine.get_file_size_mb(raw_bytes), 1),
                'sampled': False,
            }
            write_feather_cache(df, raw_bytes)
            return df, metadata

        # CSV — use chunk engine based on selected mode
        if mode == 'chunk':
            df, metadata = chunk_engine.load_csv_chunked(raw_bytes)
        else:
            df, metadata = chunk_engine.load_csv_full(raw_bytes)

        # Cache the result for zero-copy re-reads
        write_feather_cache(df, raw_bytes)

        return df, metadata

    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None, None


def get_column_info(df):
    """Get comprehensive column metadata for a DataFrame."""
    info = []
    for col in df.columns:
        col_data = {
            'column': col,
            'dtype': str(df[col].dtype),
            'non_null': df[col].notna().sum(),
            'null_count': df[col].isna().sum(),
            'null_pct': round(df[col].isna().mean() * 100, 1),
            'unique': df[col].nunique(),
            'unique_pct': round(df[col].nunique() / len(df) * 100, 1) if len(df) > 0 else 0,
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            col_data['category'] = 'numeric'
            col_data['mean'] = round(df[col].mean(), 2) if df[col].notna().any() else None
            col_data['std'] = round(df[col].std(), 2) if df[col].notna().any() else None
            col_data['min'] = df[col].min() if df[col].notna().any() else None
            col_data['max'] = df[col].max() if df[col].notna().any() else None
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_data['category'] = 'datetime'
        else:
            col_data['category'] = 'categorical'
            if df[col].nunique() <= 20:
                col_data['top_values'] = df[col].value_counts().head(5).to_dict()
        info.append(col_data)
    return info


@st.cache_data
def generate_ev_fleet_data(n=500):
    """Generate realistic Electric Vehicle fleet performance dataset."""
    np.random.seed(42)
    
    models = ['Tesla Model 3', 'Tesla Model Y', 'Nissan Leaf', 'Chevy Bolt EV', 
              'BMW iX3', 'Hyundai Ioniq 5', 'Ford Mustang Mach-E', 'VW ID.4',
              'Kia EV6', 'Rivian R1T']
    regions = ['North America', 'Europe', 'Asia Pacific', 'Middle East']
    climates = ['Cold', 'Temperate', 'Hot', 'Tropical']
    
    base_date = datetime(2024, 1, 1)
    
    data = {
        'Vehicle_ID': [f'EV-{i:04d}' for i in range(1, n + 1)],
        'Model': np.random.choice(models, n),
        'Year': np.random.choice([2021, 2022, 2023, 2024], n, p=[0.15, 0.25, 0.35, 0.25]),
        'Region': np.random.choice(regions, n, p=[0.4, 0.3, 0.2, 0.1]),
        'Climate': np.random.choice(climates, n, p=[0.25, 0.35, 0.25, 0.15]),
        'Battery_Capacity_kWh': np.round(np.random.uniform(40, 100, n), 1),
        'Battery_Health_Pct': np.round(np.clip(np.random.normal(92, 6, n), 65, 100), 1),
        'Range_km': np.round(np.random.uniform(200, 520, n), 0).astype(int),
        'Mileage_km': np.round(np.random.exponential(35000, n), 0).astype(int),
        'Charging_Cycles': np.random.randint(50, 1200, n),
        'Avg_Charging_Speed_kW': np.round(np.random.uniform(7, 250, n), 1),
        'Avg_Ambient_Temp_C': np.round(np.random.uniform(-10, 45, n), 1),
        'Energy_Consumption_kWh_per_100km': np.round(np.random.uniform(13, 25, n), 1),
        'Last_Service_Date': [(base_date + timedelta(days=int(np.random.uniform(0, 365)))).strftime('%Y-%m-%d') for _ in range(n)],
        'Tire_Pressure_PSI': np.round(np.random.normal(35, 3, n), 1),
        'Regen_Braking_Efficiency_Pct': np.round(np.clip(np.random.normal(72, 8, n), 40, 95), 1),
    }
    
    # Add correlated degradation
    df = pd.DataFrame(data)
    df['Range_km'] = np.round(df['Range_km'] * (df['Battery_Health_Pct'] / 100) * 
                               np.where(df['Avg_Ambient_Temp_C'] < 0, 0.82, 
                                        np.where(df['Avg_Ambient_Temp_C'] > 35, 0.9, 1.0)), 0).astype(int)
    
    # Inject some anomalies for Breeze AI to detect
    anomaly_idx = np.random.choice(n, size=int(n * 0.03), replace=False)
    df.loc[anomaly_idx, 'Battery_Health_Pct'] = np.round(np.random.uniform(45, 60, len(anomaly_idx)), 1)
    df.loc[anomaly_idx, 'Range_km'] = np.random.randint(80, 150, len(anomaly_idx))
    
    # Inject some missing values
    missing_idx = np.random.choice(n, size=int(n * 0.04), replace=False)
    df.loc[missing_idx[:len(missing_idx)//2], 'Tire_Pressure_PSI'] = np.nan
    df.loc[missing_idx[len(missing_idx)//2:], 'Avg_Charging_Speed_kW'] = np.nan
    
    return df


@st.cache_data
def generate_recall_data(n=300):
    """Generate vehicle recall and reliability dataset."""
    np.random.seed(123)
    
    manufacturers = ['Toyota', 'Honda', 'Ford', 'GM', 'BMW', 'Mercedes', 'Hyundai', 'Kia', 'Tesla', 'Volkswagen']
    components = ['Airbag', 'Brakes', 'Steering', 'Engine', 'Transmission', 'Electrical', 
                  'Fuel System', 'Suspension', 'Battery Pack', 'Software/ECU']
    severity = ['Low', 'Medium', 'High', 'Critical']
    failure_types = ['Wear', 'Manufacturing Defect', 'Design Flaw', 'Software Bug', 'Material Fatigue', 'Corrosion']
    status_opts = ['Open', 'Resolved', 'Under Investigation', 'Recalled']
    
    data = {
        'Recall_ID': [f'RC-{i:05d}' for i in range(1, n + 1)],
        'Manufacturer': np.random.choice(manufacturers, n),
        'Model_Year': np.random.randint(2018, 2025, n),
        'Component': np.random.choice(components, n),
        'Failure_Type': np.random.choice(failure_types, n),
        'Severity': np.random.choice(severity, n, p=[0.3, 0.35, 0.25, 0.1]),
        'Mileage_At_Failure_km': np.round(np.random.exponential(50000, n), 0).astype(int),
        'Vehicles_Affected': np.random.randint(100, 500000, n),
        'Complaints_Filed': np.random.randint(1, 5000, n),
        'Injuries_Reported': np.random.poisson(2, n),
        'Repair_Cost_USD': np.round(np.random.uniform(50, 15000, n), 2),
        'Status': np.random.choice(status_opts, n, p=[0.2, 0.4, 0.2, 0.2]),
        'Date_Reported': [(datetime(2023, 1, 1) + timedelta(days=int(np.random.uniform(0, 730)))).strftime('%Y-%m-%d') for _ in range(n)],
        'Crash_Rating': np.random.randint(1, 6, n),
        'Warranty_Claim': np.random.choice(['Yes', 'No'], n, p=[0.65, 0.35]),
    }
    
    df = pd.DataFrame(data)
    
    # Inject missing
    miss_idx = np.random.choice(n, size=int(n * 0.05), replace=False)
    df.loc[miss_idx[:5], 'Repair_Cost_USD'] = np.nan
    df.loc[miss_idx[5:10], 'Mileage_At_Failure_km'] = np.nan
    
    return df


@st.cache_data
def generate_fleet_telemetry(n=1000):
    """Generate fleet telemetry and emissions dataset."""
    np.random.seed(77)
    
    vehicle_types = ['Sedan', 'SUV', 'Truck', 'Van', 'Hatchback']
    fuel_types = ['Gasoline', 'Diesel', 'Hybrid', 'Electric', 'CNG']
    drive_conditions = ['City', 'Highway', 'Mixed', 'Off-road']
    engine_sizes = [1.0, 1.2, 1.5, 1.6, 2.0, 2.4, 3.0, 3.5, 4.0, 5.0]
    
    base_date = datetime(2024, 1, 1)
    
    data = {
        'Trip_ID': [f'TRP-{i:06d}' for i in range(1, n + 1)],
        'Vehicle_Type': np.random.choice(vehicle_types, n, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
        'Fuel_Type': np.random.choice(fuel_types, n, p=[0.35, 0.2, 0.2, 0.15, 0.1]),
        'Engine_Size_L': np.random.choice(engine_sizes, n),
        'Drive_Condition': np.random.choice(drive_conditions, n, p=[0.35, 0.3, 0.25, 0.1]),
        'Speed_kmh': np.round(np.clip(np.random.normal(65, 25, n), 5, 180), 1),
        'RPM': np.random.randint(800, 6500, n),
        'Torque_Nm': np.round(np.random.uniform(80, 650, n), 1),
        'Fuel_Consumption_L_per_100km': np.round(np.clip(np.random.normal(8.5, 3.5, n), 1.5, 25), 1),
        'CO2_Emissions_g_per_km': np.round(np.clip(np.random.normal(140, 50, n), 0, 350), 1),
        'NOx_ppm': np.round(np.clip(np.random.exponential(30, n), 0, 200), 1),
        'Distance_km': np.round(np.random.uniform(5, 500, n), 1),
        'Trip_Duration_min': np.random.randint(5, 480, n),
        'Idle_Time_min': np.random.randint(0, 60, n),
        'Ambient_Temp_C': np.round(np.random.uniform(-5, 42, n), 1),
        'Horsepower': np.random.randint(70, 450, n),
        'Odometer_km': np.round(np.random.uniform(1000, 250000, n), 0).astype(int),
        'Date': [(base_date + timedelta(days=int(np.random.uniform(0, 365)))).strftime('%Y-%m-%d') for _ in range(n)],
    }
    
    df = pd.DataFrame(data)
    
    # Make EV rows have 0 emissions
    ev_mask = df['Fuel_Type'] == 'Electric'
    df.loc[ev_mask, 'CO2_Emissions_g_per_km'] = 0
    df.loc[ev_mask, 'NOx_ppm'] = 0
    df.loc[ev_mask, 'Fuel_Consumption_L_per_100km'] = np.round(np.random.uniform(14, 20, ev_mask.sum()), 1)  # kWh equivalent
    
    # Inject missing + duplicates
    miss_idx = np.random.choice(n, size=int(n * 0.03), replace=False)
    df.loc[miss_idx, 'NOx_ppm'] = np.nan
    
    # Add some duplicate rows for cleaning demo
    dup_rows = df.sample(n=int(n * 0.02), random_state=42)
    df = pd.concat([df, dup_rows], ignore_index=True)
    
    return df


SAMPLE_DATASETS = {
    '🔋 EV Fleet Performance': {
        'generator': generate_ev_fleet_data,
        'description': 'Electric vehicle fleet data — battery health, range, charging cycles, energy consumption across 500 vehicles.',
        'rows': 500,
        'icon': '🔋'
    },
    '⚠️ Vehicle Recalls & Reliability': {
        'generator': generate_recall_data,
        'description': 'Vehicle recall records — component failures, severity ratings, repair costs, warranty claims across 300 incidents.',
        'rows': 300,
        'icon': '⚠️'
    },
    '🛣️ Fleet Telemetry & Emissions': {
        'generator': generate_fleet_telemetry,
        'description': 'Trip-level fleet telemetry — speed, RPM, fuel consumption, CO2/NOx emissions, torque across 1000+ trips.',
        'rows': 1020,
        'icon': '🛣️'
    },
}
