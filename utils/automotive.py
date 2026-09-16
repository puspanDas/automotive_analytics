"""
automotive.py — Specialized automotive calculation engines with auto-column detection.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.chart_builder import _apply_theme, _build_chart_colors, _get_theme_colors


# ══════════════════════════════════════════════════════
# Column Auto-Detection Heuristics
# ══════════════════════════════════════════════════════

COLUMN_PATTERNS = {
    'battery_health': ['battery_health', 'batt_health', 'soh', 'state_of_health', 'battery_pct', 'battery_health_pct'],
    'battery_capacity': ['battery_capacity', 'batt_cap', 'capacity_kwh', 'battery_capacity_kwh'],
    'range': ['range', 'range_km', 'range_mi', 'driving_range', 'estimated_range'],
    'mileage': ['mileage', 'mileage_km', 'odometer', 'odometer_km', 'total_km', 'distance'],
    'charging_cycles': ['charging_cycles', 'charge_cycles', 'cycles'],
    'temperature': ['temp', 'temperature', 'ambient_temp', 'avg_ambient_temp', 'ambient_temp_c', 'avg_ambient_temp_c'],
    'fuel_consumption': ['fuel_consumption', 'fuel_consumption_l', 'l_per_100km', 'fuel_consumption_l_per_100km', 'mpg'],
    'co2': ['co2', 'co2_emissions', 'co2_g_per_km', 'co2_emissions_g_per_km', 'carbon'],
    'nox': ['nox', 'nox_ppm', 'nox_emissions'],
    'speed': ['speed', 'speed_kmh', 'speed_mph', 'avg_speed', 'velocity'],
    'rpm': ['rpm', 'engine_rpm', 'rev'],
    'torque': ['torque', 'torque_nm', 'engine_torque'],
    'horsepower': ['horsepower', 'hp', 'power_hp', 'bhp', 'power'],
    'engine_size': ['engine_size', 'engine_size_l', 'displacement', 'engine_cc'],
    'vehicle_type': ['vehicle_type', 'type', 'body_type', 'category'],
    'fuel_type': ['fuel_type', 'fuel', 'powertrain'],
    'model': ['model', 'vehicle_model', 'car_model'],
    'manufacturer': ['manufacturer', 'make', 'brand', 'oem'],
    'component': ['component', 'part', 'system', 'part_name'],
    'severity': ['severity', 'risk_level', 'priority'],
    'failure_type': ['failure_type', 'defect', 'issue_type'],
    'repair_cost': ['repair_cost', 'cost', 'repair_cost_usd', 'cost_usd'],
    'energy_consumption': ['energy_consumption', 'kwh_per_100km', 'energy_consumption_kwh_per_100km', 'consumption'],
    'regen_braking': ['regen', 'regen_braking', 'regenerative', 'regen_braking_efficiency_pct'],
    'idle_time': ['idle_time', 'idle', 'idle_time_min'],
    'drive_condition': ['drive_condition', 'driving_condition', 'road_type', 'drive_mode'],
    'date': ['date', 'timestamp', 'datetime', 'report_date', 'last_service_date', 'date_reported'],
}


def detect_columns(df):
    """Auto-detect automotive-relevant columns from a DataFrame."""
    detected = {}
    df_cols_lower = {col: col.lower().replace(' ', '_') for col in df.columns}
    
    for field, patterns in COLUMN_PATTERNS.items():
        for orig_col, lower_col in df_cols_lower.items():
            if lower_col in patterns or any(p in lower_col for p in patterns):
                detected[field] = orig_col
                break
    
    return detected


# ══════════════════════════════════════════════════════
# AI Smart Command Parser
# ══════════════════════════════════════════════════════

from difflib import get_close_matches

# Natural-language aliases for analysis types
_ANALYSIS_ALIASES = {
    'fuel_efficiency': [
        'fuel', 'fuel efficiency', 'mpg', 'consumption', 'fuel economy',
        'gas mileage', 'fuel analysis', 'efficiency',
    ],
    'ev_battery': [
        'battery', 'ev', 'ev battery', 'battery health', 'soh',
        'state of health', 'charging', 'electric vehicle', 'battery analysis',
    ],
    'reliability': [
        'reliability', 'failure', 'defect', 'recall', 'component',
        'quality', 'reliability analysis', 'defects', 'failures',
    ],
    'emissions': [
        'emissions', 'co2', 'nox', 'carbon', 'pollution',
        'emission', 'exhaust', 'emissions analysis', 'environment',
    ],
    'performance': [
        'performance', 'rpm', 'torque', 'horsepower', 'hp',
        'power', 'engine', 'performance curve', 'power curve',
    ],
}

# Natural-language aliases for canonical field names
_FIELD_ALIASES = {
    'battery_health':     ['battery', 'health', 'soh', 'battery health', 'batt', 'state of health'],
    'battery_capacity':   ['capacity', 'battery capacity', 'batt cap', 'kwh capacity'],
    'range':              ['range', 'driving range', 'estimated range', 'distance range'],
    'mileage':            ['mileage', 'odometer', 'odo', 'km driven', 'miles', 'distance driven'],
    'charging_cycles':    ['cycles', 'charging', 'charge cycles', 'charges'],
    'temperature':        ['temp', 'temperature', 'ambient', 'climate', 'weather'],
    'fuel_consumption':   ['fuel', 'fuel consumption', 'mpg', 'l/100km', 'gallons', 'gas'],
    'co2':                ['co2', 'carbon', 'carbon dioxide', 'co2 emissions'],
    'nox':                ['nox', 'nitrogen oxide', 'nox emissions'],
    'speed':              ['speed', 'velocity', 'kmh', 'mph', 'avg speed'],
    'rpm':                ['rpm', 'revs', 'revolutions', 'engine rpm'],
    'torque':             ['torque', 'nm', 'newton meter', 'engine torque'],
    'horsepower':         ['horsepower', 'hp', 'bhp', 'power', 'brake horsepower'],
    'engine_size':        ['engine size', 'displacement', 'cc', 'litre', 'liter', 'engine'],
    'vehicle_type':       ['type', 'vehicle type', 'body', 'body type', 'category', 'segment'],
    'fuel_type':          ['fuel type', 'powertrain', 'drivetrain', 'fuel kind'],
    'model':              ['model', 'car model', 'vehicle model'],
    'manufacturer':       ['manufacturer', 'make', 'brand', 'oem', 'company'],
    'component':          ['component', 'part', 'system', 'module', 'part name'],
    'severity':           ['severity', 'risk', 'priority', 'risk level', 'sev'],
    'failure_type':       ['failure type', 'defect', 'issue', 'fault', 'failure'],
    'repair_cost':        ['cost', 'repair cost', 'price', 'expense', 'repair'],
    'energy_consumption': ['energy', 'kwh', 'energy consumption', 'kwh/100km', 'wh/km'],
    'regen_braking':      ['regen', 'regenerative', 'regen braking', 'energy recovery'],
    'idle_time':          ['idle', 'idle time', 'idling'],
    'drive_condition':    ['drive condition', 'road type', 'driving condition', 'road', 'terrain'],
    'date':               ['date', 'time', 'timestamp', 'datetime', 'when'],
}


def _fuzzy_match_column(hint, df_columns):
    """Find the best matching column in the DataFrame for a user-supplied hint.
    
    Uses a multi-pass strategy:
      1. Exact case-insensitive match
      2. Substring containment (hint in column OR column in hint)
      3. difflib fuzzy match (60% cutoff)
    
    Returns the best matching column name or None.
    """
    hint_lower = hint.lower().strip()
    cols_lower = {col.lower().replace(' ', '_'): col for col in df_columns}
    
    # Pass 1: exact match
    if hint_lower.replace(' ', '_') in cols_lower:
        return cols_lower[hint_lower.replace(' ', '_')]
    
    # Pass 2: substring containment
    candidates = []
    for col_lower, orig_col in cols_lower.items():
        if hint_lower in col_lower or col_lower in hint_lower:
            candidates.append((len(col_lower), orig_col))
    if candidates:
        candidates.sort()  # prefer shorter (more specific) match
        return candidates[0][1]
    
    # Pass 3: fuzzy match via difflib
    all_lower = list(cols_lower.keys())
    matches = get_close_matches(hint_lower.replace(' ', '_'), all_lower, n=1, cutoff=0.5)
    if matches:
        return cols_lower[matches[0]]
    
    return None


def _resolve_field_name(user_field):
    """Map a user-typed field name (e.g., 'battery', 'kwh') to a canonical field key."""
    user_lower = user_field.lower().strip()
    
    # Direct canonical name match
    if user_lower.replace(' ', '_') in COLUMN_PATTERNS:
        return user_lower.replace(' ', '_')
    
    # Alias match
    best_field = None
    best_score = 0
    for field, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            if user_lower == alias:
                return field
            if user_lower in alias or alias in user_lower:
                score = len(alias)
                if score > best_score:
                    best_score = score
                    best_field = field
    
    if best_field:
        return best_field
    
    # Fuzzy match against all alias strings
    all_aliases = []
    for field, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            all_aliases.append((alias, field))
    
    alias_strings = [a[0] for a in all_aliases]
    matches = get_close_matches(user_lower, alias_strings, n=1, cutoff=0.5)
    if matches:
        for alias, field in all_aliases:
            if alias == matches[0]:
                return field
    
    return None


def _resolve_analysis_name(user_text):
    """Map user text like 'battery', 'fuel', 'emissions' to an analysis key."""
    user_lower = user_text.lower().strip()
    
    # Direct key match
    if user_lower.replace(' ', '_') in ANALYSIS_CATALOG:
        return user_lower.replace(' ', '_')
    
    # Alias match
    best_key = None
    best_score = 0
    for key, aliases in _ANALYSIS_ALIASES.items():
        for alias in aliases:
            if user_lower == alias:
                return key
            if user_lower in alias or alias in user_lower:
                score = len(alias)
                if score > best_score:
                    best_score = score
                    best_key = key
    
    return best_key


def parse_ai_commands(command_text, df):
    """Parse natural-language commands and return column mappings + analysis to run.
    
    Supported command formats:
        field = column_hint     → Map a field (e.g. 'battery = Battery_Health_Pct')
        field = hint            → Fuzzy-match hint to a column (e.g. 'range = kwh')
        analyze <type>          → Select analysis type (e.g. 'analyze battery')
        run <type>              → Same as analyze
        <type>                  → Just the analysis name (e.g. 'battery')
    
    Multiple commands can be separated by newlines or semicolons.
    
    Returns:
        dict with keys:
            'mapping': {canonical_field: actual_column_name, ...}
            'analysis': analysis_key or None
            'log': list of human-readable log messages
    """
    mapping = {}
    analysis_key = None
    log = []
    
    if not command_text or not command_text.strip():
        return {'mapping': {}, 'analysis': None, 'log': []}
    
    # Split on newlines and semicolons
    lines = []
    for line in command_text.replace(';', '\n').split('\n'):
        line = line.strip()
        if line:
            lines.append(line)
    
    for line in lines:
        # ── "analyze <type>" or "run <type>" commands ──
        for prefix in ['analyze ', 'run ', 'analyse ']:
            if line.lower().startswith(prefix):
                analysis_hint = line[len(prefix):].strip()
                resolved = _resolve_analysis_name(analysis_hint)
                if resolved:
                    analysis_key = resolved
                    name = ANALYSIS_CATALOG[resolved]['name']
                    log.append(f"✅ Analysis selected: **{name}**")
                else:
                    log.append(f"⚠️ Could not find analysis matching '{analysis_hint}'")
                break
        else:
            # ── "field = column_hint" mapping commands ──
            if '=' in line:
                parts = line.split('=', 1)
                left = parts[0].strip()
                right = parts[1].strip()
                
                # Resolve left side to a canonical field
                field = _resolve_field_name(left)
                if not field:
                    log.append(f"⚠️ Unknown field: '{left}'")
                    continue
                
                # Resolve right side to an actual column
                col = _fuzzy_match_column(right, df.columns.tolist())
                if col:
                    mapping[field] = col
                    field_label = field.replace('_', ' ').title()
                    log.append(f"✅ **{field_label}** → `{col}`")
                else:
                    log.append(f"⚠️ No column matching '{right}' found in your dataset")
            else:
                # ── Single word — could be an analysis name ──
                resolved = _resolve_analysis_name(line)
                if resolved:
                    analysis_key = resolved
                    name = ANALYSIS_CATALOG[resolved]['name']
                    log.append(f"✅ Analysis selected: **{name}**")
                else:
                    # Try as a field = auto-detect from column names
                    field = _resolve_field_name(line)
                    if field:
                        col = _fuzzy_match_column(line, df.columns.tolist())
                        if col:
                            mapping[field] = col
                            field_label = field.replace('_', ' ').title()
                            log.append(f"✅ **{field_label}** → `{col}`")
                        else:
                            log.append(f"ℹ️ Recognized field '{field.replace('_', ' ').title()}' but no matching column found.")
                    else:
                        log.append(f"⚠️ Could not understand: '{line}'")
    
    return {'mapping': mapping, 'analysis': analysis_key, 'log': log}


# ══════════════════════════════════════════════════════
# Analysis Engines
# ══════════════════════════════════════════════════════

ANALYSIS_CATALOG = {
    'fuel_efficiency': {
        'name': '⛽ Fuel Efficiency Analyzer',
        'why': 'Identifies which vehicle types, engine sizes, and driving conditions yield the best/worst fuel economy. Critical for fleet cost optimization and regulatory compliance.',
        'required': ['fuel_consumption'],
        'optional': ['vehicle_type', 'engine_size', 'drive_condition', 'speed', 'fuel_type'],
    },
    'ev_battery': {
        'name': '🔋 EV Battery Health Dashboard',
        'why': 'Reveals battery degradation patterns, range anxiety factors, and charging behavior impacts. Essential for predicting EV resale value and maintenance scheduling.',
        'required': ['battery_health'],
        'optional': ['range', 'mileage', 'charging_cycles', 'temperature', 'energy_consumption', 'battery_capacity'],
    },
    'reliability': {
        'name': '⚙️ Vehicle Reliability Scorer',
        'why': 'Quantifies component failure rates by manufacturer and mileage brackets. Helps identify systemic quality issues before they become costly recalls.',
        'required': ['component'],
        'optional': ['severity', 'failure_type', 'manufacturer', 'mileage', 'repair_cost'],
    },
    'emissions': {
        'name': '🌍 Emissions Profiler',
        'why': 'Benchmarks CO2/NOx output across vehicle categories to identify compliance risks and environmental impact. Critical for meeting EPA/Euro emission standards.',
        'required': ['co2'],
        'optional': ['nox', 'vehicle_type', 'fuel_type', 'engine_size', 'speed'],
    },
    'performance': {
        'name': '💨 Performance Curve Plotter',
        'why': 'Visualizes torque/RPM/horsepower relationships to understand engine performance characteristics. Useful for powertrain calibration and vehicle comparison.',
        'required': ['rpm'],
        'optional': ['torque', 'horsepower', 'speed', 'engine_size'],
    },
}


def get_available_analyses(df, custom_mapping=None):
    """Determine which analyses can be run on the current dataset."""
    detected = detect_columns(df)
    if custom_mapping:
        detected.update(custom_mapping)
    
    available = []
    
    for key, config in ANALYSIS_CATALOG.items():
        required_found = all(r in detected and detected[r] in df.columns for r in config['required'])
        if required_found:
            matched_optional = [o for o in config['optional'] if o in detected and detected[o] in df.columns]
            available.append({
                'key': key,
                'name': config['name'],
                'why': config['why'],
                'required_cols': {r: detected[r] for r in config['required']},
                'optional_cols': {o: detected[o] for o in matched_optional},
                'completeness': len(matched_optional) / max(len(config['optional']), 1),
            })
    
    return available, detected


def _coerce_numeric(df, cols, keys):
    """Safely force expected numeric columns to numeric dtype to prevent crashes."""
    for k in keys:
        if k in cols and cols[k] in df.columns:
            df[cols[k]] = pd.to_numeric(df[cols[k]], errors='coerce')


def run_fuel_efficiency(df, cols):
    """Run fuel efficiency analysis and return charts + insights."""
    _coerce_numeric(df, cols, ['fuel_consumption', 'engine_size', 'speed'])
    results = {'charts': [], 'insights': []}
    fuel_col = cols['fuel_consumption']
    
    colors = _build_chart_colors()
    tc = _get_theme_colors()
    
    # Overall distribution
    fig = px.histogram(df, x=fuel_col, nbins=30, 
                       title='Fuel Consumption Distribution',
                       color_discrete_sequence=[tc['primary']], opacity=0.8)
    results['charts'].append(_apply_theme(fig))
    
    avg_fuel = df[fuel_col].mean()
    results['insights'].append(f"📊 Average fuel consumption: **{avg_fuel:.1f}** L/100km")
    
    # By vehicle type
    if 'vehicle_type' in cols:
        vt_col = cols['vehicle_type']
        fig = px.box(df, x=vt_col, y=fuel_col, color=vt_col,
                     title='Fuel Consumption by Vehicle Type',
                     color_discrete_sequence=colors)
        results['charts'].append(_apply_theme(fig))
        
        best = df.groupby(vt_col)[fuel_col].mean().idxmin()
        worst = df.groupby(vt_col)[fuel_col].mean().idxmax()
        results['insights'].append(f"🏆 Most efficient type: **{best}** | Least efficient: **{worst}**")
    
    # By engine size
    if 'engine_size' in cols:
        es_col = cols['engine_size']
        fig = px.scatter(df, x=es_col, y=fuel_col, 
                         color=cols.get('fuel_type'),
                         title='Engine Size vs Fuel Consumption',
                         trendline='ols',
                         color_discrete_sequence=colors, opacity=0.6)
        results['charts'].append(_apply_theme(fig))
    
    # By drive condition
    if 'drive_condition' in cols:
        dc_col = cols['drive_condition']
        avg_by_cond = df.groupby(dc_col)[fuel_col].mean().reset_index()
        fig = px.bar(avg_by_cond, x=dc_col, y=fuel_col,
                     title='Average Fuel Consumption by Driving Condition',
                     color=dc_col, color_discrete_sequence=colors)
        results['charts'].append(_apply_theme(fig))
    
    # Speed vs Fuel
    if 'speed' in cols:
        fig = px.scatter(df, x=cols['speed'], y=fuel_col,
                         title='Speed vs Fuel Consumption',
                         trendline='lowess',
                         color_discrete_sequence=[tc['secondary']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
        
        corr = df[[cols['speed'], fuel_col]].corr().iloc[0, 1]
        results['insights'].append(f"🔗 Correlation between speed and fuel consumption: **{corr:.3f}**")
    
    return results


def run_ev_battery(df, cols):
    """Run EV battery health analysis."""
    _coerce_numeric(df, cols, ['battery_health', 'range', 'mileage', 'temperature', 'charging_cycles', 'energy_consumption', 'battery_capacity'])
    results = {'charts': [], 'insights': []}
    bh_col = cols['battery_health']
    
    colors = _build_chart_colors()
    tc = _get_theme_colors()
    
    # Health distribution
    fig = px.histogram(df, x=bh_col, nbins=25,
                       title='Battery Health Distribution',
                       color_discrete_sequence=[tc['success']], opacity=0.8)
    results['charts'].append(_apply_theme(fig))
    
    avg_health = df[bh_col].mean()
    low_health = (df[bh_col] < 80).sum()
    results['insights'].append(f"🔋 Average battery health: **{avg_health:.1f}%**")
    results['insights'].append(f"⚠️ Vehicles with health < 80%: **{low_health}** ({low_health/len(df)*100:.1f}%)")
    
    # Health vs Range
    if 'range' in cols:
        fig = px.scatter(df, x=bh_col, y=cols['range'],
                         title='Battery Health vs Driving Range',
                         trendline='ols',
                         color_discrete_sequence=[tc['primary']], opacity=0.6)
        results['charts'].append(_apply_theme(fig))
        
        corr = df[[bh_col, cols['range']]].corr().iloc[0, 1]
        results['insights'].append(f"🔗 Battery-Range correlation: **{corr:.3f}** — {'Strong positive' if corr > 0.5 else 'Moderate' if corr > 0.3 else 'Weak'}")
    
    # Health vs Mileage
    if 'mileage' in cols:
        fig = px.scatter(df, x=cols['mileage'], y=bh_col,
                         title='Mileage vs Battery Health (Degradation Curve)',
                         trendline='lowess',
                         color_discrete_sequence=[tc['danger']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
    
    # Health vs Temperature
    if 'temperature' in cols:
        fig = px.scatter(df, x=cols['temperature'], y=bh_col,
                         title='Ambient Temperature vs Battery Health',
                         trendline='lowess',
                         color_discrete_sequence=[tc['secondary']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
        
        cold_health = df[df[cols['temperature']] < 0][bh_col].mean()
        hot_health = df[df[cols['temperature']] > 35][bh_col].mean()
        if not np.isnan(cold_health):
            results['insights'].append(f"❄️ Avg health in cold climate (<0°C): **{cold_health:.1f}%** | Hot (>35°C): **{hot_health:.1f}%**")
    
    # Charging cycles impact
    if 'charging_cycles' in cols:
        fig = px.scatter(df, x=cols['charging_cycles'], y=bh_col,
                         title='Charging Cycles vs Battery Health',
                         trendline='ols',
                         color_discrete_sequence=[tc['purple']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
    
    return results


def run_reliability(df, cols):
    """Run vehicle reliability analysis."""
    _coerce_numeric(df, cols, ['mileage', 'repair_cost'])
    results = {'charts': [], 'insights': []}
    comp_col = cols['component']
    
    # Failure by component
    comp_counts = df[comp_col].value_counts().reset_index()
    comp_counts.columns = [comp_col, 'Count']
    fig = px.bar(comp_counts.head(15), x='Count', y=comp_col, orientation='h',
                 title='Top Failure Components',
                 color='Count', color_continuous_scale='YlOrRd')
    results['charts'].append(_apply_theme(fig))
    
    top_comp = comp_counts.iloc[0][comp_col]
    results['insights'].append(f"🔧 Most common failure component: **{top_comp}** ({comp_counts.iloc[0]['Count']} incidents)")
    
    colors = _build_chart_colors()
    
    # Severity distribution
    if 'severity' in cols:
        sev_col = cols['severity']
        fig = px.pie(df, names=sev_col, title='Failure Severity Distribution',
                     color_discrete_sequence=colors, hole=0.4)
        results['charts'].append(_apply_theme(fig))
        
        critical_pct = (df[sev_col].isin(['Critical', 'High'])).mean() * 100
        results['insights'].append(f"🚨 High/Critical severity: **{critical_pct:.1f}%** of all incidents")
    
    # By manufacturer
    if 'manufacturer' in cols:
        mfr_col = cols['manufacturer']
        mfr_counts = df.groupby(mfr_col).size().reset_index(name='Incidents')
        fig = px.bar(mfr_counts.sort_values('Incidents', ascending=False).head(10),
                     x=mfr_col, y='Incidents', title='Incidents by Manufacturer',
                     color='Incidents', color_continuous_scale='Reds')
        results['charts'].append(_apply_theme(fig))
    
    # Mileage at failure
    if 'mileage' in cols:
        fig = px.histogram(df, x=cols['mileage'], nbins=30,
                           title='Mileage at Failure Distribution',
                           color_discrete_sequence=[_get_theme_colors()['danger']], opacity=0.8)
        results['charts'].append(_apply_theme(fig))
        
        avg_miles = df[cols['mileage']].mean()
        results['insights'].append(f"📏 Average mileage at failure: **{avg_miles:,.0f} km**")
    
    # Repair cost
    if 'repair_cost' in cols:
        rc_col = cols['repair_cost']
        avg_cost = df[rc_col].mean()
        total_cost = df[rc_col].sum()
        results['insights'].append(f"💰 Average repair cost: **${avg_cost:,.0f}** | Total: **${total_cost:,.0f}**")
        
        if 'component' in cols:
            cost_by_comp = df.groupby(comp_col)[rc_col].mean().reset_index().sort_values(rc_col, ascending=False).head(10)
            fig = px.bar(cost_by_comp, x=comp_col, y=rc_col,
                         title='Average Repair Cost by Component',
                         color=rc_col, color_continuous_scale='YlOrRd')
            results['charts'].append(_apply_theme(fig))
    
    return results


def run_emissions(df, cols):
    """Run emissions profiling analysis."""
    _coerce_numeric(df, cols, ['co2', 'nox', 'speed', 'engine_size'])
    results = {'charts': [], 'insights': []}
    co2_col = cols['co2']
    
    colors = _build_chart_colors()
    tc = _get_theme_colors()
    
    # CO2 distribution
    fig = px.histogram(df, x=co2_col, nbins=30,
                       title='CO2 Emissions Distribution',
                       color_discrete_sequence=[tc['success']], opacity=0.8)
    results['charts'].append(_apply_theme(fig))
    
    avg_co2 = df[co2_col].mean()
    results['insights'].append(f"🌍 Average CO2 emissions: **{avg_co2:.1f} g/km**")
    
    # By vehicle type
    if 'vehicle_type' in cols:
        vt_col = cols['vehicle_type']
        fig = px.box(df, x=vt_col, y=co2_col, color=vt_col,
                     title='CO2 Emissions by Vehicle Type',
                     color_discrete_sequence=colors)
        results['charts'].append(_apply_theme(fig))
    
    # By fuel type
    if 'fuel_type' in cols:
        ft_col = cols['fuel_type']
        fig = px.violin(df, x=ft_col, y=co2_col, color=ft_col,
                        title='CO2 Emissions by Fuel Type',
                        color_discrete_sequence=colors, box=True)
        results['charts'].append(_apply_theme(fig))
        
        cleanest = df.groupby(ft_col)[co2_col].mean().idxmin()
        results['insights'].append(f"🌿 Cleanest fuel type: **{cleanest}**")
    
    # NOx
    if 'nox' in cols:
        nox_col = cols['nox']
        fig = px.scatter(df, x=co2_col, y=nox_col,
                         color=cols.get('fuel_type'),
                         title='CO2 vs NOx Emissions',
                         color_discrete_sequence=colors, opacity=0.6)
        results['charts'].append(_apply_theme(fig))
        
        avg_nox = df[nox_col].mean()
        results['insights'].append(f"💨 Average NOx: **{avg_nox:.1f} ppm**")
    
    # CO2 vs Speed
    if 'speed' in cols:
        fig = px.scatter(df, x=cols['speed'], y=co2_col,
                         title='Speed vs CO2 Emissions',
                         trendline='lowess',
                         color_discrete_sequence=[tc['primary']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
    
    return results


def run_performance(df, cols):
    """Run engine performance curve analysis."""
    _coerce_numeric(df, cols, ['rpm', 'torque', 'horsepower', 'speed', 'engine_size'])
    results = {'charts': [], 'insights': []}
    rpm_col = cols['rpm']
    
    colors = _build_chart_colors()
    tc = _get_theme_colors()
    
    # RPM distribution
    fig = px.histogram(df, x=rpm_col, nbins=40,
                       title='RPM Distribution',
                       color_discrete_sequence=[tc['purple']], opacity=0.8)
    results['charts'].append(_apply_theme(fig))
    
    avg_rpm = df[rpm_col].mean()
    results['insights'].append(f"🔧 Average RPM: **{avg_rpm:,.0f}**")
    
    # Torque vs RPM
    if 'torque' in cols:
        fig = px.scatter(df, x=rpm_col, y=cols['torque'],
                         title='Torque vs RPM Power Curve',
                         trendline='lowess',
                         color=cols.get('engine_size'),
                         color_discrete_sequence=colors, opacity=0.6)
        results['charts'].append(_apply_theme(fig))
        
        max_torque = df[cols['torque']].max()
        max_torque_rpm = df.loc[df[cols['torque']].idxmax(), rpm_col]
        results['insights'].append(f"💪 Peak torque: **{max_torque:.1f} Nm** at **{max_torque_rpm:,.0f} RPM**")
    
    # HP vs RPM
    if 'horsepower' in cols:
        fig = px.scatter(df, x=rpm_col, y=cols['horsepower'],
                         title='Horsepower vs RPM',
                         trendline='lowess',
                         color_discrete_sequence=[tc['danger']], opacity=0.6)
        results['charts'].append(_apply_theme(fig))
        
        max_hp = df[cols['horsepower']].max()
        results['insights'].append(f"🏎️ Peak horsepower: **{max_hp} HP**")
    
    # Speed vs RPM
    if 'speed' in cols:
        fig = px.scatter(df, x=rpm_col, y=cols['speed'],
                         title='RPM vs Speed Relationship',
                         color_discrete_sequence=[tc['secondary']], opacity=0.5)
        results['charts'].append(_apply_theme(fig))
    
    return results


# Dispatch map
ANALYSIS_RUNNERS = {
    'fuel_efficiency': run_fuel_efficiency,
    'ev_battery': run_ev_battery,
    'reliability': run_reliability,
    'emissions': run_emissions,
    'performance': run_performance,
}
