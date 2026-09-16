"""
🛡️ Causal Sentinel Engine — Granger causality DAG & prescriptive repair.
"""
import pandas as pd, numpy as np
from itertools import combinations

def _granger_test(x, y, max_lag=5):
    """Pairwise Granger F-test via OLS residuals. Returns (best_lag, p_value, f_stat)."""
    from scipy.stats import f as fdist
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < max_lag + 10:
        return 0, 1.0, 0.0
    best = (0, 1.0, 0.0)
    for lag in range(1, max_lag + 1):
        n = len(y) - lag
        Y = y[lag:]
        # Restricted: only own lags
        Xr = np.column_stack([y[lag-i-1:len(y)-i-1] for i in range(lag)])
        # Unrestricted: own lags + other lags
        Xu = np.column_stack([Xr] + [x[lag-i-1:len(x)-i-1] for i in range(lag)])
        Xr = np.column_stack([np.ones(n), Xr])
        Xu = np.column_stack([np.ones(n), Xu])
        ssr_r = np.sum((Y - Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0])**2)
        ssr_u = np.sum((Y - Xu @ np.linalg.lstsq(Xu, Y, rcond=None)[0])**2)
        df1, df2 = lag, n - Xu.shape[1]
        if df2 > 0 and ssr_u > 0:
            f_val = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
            p_val = 1 - fdist.cdf(f_val, df1, df2)
            if p_val < best[1]:
                best = (lag, p_val, f_val)
    return best

def compute_causal_dag(df, cols=None, max_lag=5, p_thresh=0.05):
    """
    Build Granger-causal DAG across numeric columns.
    Returns nodes list and edges list [{source, target, lag, p, f_stat, strength}].
    """
    if cols is None:
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5]
    cols = cols[:15]  # cap for performance
    nodes = [{'id': c, 'label': c, 'std': round(df[c].std(), 2)} for c in cols]
    edges = []
    for a, b in combinations(cols, 2):
        for src, tgt in [(a, b), (b, a)]:
            lag, p, f = _granger_test(df[src].values, df[tgt].values, max_lag)
            if p < p_thresh:
                edges.append({'source': src, 'target': tgt, 'lag': lag,
                              'p': round(p, 4), 'f_stat': round(f, 2),
                              'strength': round(min(f / 10, 1.0), 2)})
    return nodes, edges

def find_root_causes(edges, target):
    """Trace backward through DAG to find root-cause nodes for a target signal."""
    parents = [(e['source'], e['lag'], e['strength']) for e in edges if e['target'] == target]
    parents.sort(key=lambda x: -x[2])
    if not parents:
        return [{'signal': target, 'type': 'self', 'lag': 0, 'confidence': 1.0}]
    roots = []
    for src, lag, strength in parents:
        # Check if this parent itself has no incoming edges (true root)
        grandparents = [e for e in edges if e['target'] == src]
        rtype = 'root_cause' if not grandparents else 'intermediate'
        roots.append({'signal': src, 'type': rtype, 'lag': lag, 'confidence': strength})
    return roots

def generate_repair_plan(root_causes, target, df):
    """Auto-generate prescriptive repair playbook from root-cause analysis."""
    _REPAIR_DB = {
        'temp': {'system': 'Cooling System', 'actions': ['Inspect coolant pump flow rate', 'Check thermal paste on inverter', 'Verify radiator fan operation'], 'risk': 'High'},
        'speed': {'system': 'Drivetrain', 'actions': ['Calibrate speed sensor', 'Check transmission fluid', 'Inspect wheel bearings'], 'risk': 'Medium'},
        'rpm': {'system': 'Engine Control', 'actions': ['Update ECU idle map', 'Clean throttle body', 'Check crankshaft position sensor'], 'risk': 'Medium'},
        'fuel': {'system': 'Fuel System', 'actions': ['Replace fuel injectors', 'Check fuel pressure regulator', 'Inspect catalytic converter'], 'risk': 'High'},
        'battery': {'system': 'Battery Management', 'actions': ['Balance cell voltages', 'Replace degraded cell modules', 'Recalibrate BMS firmware'], 'risk': 'Critical'},
        'mileage': {'system': 'Odometer/Wear', 'actions': ['Schedule preventive maintenance', 'Inspect brake pads & rotors', 'Check suspension bushings'], 'risk': 'Low'},
        'price': {'system': 'Valuation', 'actions': ['Adjust depreciation model', 'Review market comparables', 'Update residual value forecast'], 'risk': 'Low'},
        'co2': {'system': 'Emissions', 'actions': ['Inspect exhaust gas recirculation', 'Check oxygen sensors', 'Replace air filter'], 'risk': 'Medium'},
    }
    plans = []
    for rc in root_causes[:5]:
        sig_low = rc['signal'].lower()
        match = next((v for k, v in _REPAIR_DB.items() if k in sig_low), None)
        if match:
            plan = dict(match, signal=rc['signal'], lag_seconds=rc['lag'],
                        confidence=rc['confidence'], cause_type=rc['type'])
        else:
            plan = {'signal': rc['signal'], 'system': 'General Diagnostics',
                    'actions': [f'Investigate {rc["signal"]} sensor readings',
                                f'Check wiring harness for {rc["signal"]}',
                                'Run full OBD-II diagnostic scan'],
                    'risk': 'Medium', 'lag_seconds': rc['lag'],
                    'confidence': rc['confidence'], 'cause_type': rc['type']}
        # Add cost estimate based on risk
        cost_map = {'Critical': '$2000-5000', 'High': '$800-2000', 'Medium': '$200-800', 'Low': '$50-200'}
        plan['est_cost'] = cost_map.get(plan['risk'], '$100-500')
        plans.append(plan)
    return {'target_anomaly': target, 'root_causes': root_causes,
            'repair_plans': plans, 'total_signals_analyzed': len(root_causes)}
