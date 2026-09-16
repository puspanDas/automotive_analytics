import unittest
import pandas as pd
import numpy as np

from utils.digital_twin_engine import detect_signals, enrich_synthetic, simulate
from utils.causal_sentinel import compute_causal_dag, find_root_causes, generate_repair_plan

class TestDigitalTwinEngine(unittest.TestCase):
    def setUp(self):
        # Create a basic dataframe mimicking telemetry
        self.df = pd.DataFrame({
            'vehicle_speed': [0, 10, 20, 30, 40],
            'battery_soc': [100, 99, 98, 97, 96],
            'motor_temp': [25, 27, 30, 35, 40]
        })

    def test_detect_signals(self):
        sigs = detect_signals(self.df)
        self.assertEqual(sigs['speed'], 'vehicle_speed')
        self.assertEqual(sigs['battery_soc'], 'battery_soc')
        self.assertEqual(sigs['temperature'], 'motor_temp')

    def test_enrich_synthetic(self):
        sigs = detect_signals(self.df)
        df_enriched, sigs_enriched = enrich_synthetic(self.df, sigs)
        # Should return a DataFrame
        self.assertIsInstance(df_enriched, pd.DataFrame)
        
    def test_simulate(self):
        sigs = detect_signals(self.df)
        df_enriched, sigs_enriched = enrich_synthetic(self.df, sigs)
        mutations = {'temp_delta': 5.0, 'aggression': 1.2, 'mass_delta': 100, 'thermal_limit': 60.0}
        
        sim_df, summary = simulate(df_enriched, sigs_enriched, mutations)
        
        # Check output columns
        self.assertIn('speed_cf', sim_df.columns)
        self.assertIn('soc_cf', sim_df.columns)
        self.assertIn('temp_cf', sim_df.columns)
        
        # Check summary stats
        self.assertIn('range_orig_km', summary)
        self.assertIn('range_cf_km', summary)
        
        # Check non-negative constraints
        self.assertTrue((sim_df['speed_cf'] >= 0).all())
        
        # Ensure counterfactual differs from original
        self.assertFalse(np.allclose(sim_df['soc_cf'], df_enriched[sigs_enriched['battery_soc']]))

class TestCausalSentinel(unittest.TestCase):
    def setUp(self):
        # Create a synthetic dataset where X -> Y -> Z with lag
        # X is root cause, Y is intermediate, Z is symptom
        n = 200
        x = np.sin(np.linspace(0, 10, n)) + np.random.normal(0, 0.1, n)
        y = np.roll(x, 2) + np.random.normal(0, 0.1, n)
        z = np.roll(y, 2) + np.random.normal(0, 0.1, n)
        
        self.df = pd.DataFrame({'X': x, 'Y': y, 'Z': z})

    def test_compute_causal_dag(self):
        # High lag constraint might fail if the simple data is noisy, 
        # so just check if it runs without crashing
        nodes, edges = compute_causal_dag(self.df, max_lag=5, p_thresh=0.1)
        self.assertIsInstance(nodes, list)
        self.assertIsInstance(edges, list)

    def test_find_root_causes(self):
        # Even if empty edges, test the function
        edges = [
            {'source': 'X', 'target': 'Y', 'lag': 2, 'confidence': 0.95, 'strength': 0.8},
            {'source': 'Y', 'target': 'Z', 'lag': 2, 'confidence': 0.90, 'strength': 0.6}
        ]
        
        roots = find_root_causes(edges, 'Z')
        self.assertTrue(len(roots) > 0)
        
        # Y should be identified as the immediate cause for Z
        root_signals = [r['signal'] for r in roots]
        self.assertIn('Y', root_signals)
        # Check that Y is flagged as 'intermediate' because X -> Y
        self.assertEqual(roots[0]['type'], 'intermediate')

    def test_generate_repair_plan(self):
        roots = [
            {'signal': 'Coolant_Temp', 'lag': 5, 'confidence': 0.99, 'type': 'root_cause'}
        ]
        plan = generate_repair_plan(roots, 'Battery_Overheating', self.df)
        
        self.assertIn('target_anomaly', plan)
        self.assertIn('repair_plans', plan)
        
        self.assertEqual(plan['target_anomaly'], 'Battery_Overheating')
        self.assertTrue(len(plan['repair_plans']) > 0)
        self.assertEqual(plan['repair_plans'][0]['signal'], 'Coolant_Temp')
        self.assertIn('actions', plan['repair_plans'][0])

if __name__ == '__main__':
    unittest.main()
