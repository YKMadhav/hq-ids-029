import json
import os
import tempfile
import unittest
import hashlib
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

NB_PATH = Path(__file__).with_name('uc029_all_datasets_corrected.ipynb')

class CorrectedNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nb = json.loads(NB_PATH.read_text())
        cls.cells = [''.join(c['source']) for c in nb['cells']]
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.input_dir = base / 'input'
        cls.input_dir.mkdir()
        cls.output_dir = base / 'working'
        cls.sample = cls.input_dir / 'unrecognized.csv'
        cls.sample.write_text('foo,bar\n1,2\n', encoding='utf-8')
        old_input, old_output = os.environ.get('NB_INPUT'), os.environ.get('NB_OUTPUT')
        os.environ['NB_INPUT'], os.environ['NB_OUTPUT'] = str(cls.input_dir), str(cls.output_dir)
        cls.ctx = {}
        exec(compile(cls.cells[1], 'notebook_setup', 'exec'), cls.ctx)
        exec(compile(cls.cells[3], 'notebook_inventory', 'exec'), cls.ctx)
        exec(compile(cls.cells[5], 'notebook_loader_helpers', 'exec'), cls.ctx)
        exec(compile(cls.cells[7], 'notebook_helpers', 'exec'), cls.ctx)
        if old_input is None: os.environ.pop('NB_INPUT', None)
        else: os.environ['NB_INPUT'] = old_input
        if old_output is None: os.environ.pop('NB_OUTPUT', None)
        else: os.environ['NB_OUTPUT'] = old_output

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_notebook_json_and_code_cells_compile(self):
        nbformat.validate(nbformat.read(NB_PATH, as_version=4))
        for i, cell in enumerate(json.loads(NB_PATH.read_text())['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'cell{i}', 'exec')

    def test_exact_dataset_label_maps_and_unknown_fails_closed(self):
        cases = [
            ('cic2018', ['Benign', 'DoS attacks-Hulk'], [0, 1]),
            ('dapt2020', ['Normal', 'Attack'], [0, 1]),
            ('ciciot2023', ['BenignTraffic', 'DDoS-ICMP_Flood'], [0, 1]),
            ('iot23', ['Benign', 'Malicious'], [0, 1]),
        ]
        for kind, labels, expected in cases:
            y, missing = self.ctx['map_labels'](pd.Series(labels), kind, 'synthetic.csv')
            self.assertEqual(y.astype(int).tolist(), expected)
            self.assertFalse(missing.any())
            with self.assertRaisesRegex(ValueError, 'unknown label values'):
                self.ctx['map_labels'](pd.Series(['unreviewed_label']), kind, 'synthetic.csv')

    def test_missing_timestamp_is_skipped_without_synthetic_time(self):
        ts, status = self.ctx['timestamps'](pd.DataFrame({'Flow Duration': ['1', '2']}), 'ciciot2023')
        self.assertEqual(status, 'SKIPPED_NO_TIMESTAMP')
        self.assertTrue(ts.isna().all())
        real, real_status = self.ctx['timestamps'](pd.DataFrame({'ts': ['1609459200', '1609459201']}), 'iot23')
        self.assertEqual(real_status, 'valid_wall_clock')
        self.assertTrue(real.notna().all())

    def test_uniform_priority_reservoir_persists_across_chunks(self):
        self.ctx['KEEP'] = 3
        rng = np.random.default_rng(17)
        store = {}
        first = pd.DataFrame({'value': list(range(5))})
        second = pd.DataFrame({'value': list(range(5, 10))})
        self.ctx['reservoir'](store, ('all', 'g', 0), first, rng)
        self.ctx['reservoir'](store, ('all', 'g', 0), second, rng)
        expected_rng = np.random.default_rng(17)
        priorities = expected_rng.random(10)
        expected = set(np.argsort(priorities)[:3])
        observed = set(store[('all', 'g', 0)]['value'])
        self.assertEqual(observed, expected)
        self.assertEqual(len(observed), 3)

    def test_inventory_sha256_matches_streamed_file_hash(self):
        record = next(r for r in self.ctx['INVENTORY'] if r['relative_path'] == 'unrecognized.csv')
        self.assertEqual(record['sha256'], hashlib.sha256(self.sample.read_bytes()).hexdigest())
        self.assertEqual(record['bytes'], self.sample.stat().st_size)

    def test_save_and_run_all_completes_with_no_recognized_dataset(self):
        exec(compile(self.cells[9], 'notebook_run_all', 'exec'), self.ctx)
        meta = json.loads((self.ctx['OUT'] / 'run_metadata.json').read_text())
        self.assertIn(meta['status'], {'completed', 'completed_with_failures_or_skips'})
        for name in ['inventory_sha256.csv', 'aggregate_results.csv', 'matched_quantum_classical_results.csv',
                     'matched_quantum_classical_budget.csv', 'run_metadata.json']:
            self.assertTrue((self.ctx['OUT'] / name).is_file(), name)
        self.assertTrue(all(v['status'] == 'SKIPPED_DATASET_NOT_FOUND' for v in self.ctx['RUNS'].values()))

    def test_partial_checkpoint_exports_all_required_artifacts(self):
        result = {'dataset':'iot23','held_group':'g1','seed':42,'arm':'quantum_zz','config':'quantum_zz|s=.25|nu=.01',
                  'target_fpr':.01,'status':'scored','protocol':'source_file_group_holdout','time_status':'SKIPPED_NO_TIMESTAMP',
                  'source_split_roles':'random non-temporal','n_fit':50,'n_cal':100,'n_test_benign':10,'n_test_attack':10,
                  'realized_fpr':.01,'recall':.2,'auc':.6,'replicate_id':'42|g1','sampling_design':'synthetic'}
        self.ctx['RESULTS'].append(result)
        self.ctx['BUDGET'].append({'dataset':'iot23','held_group':'g1','seed':42,'arm':'quantum_zz','config':result['config'],
                                   'status':'completed','fit_seconds':.1,'score_seconds':.2,'wall_seconds':.3,'rss_gb':.4,'traceback':None})
        self.ctx['save']()
        for name in ['inventory_sha256.csv','aggregate_results.csv','matched_quantum_classical_results.csv',
                     'matched_quantum_classical_budget.csv','run_metadata.json']:
            self.assertTrue((self.ctx['OUT'] / name).is_file(), name)
        self.assertEqual(len(pd.read_csv(self.ctx['OUT'] / 'matched_quantum_classical_results.csv')), 1)
        meta = json.loads((self.ctx['OUT'] / 'run_metadata.json').read_text())
        self.assertTrue(meta['input_manifest'])
        self.assertEqual(meta['legacy_run_status'], 'invalidated_legacy_not_reused')

    def test_ciciot_original_roles_are_kept_separate(self):
        cols = {f'f{i}': [1.0, 2.0] for i in range(8)}
        def frame(role, y):
            d = pd.DataFrame(cols)
            d['y'] = y; d['family'] = ['BenignTraffic' if v == 0 else 'DDoS-ICMP_Flood' for v in y]
            d['source_role'] = role; d['time'] = pd.NaT
            return d
        data = {('train','BenignTraffic'):frame('train',[0,0]),
                ('validation','BenignTraffic'):frame('validation',[0,0]),
                ('test','BenignTraffic'):frame('test',[0,0]),
                ('test','DDoS-ICMP_Flood'):frame('test',[1,1])}
        folds = self.ctx['folds_for']('ciciot2023', data, 'SKIPPED_NO_TIMESTAMP')
        self.assertEqual(len(folds), 1)
        f = folds[0]
        self.assertEqual(set(f['fit']['source_role']), {'train'})
        self.assertEqual(set(f['cal']['source_role']), {'validation'})
        self.assertEqual(set(f['test']['source_role']), {'test'})
        self.assertEqual(f['protocol'], 'non_temporal_family_eval_original_splits')

if __name__ == '__main__':
    unittest.main(verbosity=2)
