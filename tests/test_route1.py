"""Mechanism and baseline-data-contract tests; all fixtures are synthetic."""
from copy import deepcopy
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from aviation_tsfm.data import FEATURES, SOURCE, read_json, write_json, sha256
from aviation_tsfm.route1.model import KalmanBaseline, IntegratedBasisDecoder, Route1Model
from aviation_tsfm.route1.data import datasets, fit_statistics, expand_motion
from aviation_tsfm.route1.cli import synthetic_statistics, train, load_checkpoint, evaluate
from aviation_tsfm.route1.cli import seed_all


class Route1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        c = read_json(ROOT/'configs/route1_default.json')
        c['model'].update(d_model=64, heads=4, geo_level_dim=16, dim_feedforward=128,
                          temporal_hidden_dim=48, pool_hidden_dim=0, head_hidden_dim=0)
        c['training']['gradient_accumulation_steps'] = 1
        return c

    def test_default_dimensions_match_768_baseline(self):
        c = read_json(ROOT/'configs/route1_default.json')
        for backbone in ('dw', 'mlp', 'transformer'):
            c['model']['backbone'] = backbone
            model = Route1Model(c, synthetic_statistics())
            self.assertEqual(model.cross1.embed_dim, 768)
            self.assertEqual(model.geo_embeddings[0].conv.out_channels, 256)
            self.assertEqual(model.motion_embedding.conv.out_channels, 768)
            self.assertEqual(model.head.in_features, 2048)
            if backbone == 'transformer': self.assertEqual(model.backbone.layers[0].linear1.out_features, 2048)
            else: self.assertEqual(model.backbone[0].channel[0].out_features, 2048)

    def test_kalman_against_independent_full_matrix_reference(self):
        torch.manual_seed(5)
        p = torch.randn(2, 12, 3, dtype=torch.float64)*30
        kf = KalmanBaseline(5, 6)
        result = kf(p)
        a = torch.eye(6, dtype=torch.float64); a[:3, 3:] = 5*torch.eye(3)
        h = torch.eye(6, dtype=torch.float64)[:3]
        ix = torch.tensor([0, 3, 1, 4, 2, 5])
        q = torch.block_diag(*kf.process).index_select(0, ix.argsort()).index_select(1, ix.argsort())
        r = torch.diag(kf.measurement)
        for b in range(2):
            x = torch.cat((p[b, 0], torch.zeros(3)))
            cov = torch.diag(torch.cat((kf.measurement, torch.full((3,), 10000.))))
            for y in p[b, 1:]:
                x = a@x; cov = a@cov@a.T+q
                gain = torch.linalg.solve(h@cov@h.T+r, h@cov).T
                x = x+gain@(y-h@x)
                correction = torch.eye(6)-gain@h
                cov = correction@cov@correction.T+gain@r@gain.T
            torch.testing.assert_close(result['kf_state'][b, :, 1], x[3:])
            torch.testing.assert_close(result['kf_state'][b, :, 0], x[:3])
        torch.testing.assert_close(result['rotation'].transpose(-1, -2)@result['rotation'],
                                   torch.eye(3, dtype=torch.float64).expand(2, -1, -1))
        self.assertTrue((torch.linalg.eigvalsh(result['kf_covariance']) > 0).all())

    def test_stationary_fallback_and_translation(self):
        kf = KalmanBaseline(5, 36)
        p = torch.zeros(2, 36, 3)
        torch.testing.assert_close(kf(p)['rotation'], torch.eye(3).expand(2, -1, -1))
        offset = torch.tensor([1e5, -2e5, 1000.])
        torch.testing.assert_close(kf(p+offset)['baseline_enu'], kf(p)['baseline_enu']+offset)
        with self.assertRaises(ValueError): kf(p.fill_(float('nan')))

    def test_integration_physical_units_and_gradients(self):
        decoder = IntegratedBasisDecoder(36, 6, 5, [1, 1, 1])
        # Coefficients chosen so the physical acceleration is exactly 2 m/s².
        c = torch.zeros(1, 6, 3); c[:, 0] = decoder.response_norm[0]*2
        c.requires_grad_()
        residual = decoder(c)
        expected = decoder.tau.square()[None, :, None].expand(1, -1, 3)
        torch.testing.assert_close(residual, expected)
        residual.sum().backward(); self.assertTrue(torch.isfinite(c.grad).all())
        for dt in (5., 10.):
            alternate = IntegratedBasisDecoder(36, 6, dt, [1, 1, 1])
            torch.testing.assert_close(alternate.phi, decoder.phi)

    def test_ge_prefixes_are_nested(self):
        model = Route1Model(self.config(), synthetic_statistics())
        p = torch.randn(2, 36, 3)*1000
        codes, _ = model.geo_codes(p)
        for coarse_index in (0, 1):
            coarse, fine = codes[coarse_index], codes[coarse_index+1]
            a = b = 0
            for axis in range(3):
                bits = model.levels[coarse_index][axis]
                torch.testing.assert_close(coarse[..., a:a+bits], fine[..., b:b+bits])
                a += bits; b += model.levels[coarse_index+1][axis]

    def test_all_backbones_and_embeddings_backward_no_future_input(self):
        for backbone in ('dw', 'mlp', 'transformer'):
            for embedding in ('conv', 'tcn'):
                c = self.config(); c['model'].update(backbone=backbone, embedding=embedding, initial_velocity=True)
                model = Route1Model(c, synthetic_statistics())
                p = torch.randn(2, 36, 3); motion = torch.randn(2, 36, 13)
                result = model(p, motion)
                self.assertEqual(result['pred_enu'].shape, (2, 36, 3))
                self.assertLess(sum(x.numel() for x in model.parameters()), 500000)
                torch.testing.assert_close(result['pred_enu'], result['baseline_enu'])
                (result['pred_enu']-100).square().mean().backward()
                # A zero-initialized head starts at KF; a nonzero head must propagate to both branches.
                with torch.no_grad(): model.head.weight.normal_(std=.01)
                model.zero_grad(); model(p, motion)['pred_enu'].square().mean().backward()
                for name in ('geo_projection.weight', 'motion_embedding.conv.weight', 'cross1.in_proj_weight', 'cross2.in_proj_weight'):
                    gradient = dict(model.named_parameters())[name].grad
                    self.assertTrue(torch.isfinite(gradient).all()); self.assertGreater(float(gradient.abs().sum()), 0)

    def fixture(self, folder):
        c = self.config(); source = folder/'source'; source.mkdir()
        for i in range(3):
            x = np.zeros((380, len(SOURCE))); x[:, 0] = 30+np.arange(380)*.00001
            x[:, 1] = 110+np.arange(380)*.00002
            x[:, 2] = 5000+np.arange(380); x[:, 5:7] = 45
            x[:, 7] = 100; x[:, -1] = 5
            if i == 2: x[:, 3] = 10000  # test-only extreme cannot affect fitted statistics
            pd.DataFrame(x, columns=SOURCE).to_csv(source/f'{i}.csv', index=False)
        paper = folder/'paper.json'; write_json(paper, {'train_files': ['0.csv', '1.csv'], 'test_files': ['2.csv']})
        split = folder/'split.json'
        write_json(split, {'train_files': ['0.csv'], 'val_files': ['1.csv'], 'test_files': ['2.csv'],
                           'paper_split_path': str(paper), 'paper_split_sha256': sha256(paper)})
        c['data'].update(source_root=str(source), cache_root=str(folder/'cache'), split_file=str(split),
                          train_max_windows=8, val_max_windows=4, statistics_max_windows=6, diagnostic_max_windows=4)
        c['training'].update(epochs=1, batch_size=4, eval_batch_size=4)
        return c

    def test_shared_baseline_windows_training_checkpoint_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); c = self.fixture(folder)
            data, manifest, split = datasets(c)
            # Independently reconstruct the exact shared-cache window from its flight/start index.
            for j, index in enumerate(data['train'].indices):
                name, start = data['train'].dataset.locate(index)
                values = np.load(Path(c['data']['cache_root'])/manifest['flights'][name]['values_file'])
                raw = values[start+np.arange(72)*5]
                a = data['train'][j]
                np.testing.assert_array_equal(a['past_positions_m'], raw[:36, :3])
                np.testing.assert_array_equal(a['future_positions_m'], raw[36:, :3])
                np.testing.assert_array_equal(a['past_motion'], expand_motion(raw[:36]))
            stats = fit_statistics(c, data['train'], manifest, split)
            raw_train = np.load(Path(c['data']['cache_root'])/manifest['flights']['0.csv']['values_file'])
            np.testing.assert_allclose(stats['motion_mean'], expand_motion(raw_train).astype('float64').mean(0), atol=1e-8)
            out = folder/'run'; out.mkdir(); train(c, out, 'cpu')
            model, record = load_checkpoint(out/'best.pt', 'cpu')
            self.assertEqual(record['epoch'], 0)
            report = evaluate(model, data['val'], c, 'cpu', out)
            self.assertEqual(report['windows'], 4)
            self.assertTrue(np.isfinite(report['model']['mde_m']))
            self.assertTrue((out/'oracle_val.json').exists())
            resumed = folder/'resume'; resumed.mkdir(); train(c, resumed, 'cpu', out/'last.pt')
            self.assertTrue((resumed/'best.pt').exists())
            # Windows holds mmap handles until the dataset releases its LRU arrays.
            data['train'].dataset.maps.clear(); data['val'].dataset.maps.clear()

    def test_interrupted_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); c = self.fixture(folder); c['training']['epochs'] = 2
            full = folder/'full'; full.mkdir(); seed_all(12); train(c, full, 'cpu')
            partial = folder/'partial'; partial.mkdir(); seed_all(12)
            calls = [0]
            def interrupted(*args, **kwargs):
                calls[0] += 1
                if calls[0] == 2: raise RuntimeError('synthetic interruption')
                return evaluate(*args, **kwargs)
            with patch('aviation_tsfm.route1.cli.evaluate', side_effect=interrupted) as mocked:
                with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                    train(c, partial, 'cpu')
            mocked.reset_mock()
            resumed = folder/'resumed'; resumed.mkdir(); seed_all(999)
            train(c, resumed, 'cpu', partial/'last.pt')
            a, _ = load_checkpoint(full/'last.pt', 'cpu'); b, _ = load_checkpoint(resumed/'last.pt', 'cpu')
            for name, tensor in a.state_dict().items():
                torch.testing.assert_close(tensor, b.state_dict()[name], rtol=0, atol=0, msg=name)
            import gc
            gc.collect()

    def test_accumulation_matches_full_batch_including_short_final_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); c = self.fixture(folder); c['data']['train_max_windows'] = 7
            c['model']['dropout'] = 0.
            c['training'].update(batch_size=4, gradient_accumulation_steps=1)
            first = folder/'full'; first.mkdir(); seed_all(31); train(c, first, 'cpu')
            c['training'].update(batch_size=2, gradient_accumulation_steps=2)
            second = folder/'accumulated'; second.mkdir(); seed_all(31); train(c, second, 'cpu')
            a, _ = load_checkpoint(first/'last.pt', 'cpu'); b, _ = load_checkpoint(second/'last.pt', 'cpu')
            for name, tensor in a.state_dict().items():
                torch.testing.assert_close(tensor, b.state_dict()[name], rtol=1e-4, atol=1e-6, msg=name)


if __name__ == '__main__': unittest.main()
