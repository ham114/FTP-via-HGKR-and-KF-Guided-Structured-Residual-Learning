"""Intervention, train-only statistics and controlled-queue contracts."""
from copy import deepcopy
import gc
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from aviation_tsfm.data import read_json, write_json, sha256
from aviation_tsfm.route1.model import Route1Model, IntegratedBasisDecoder
from aviation_tsfm.route1.cli import synthetic_statistics, train, load_checkpoint, seed_all, evaluate
from aviation_tsfm.route1.data import datasets, fit_statistics
import test_route1 as fixtures
import route1_serial as serial
import route1_ablation as study


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def config(self):
        c=fixtures.Route1Tests().config()
        c['model'].update(backbone='transformer',backbone_layers=2,dropout=0.)
        return c

    def model(self,patches=None):
        c=self.config();c['model'].update(patches or {})
        m=Route1Model(c,synthetic_statistics()).eval()
        with torch.no_grad():m.head.weight.normal_(std=.02)
        return m

    def test_full_default_and_explicit_settings_have_identical_state_and_predictions(self):
        a=self.config();b=deepcopy(a)
        b['model'].update(spatial_encoding='hierarchical_ge',motion_input='observed',fusion='bidirectional',
                          baseline='kf',alignment='motion',decoder='integrated_basis')
        torch.manual_seed(9);first=Route1Model(a,synthetic_statistics()).eval()
        torch.manual_seed(9);second=Route1Model(b,synthetic_statistics()).eval()
        for key,t in first.state_dict().items():torch.testing.assert_close(t,second.state_dict()[key],rtol=0,atol=0)
        p=torch.randn(2,36,3);u=torch.randn(2,36,13)
        with torch.no_grad():
            first.head.weight.normal_();second.load_state_dict(first.state_dict())
            torch.testing.assert_close(first(p,u)['pred_enu'],second(p,u)['pred_enu'],rtol=0,atol=0)

    def test_masked_motion_is_invariant_to_all_motion_observations(self):
        m=self.model({'motion_input':'masked'});p=torch.randn(2,36,3)
        with torch.no_grad():
            a=m(p,torch.randn(2,36,13))['pred_enu'];b=m(p,torch.randn(2,36,13)*1000)['pred_enu']
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in self.model().parameters()))

    def test_cv_uses_no_kalman_and_global_frame_reconstructs_in_original_axes(self):
        p=torch.randn(2,36,3)*100;u=torch.randn(2,36,13)
        cv=self.model({'baseline':'cv'})
        with patch.object(cv.kalman,'forward',side_effect=AssertionError('KF must not be used')):
            out=cv(p,u)
        tau=torch.arange(1,37)[None,:,None]
        torch.testing.assert_close(out['baseline_enu'],p[:,-1:]+tau*(p[:,-1:]-p[:,-2:-1]))
        m=self.model({'alignment':'global'});out=m(p,u)
        torch.testing.assert_close(out['rotation'],torch.eye(3).expand(2,-1,-1),rtol=0,atol=0)
        torch.testing.assert_close(out['pred_enu']-out['baseline_enu'],out['residual_local'],atol=1e-3,rtol=1e-4)

    def test_decoders_separate_integration_from_output_dimension(self):
        noint=IntegratedBasisDecoder(36,6,5,[1,1,1],0)
        torch.testing.assert_close(noint.integration,torch.eye(36),rtol=0,atol=0)
        coeff=torch.randn(2,6,3,requires_grad=True)
        torch.testing.assert_close(noint(coeff),noint.phi@coeff)
        m=self.model({'decoder':'direct'});self.assertEqual(m.head.out_features,108)
        out=m(torch.randn(2,36,3),torch.randn(2,36,13))
        torch.testing.assert_close(out['residual_local'],out['coefficients']*m.decoder.scale)
        self.assertEqual(out['coefficients'].shape,(2,36,3))

    def test_all_interventions_backward_checkpoint_and_active_modules(self):
        queue=read_json(ROOT/'configs/route1_ablation_transformer.json')
        with tempfile.TemporaryDirectory() as tmp:
            for entry in queue['jobs']:
                c=self.config();c['model'].update(entry.get('overrides',{}).get('model',{}))
                m=Route1Model(c,synthetic_statistics()).eval()
                with torch.no_grad():m.head.weight.normal_(std=.01)
                p=torch.randn(2,36,3);u=torch.randn(2,36,13)
                out=m(p,u);self.assertEqual(out['pred_enu'].shape,(2,36,3))
                out['pred_enu'].square().mean().backward()
                self.assertTrue(torch.isfinite(m.head.weight.grad).all())
                if m.cross1 is not None:self.assertGreater(float(m.cross1.in_proj_weight.grad.abs().sum()),0)
                if m.cross2 is not None:self.assertGreater(float(m.cross2.in_proj_weight.grad.abs().sum()),0)
                if m.spatial_encoding=='fine_ge':self.assertEqual(m.geo_embeddings[0].conv.out_channels,48)
                path=Path(tmp)/(entry['name']+'.pt')
                torch.save({'config':c,'statistics':synthetic_statistics(),'model':m.state_dict()},path)
                restored,_=load_checkpoint(path,'cpu');restored.eval()
                # Compare identical inference paths (Transformer inference fastpath differs from grad-enabled forward).
                with torch.no_grad():torch.testing.assert_close(m(p,u)['pred_enu'],restored(p,u)['pred_enu'],rtol=0,atol=0)

    def test_statistics_match_changed_reference_and_caches_are_separated(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);c=fixtures.Route1Tests().fixture(folder)
            c['model'].update(baseline='cv',alignment='global')
            ds,manifest,split=datasets(c)
            stats=fit_statistics(c,ds['train'],manifest,split)
            squares=torch.zeros(3,dtype=torch.float64);count=0
            for item in ds['train']:
                p=torch.tensor(item['past_positions_m']);y=torch.tensor(item['future_positions_m'])
                baseline=p[-1:]+torch.arange(1,37)[:,None]*(p[-1:]-p[-2:-1])
                squares+=(y-baseline).double().square().sum(0);count+=36
            torch.testing.assert_close(torch.tensor(stats['residual_scale']), (squares/count).sqrt().clamp_min(1.).float())
            ds['train'].dataset.maps.clear();ds['val'].dataset.maps.clear()
            queue=read_json(ROOT/'configs/route1_ablation_transformer.json')
            jobs=serial.plan(queue,folder)['jobs'];study.validate_study(queue,jobs)
            self.assertEqual(len(jobs),11)
            cache=[j['config']['training']['statistics_cache'] for j in jobs]
            self.assertEqual(len(set(cache)),3)
            self.assertNotEqual(cache[0],cache[7]);self.assertNotEqual(cache[0],cache[8])
            queue['jobs'][1]['overrides']['training']={'learning_rate':.1}
            with self.assertRaisesRegex(ValueError,'exactly one'):study.validate_study(queue,serial.plan(queue,folder)['jobs'])

    def test_fixed_shuffle_resume_and_cv_evaluation_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);c=fixtures.Route1Tests().fixture(folder)
            c['model'].update(backbone='transformer',baseline='cv',alignment='global',dropout=0.)
            c['training'].update(epochs=2,shuffle_seed=123)
            full=folder/'full';full.mkdir();seed_all(12);train(c,full,'cpu')
            part=folder/'part';part.mkdir();calls=[0]
            def interrupted(*args,**kwargs):
                calls[0]+=1
                if calls[0]==2:raise RuntimeError('interrupted')
                return evaluate(*args,**kwargs)
            seed_all(12)
            with patch('aviation_tsfm.route1.cli.evaluate',side_effect=interrupted) as mocked:
                with self.assertRaisesRegex(RuntimeError,'interrupted'):train(c,part,'cpu')
            mocked.reset_mock()
            resumed=folder/'resumed';resumed.mkdir();seed_all(999);train(c,resumed,'cpu',part/'last.pt')
            a,_=load_checkpoint(full/'last.pt','cpu');b,_=load_checkpoint(resumed/'last.pt','cpu')
            for k,t in a.state_dict().items():torch.testing.assert_close(t,b.state_dict()[k],rtol=0,atol=0)
            report=read_json(resumed/'epoch_002.json')
            self.assertNotIn('kf',report)
            self.assertEqual(report['reference_options'],{'baseline':'cv','alignment':'global'})
            self.assertAlmostEqual(report['reference']['ade_m'],report['cv']['ade_m'],places=6)
            self.assertEqual(len(report['window_order_sha256']),64)
            gc.collect()  # Release mock/exception cycles before Windows removes mmap fixtures.

    def test_test_evaluation_is_blocked_before_all_training_finishes(self):
        queue=read_json(ROOT/'configs/route1_ablation_transformer.json')
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);serial.execute(queue,output,run=False)
            with self.assertRaisesRegex(ValueError,'Finish every'):
                study.evaluate_study(queue,output,serial.plan(queue,output)['jobs'],'test','cpu')

    def test_frozen_evaluation_summary_and_resume_share_identical_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);c=fixtures.Route1Tests().fixture(folder)
            ds,manifest,split=datasets(c);stats=fit_statistics(c,ds['train'],manifest,split)
            ds['train'].dataset.maps.clear();ds['val'].dataset.maps.clear();del ds
            queue=read_json(ROOT/'configs/route1_ablation_transformer.json')
            queue['jobs']=[queue['jobs'][0],queue['jobs'][7]]
            output=folder/'study';output.mkdir();jobs=[];state={'status':'complete','jobs':{}}
            for entry in queue['jobs']:
                cfg=deepcopy(c);cfg['model'].update(entry.get('overrides',{}).get('model',{}))
                model=Route1Model(cfg,stats);jobout=output/entry['name'];jobout.mkdir();best=jobout/'best.pt'
                torch.save({'config':cfg,'statistics':stats,'model':model.state_dict()},best)
                jobs.append({'name':entry['name'],'config':cfg})
                state['jobs'][entry['name']]={'status':'complete','result':{'best_checkpoint':str(best),'best_validation_mde_m':1.},
                                              'checkpoint_sha256':{str(best):sha256(best)},'attempts':[],'output':str(jobout)}
            write_json(output/'status.json',state)
            study.evaluate_study(queue,output,jobs,'val','cpu')
            comparison=read_json(output/'ablation_comparison.json')['groups']
            self.assertEqual(len(comparison),2)
            self.assertEqual(comparison[0]['val_delta_vs_full']['ade_m'],0.)
            first=comparison[0]['val_evaluation'];second=comparison[1]['val_evaluation']
            self.assertEqual(first['windows'],4)
            self.assertEqual(first['window_order_sha256'],second['window_order_sha256'])
            with patch.object(study,'load_checkpoint',side_effect=AssertionError('Completed eval must be skipped')):
                study.evaluate_study(queue,output,jobs,'val','cpu')
            # Full test evaluation follows the current split, without assuming a fixed collection size.
            study.evaluate_study(queue,output,jobs,'test','cpu')
            tested=read_json(output/'ablation_comparison.json')['groups']
            self.assertEqual(tested[0]['test_evaluation']['windows'],25)
            self.assertEqual(tested[0]['test_evaluation']['flight_count'],1)
            self.assertEqual(tested[0]['test_evaluation']['window_order_sha256'],tested[1]['test_evaluation']['window_order_sha256'])
            checkpoint=Path(state['jobs'][jobs[0]['name']]['result']['best_checkpoint'])
            checkpoint.write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError,'Checkpoint changed'):
                study.evaluate_study(queue,output,jobs,'val','cpu')
            gc.collect()


if __name__=='__main__':unittest.main()
