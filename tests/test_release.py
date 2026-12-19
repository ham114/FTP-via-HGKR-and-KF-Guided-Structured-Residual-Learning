"""Portable split/configuration and standalone-release contracts."""
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from aviation_tsfm.data import read_json, write_json, sha256, validate_split
from aviation_tsfm.route1.cli import load_config
import route1_ablation as study


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_released_split_preserves_parent_and_seed_membership(self):
        path=ROOT/'configs/splits/nasa_paper_test_fixed.json';split=read_json(path)
        parent_path=path.parent/split['paper_split_path'];parent=read_json(parent_path)
        self.assertFalse(Path(split['paper_split_path']).is_absolute())
        self.assertEqual(sha256(parent_path),split['paper_split_sha256'])
        self.assertEqual([len(split[k+'_files']) for k in ('train','val','test')],[447,50,55])
        self.assertEqual(split['test_files'],parent['test_files'])
        self.assertEqual(set(split['train_files']+split['val_files']),set(parent['train_files']))
        self.assertEqual(len(set(sum((split[k+'_files'] for k in ('train','val','test')),[]))),552)
        perm=torch.randperm(552,generator=torch.Generator().manual_seed(parent['split_seed'])).tolist()
        self.assertEqual(sorted(perm[round(552*parent['train_ratio']):]),parent['test_flights'])

    def test_relative_parent_path_is_resolved_from_split_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'metadata').mkdir();(folder/'csv').mkdir()
            for name in ['a.csv','b.csv','c.csv']:(folder/'csv'/name).touch()
            paper=folder/'metadata/parent.json';write_json(paper,{'train_files':['a.csv','b.csv'],'test_files':['c.csv']})
            split={'train_files':['a.csv'],'val_files':['b.csv'],'test_files':['c.csv'],
                   'paper_split_path':'parent.json','paper_split_sha256':sha256(paper)}
            path=folder/'metadata/split.json';write_json(path,split)
            self.assertEqual(validate_split(path,folder/'csv'),split)

    def test_public_data_paths_are_relative_and_resolve_under_repository(self):
        for name in ['route1_default','transformer_low_lr','dw_wide_deep','mlp_wide_deep']:
            path=ROOT/'configs'/f'{name}.json';raw=read_json(path);c=load_config(path)
            for key in ['source_root','cache_root','split_file']:
                self.assertFalse(Path(raw['data'][key]).is_absolute())
                self.assertTrue(Path(c['data'][key]).resolve().is_relative_to(ROOT))

    def test_standalone_ablation_plan_needs_no_external_report_or_data(self):
        queue=read_json(ROOT/'configs/route1_ablation_transformer.json');queue['jobs']=queue['jobs'][:1]
        with tempfile.TemporaryDirectory() as tmp:
            state,jobs=study.prepare(queue,Path(tmp))
            self.assertEqual(state['status'],'planned')
            design=read_json(Path(tmp)/'ablation_design.json')
            self.assertEqual(design['groups'][0]['parameters_from_recorded_geo_bits'],23975954)


if __name__=='__main__':unittest.main()
