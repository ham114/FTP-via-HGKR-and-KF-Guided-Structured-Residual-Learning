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
from create_split import split_files
import route1_ablation as study


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_trajectory_split_ratio_membership_and_repeatability(self):
        names=[f'{i:04d}.csv' for i in range(2200)]
        split=split_files(names,114514)
        self.assertEqual([len(split[k+'_files']) for k in ('train','val','test')],[1760,220,220])
        self.assertEqual(split,split_files(list(reversed(names)),114514))
        self.assertNotEqual(split['test_files'],split_files(names,42)['test_files'])
        flat=sum((split[k+'_files'] for k in ('train','val','test')),[])
        self.assertEqual(len(set(flat)),len(names));self.assertEqual(set(flat),set(names))
        with self.assertRaises(ValueError):split_files(names[:9])

    def test_split_validation_requires_no_parent_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'metadata').mkdir();(folder/'csv').mkdir()
            for name in ['a.csv','b.csv','c.csv']:(folder/'csv'/name).touch()
            split={'train_files':['a.csv'],'val_files':['b.csv'],'test_files':['c.csv']}
            path=folder/'metadata/split.json';write_json(path,split)
            self.assertEqual(validate_split(path,folder/'csv'),split)
            split['test_files']=['a.csv'];write_json(path,split)
            with self.assertRaisesRegex(ValueError,'overlaps'):validate_split(path,folder/'csv')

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
