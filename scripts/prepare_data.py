"""Validate the released NASA membership and build the shared continuous cache."""
import argparse
import logging
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from aviation_tsfm.data import prepare_cache, validate_split
from aviation_tsfm.route1.cli import load_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/transformer_low_lr.json')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args();c=load_config(a.config);d=c['data']
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    split=validate_split(d['split_file'],d['source_root'])
    if not a.check_only:prepare_cache(d['source_root'],d['split_file'],d['cache_root'],logging.getLogger('prepare_data'))
    print({group:len(split[group+'_files']) for group in ('train','val','test')})


if __name__=='__main__':main()
