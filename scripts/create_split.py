"""Preserve the paper's test files; derive validation only from paper training."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper-split', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=114514)
    args = parser.parse_args()
    source = args.paper_split.read_bytes()
    paper = json.loads(source)
    names = sorted(p.name for p in args.data_dir.glob('*.csv'))
    n = len(names)
    first = torch.randperm(n, generator=torch.Generator().manual_seed(paper['split_seed'])).tolist()
    cut = round(n * paper['train_ratio'])
    assert sorted(first[:cut]) == paper['train_flights']
    assert sorted(first[cut:]) == paper['test_flights']
    assert [names[i] for i in paper['train_flights']] == paper['train_files']
    assert [names[i] for i in paper['test_flights']] == paper['test_files']
    assert 0 < args.val_ratio < 1
    base = list(paper['train_flights'])
    order = torch.randperm(len(base), generator=torch.Generator().manual_seed(args.seed)).tolist()
    train_count = round(len(base) * (1 - args.val_ratio))
    train_ids = sorted(base[i] for i in order[:train_count])
    val_ids = sorted(base[i] for i in order[train_count:])
    test_ids = list(paper['test_flights'])
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids + val_ids).isdisjoint(test_ids)
    assert sorted(train_ids + val_ids) == paper['train_flights']
    assert sorted(train_ids + val_ids + test_ids) == list(range(n))
    result = {
        'num_flights': n, 'split_seed': paper['split_seed'],
        'validation_split_seed': args.seed,
        'validation_ratio_within_paper_train': args.val_ratio,
        'paper_split_path': os.path.relpath(args.paper_split.resolve(), args.output.resolve().parent).replace(os.sep, '/'),
        'paper_split_sha256': hashlib.sha256(source).hexdigest(),
        'method': 'Reproduce paper 9:1 split, then partition paper training only; keep test identical',
        'train_flights': train_ids, 'val_flights': val_ids, 'test_flights': test_ids,
        'train_files': [names[i] for i in train_ids],
        'val_files': [names[i] for i in val_ids],
        'test_files': [names[i] for i in test_ids],
    }
    if args.output.exists():
        assert json.loads(args.output.read_text()) == result, 'Existing split differs; not overwritten'
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'train': len(train_ids), 'val': len(val_ids), 'test': len(test_ids),
                      'paper_test_identical': result['test_files'] == paper['test_files'],
                      'paper_train_partition_exact': sorted(train_ids + val_ids) == paper['train_flights'],
                      'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
