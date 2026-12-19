"""Create a seeded 8:1:1 train/validation/test split of complete trajectories."""
import argparse
import json
from pathlib import Path

import torch


def split_files(names, seed=114514):
    names=sorted(names)
    if len(names)<10:
        raise ValueError('At least ten trajectories are required for nonempty 8:1:1 partitions')
    if len(set(names))!=len(names) or any(Path(n).name!=n or not n.endswith('.csv') for n in names):
        raise ValueError('Expected unique trajectory CSV filenames')
    n=len(names);order=torch.randperm(n,generator=torch.Generator().manual_seed(seed)).tolist()
    train_end=n*8//10;val_end=train_end+n//10
    result={'format':'trajectory_split_v1','split_seed':seed,'ratio':[8,1,1],'num_flights':n}
    for group,ids in [('train',order[:train_end]),('val',order[train_end:val_end]),('test',order[val_end:])]:
        result[group+'_files']=[names[i] for i in sorted(ids)]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=114514)
    args=p.parse_args()
    result=split_files([p.name for p in args.data_dir.glob('*.csv')],args.seed)
    if args.output.exists():
        if json.loads(args.output.read_text(encoding='utf8'))!=result:
            raise ValueError('Existing split differs; use a new output file')
    else:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({group:len(result[group+'_files']) for group in ('train','val','test')}))


if __name__ == '__main__':
    main()
