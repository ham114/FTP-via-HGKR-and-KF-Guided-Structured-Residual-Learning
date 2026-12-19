"""Plan/run the controlled Route1 ablations; full-set evaluation is explicit."""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from aviation_tsfm.data import read_json, write_json, sha256
from aviation_tsfm.route1.cli import synthetic_statistics, load_checkpoint, evaluate, seed_all
from aviation_tsfm.route1.data import datasets, provenance
from aviation_tsfm.route1.model import Route1Model
import route1_serial as serial


def validate_study(queue, jobs):
    """Reject accidental budget, architecture-size, or multi-factor changes."""
    if queue['study']['control'] != jobs[0]['name']: raise ValueError('The complete control must be first')
    control = jobs[0]['config']
    expected = {'backbone': 'transformer', 'backbone_layers': 2, 'd_model': 768,
                'dim_feedforward': 2048, 'head_hidden_dim': 2048, 'basis_k': 6}
    if any(control['model'].get(k) != v for k, v in expected.items()):
        raise ValueError('Control must match the selected transformer_low_lr dimensions')
    if control['training']['learning_rate'] != .0001: raise ValueError('Expected selected LR=1e-4')
    allowed = {'spatial_encoding', 'motion_input', 'fusion', 'baseline', 'alignment', 'integration_order', 'decoder'}
    for entry, job in zip(queue['jobs'], jobs):
        patch = entry.get('overrides', {})
        if entry is not queue['jobs'][0]:
            if set(patch) != {'model'} or len(patch['model']) != 1 or not set(patch['model']) <= allowed:
                raise ValueError('Each ablation must change exactly one declared model intervention')
        elif patch: raise ValueError('Full control must not carry an intervention')
        if job['config']['data'] != control['data']: raise ValueError('Window membership must match')
        train = deepcopy(job['config']['training']); train.pop('statistics_cache', None)
        common = deepcopy(control['training']); common.pop('statistics_cache', None)
        if train != common: raise ValueError('Training settings must match across ablations')


def prepare(queue, output):
    state = serial.execute(queue, output, run=False)
    jobs = serial.plan(queue, output)['jobs']; validate_study(queue, jobs)
    # Counts depend on GE bit widths, not numeric bounds. Use previously recorded NASA widths.
    stats = synthetic_statistics()
    widths = read_json(ROOT/'configs/nasa_ge_bits.json')['geo_bits']
    stats['geo_bits'] = widths
    rows=[]
    for entry, job in zip(queue['jobs'], jobs):
        seed_all(job['config']['seed'])
        model = Route1Model(job['config'], stats)
        rows.append({'name': job['name'], 'title': entry['title'], 'question': entry['question'],
                     'intervention': entry.get('overrides', {}),
                     'parameters_from_recorded_geo_bits': sum(p.numel() for p in model.parameters()),
                     'statistics_cache': job['config']['training']['statistics_cache']})
        del model
    write_json(output/'ablation_design.json', {'study': queue['study'], 'groups': rows,
               'group_count': len(rows), 'ablations_excluding_control': len(rows)-1,
               'parameter_count_geo_bits': widths, 'count_note': 'Runtime counts are authoritative if training data GE widths change.'})
    return state, jobs


def summarize(queue, output):
    state=read_json(output/'status.json'); rows=[]
    for entry in queue['jobs']:
        name=entry['name']; job=state['jobs'].get(name, {}); row={'name':name,'title':entry['title'],'status':job.get('status','planned')}
        if job.get('status')=='complete':
            row.update(job['result'])
            epochs=[]
            for attempt in job['attempts']:
                epochs.extend(read_json(p) for p in Path(attempt['output']).glob('epoch_*.json'))
            if epochs:
                best=min(epochs,key=lambda r:r['model']['ade_m'])
                row.update(best_epoch=best['epoch'],validation_metrics=best['model'])
            runtime=Path(job['output'])/'runtime.json'
            if runtime.exists(): row['runtime']=read_json(runtime)
        for split in ('val','test'):
            result=output/('evaluation_'+split)/(name+'.json')
            if result.exists(): row[split+'_evaluation']=read_json(result)
        rows.append(row)
    control=rows[0]
    for row in rows:
        for split in ('val','test'):
            key=split+'_evaluation'
            if key in row and key in control:
                base=control[key]['model']; m=row[key]['model']
                row[split+'_delta_vs_full']={k:m[k]-base[k] for k in ('ade_m','fde_m')}
                row[split+'_degradation_percent']={k:100*(m[k]/base[k]-1) for k in ('ade_m','fde_m')}
    write_json(output/'ablation_comparison.json',{'control':queue['study']['control'],'positive_delta_means_worse':True,'groups':rows})
    text=['# Transformer ablation study','', '| Group | Status | Best validation ADE (m) | Test ADE (m) | Test FDE (m) | Test ADE minus complete (m) |','|---|---|---:|---:|---:|---:|']
    fmt=lambda v:'—' if v is None else f'{v:.3f}'
    for r in rows:
        test=r.get('test_evaluation',{}).get('model',{})
        text.append(f"| {r['name']} · {r['title']} | {r['status']} | {fmt(r.get('best_validation_mde_m'))} | {fmt(test.get('ade_m'))} | {fmt(test.get('fde_m'))} | {fmt(r.get('test_delta_vs_full',{}).get('ade_m'))} |")
    (output/'ablation_comparison.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    return rows


def evaluate_study(queue, output, jobs, split, device):
    state=read_json(output/'status.json')
    if state['status']!='complete' or any(state['jobs'].get(j['name'],{}).get('status')!='complete' for j in jobs):
        raise ValueError('Finish every training group before freezing evaluation checkpoints')
    frozen=[]
    for job in jobs:
        row=state['jobs'][job['name']]; checkpoint=Path(row['result']['best_checkpoint'])
        digest=sha256(checkpoint)
        if row['checkpoint_sha256'].get(str(checkpoint))!=digest: raise ValueError('Checkpoint changed')
        frozen.append({'name':job['name'],'checkpoint':str(checkpoint),'sha256':digest,
                       'validation_mde_m':row['result']['best_validation_mde_m']})
    plan={'split':split,'selection':'all_windows' if split=='test' else 'fixed_validation_subset',
          'checkpoints':frozen,'source_sha256':serial.plan(queue,output)['source_sha256']}
    planpath=output/f'evaluation_plan_{split}.json'
    if planpath.exists() and read_json(planpath)!=plan: raise ValueError('Frozen evaluation plan changed')
    write_json(planpath,plan)
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    folder=output/('evaluation_'+split); folder.mkdir(exist_ok=True)
    contracts=[]
    for entry,job in zip(frozen,jobs):
        path=folder/(entry['name']+'.json')
        if path.exists():
            report=read_json(path)
            if report['evaluation_plan_sha256']!=fingerprint: raise ValueError('Existing evaluation mismatch')
        else:
            seed_all(job['config']['seed']); model,record=load_checkpoint(entry['checkpoint'],device)
            if record['config']!=job['config']: raise ValueError('Checkpoint config differs from frozen training plan')
            config=deepcopy(record['config'])
            if split=='test': config['data']['test_max_windows']=0
            ds,_,membership=datasets(config,(split,))
            if split=='test' and (len(ds[split])!=218925 or len(membership['test_files'])!=55):
                raise ValueError('Expected the original complete 55-flight/218925-window fixed test set')
            if record['statistics']['provenance']!=provenance(config): raise ValueError('Data provenance changed')
            print('EVALUATE',entry['name'],split,len(ds[split]),flush=True)
            report=evaluate(model,ds[split],config,device)
            report.update(split=split,window_cap=config['data'][split+'_max_windows'],
                          checkpoint_sha256=entry['sha256'],evaluation_plan_sha256=fingerprint,
                          provenance=provenance(config),
                          parameters=sum(p.numel() for p in model.parameters()),
                          selected_validation_mde_m=entry['validation_mde_m'])
            write_json(path,report)
            del model,record,ds;gc.collect()
            if str(device).startswith('cuda'):torch.cuda.empty_cache()
        contracts.append((report['windows'],report['window_order_sha256'],json.dumps(report['provenance'],sort_keys=True)))
        if len(set(contracts))!=1:raise ValueError('Evaluation windows/order/provenance differ across groups')
    summarize(queue,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',type=Path,default=ROOT/'configs/route1_ablation_transformer.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    mode=p.add_mutually_exclusive_group()
    for name in ('launch','run','status','summarize'):mode.add_argument('--'+name,action='store_true')
    mode.add_argument('--evaluate',choices=['val','test'])
    a=p.parse_args();torch.set_num_threads(2)
    queue=read_json(serial.absolute(a.queue));output=serial.absolute(a.output)
    if a.status:
        print(json.dumps(read_json(output/'status.json'),ensure_ascii=False,indent=2));return
    # Validate the design before writing a run plan or starting any worker.
    validate_study(queue,serial.plan(queue,output)['jobs'])
    if a.summarize:summarize(queue,output);return
    state,jobs=prepare(queue,output)
    print(f'GROUPS={len(jobs)} ABLATIONS={len(jobs)-1} STATUS={state["status"]}',flush=True)
    if a.evaluate:evaluate_study(queue,output,jobs,a.evaluate,a.device)
    elif a.run:
        serial.execute(queue,output,a.device,True);summarize(queue,output)
    elif a.launch:
        subprocess.run([sys.executable,str(ROOT/'scripts/route1_serial.py'),'--queue',str(serial.absolute(a.queue)),
                        '--output',str(output),'--device',a.device,'--launch'],check=True)


if __name__=='__main__':main()
