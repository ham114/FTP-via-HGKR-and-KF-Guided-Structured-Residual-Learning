"""Independent route-one training/evaluation entry point sharing baseline data."""
import argparse
import hashlib
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from ..data import read_json, write_json
from ..metrics import Metrics
from .data import datasets, fit_statistics, provenance, select
from .model import Route1Model, IntegratedBasisDecoder, reference_options

ROOT = Path(__file__).resolve().parents[3]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_config(path):
    c = read_json(path)
    if c['format'] != 'route1_nasa_v1': raise ValueError('Unsupported route1 config')
    for key in ('source_root', 'cache_root', 'split_file'):
        p = Path(c['data'][key])
        if not p.is_absolute(): c['data'][key] = str(ROOT/p)
    if c['model']['embedding'] not in ('conv', 'tcn'): raise ValueError('Unknown embedding')
    if min(c['training']['position_scale_m']+c['training']['velocity_scale_mps']) <= 0:
        raise ValueError('Loss scales must be positive')
    if c['training']['epochs'] < 1: raise ValueError('epochs must be positive')
    return c


def physical_loss(output, target, past, config):
    t = config['training']; pred = output['pred_enu']
    loss = F.smooth_l1_loss((pred-target)/pred.new_tensor(t['position_scale_m']), torch.zeros_like(pred))
    if t['velocity_weight']:
        dt = config['data']['raw_dt_seconds']*config['data']['period_raw_rows']
        p = torch.cat((past[:, -1:], pred), 1); y = torch.cat((past[:, -1:], target), 1)
        error = (p.diff(dim=1)-y.diff(dim=1))/(dt*pred.new_tensor(t['velocity_scale_mps']))
        loss = loss + t['velocity_weight']*F.smooth_l1_loss(error, torch.zeros_like(error))
    return loss


def inputs(batch, device):
    return batch['past_positions_m'].to(device), batch['past_motion'].to(device)


def metrics(errors):
    return {'mde_m': float(errors.mean()), 'ade_m': float(errors.mean()),
            'fde_m': float(errors[:, -1].mean()), 'per_horizon_mde_m': errors.mean(0).tolist()}


@torch.no_grad()
def evaluate(model, dataset, config, device, output_dir=None):
    model.eval(); rows = []; total = 0; clipped = torch.zeros(3, dtype=torch.float64); observed = 0
    accumulators = {key: Metrics(model.settings['horizon']) for key in ('model', 'reference', 'cv')}
    window_digest = hashlib.sha256()
    start = time.perf_counter()
    for batch in DataLoader(dataset, batch_size=config['training']['eval_batch_size'], shuffle=False):
        p, motion = inputs(batch, device); result = model(p, motion)
        target = batch['future_positions_m'].to(device)
        dt = config['data']['raw_dt_seconds']*config['data']['period_raw_rows']
        tau = torch.arange(1, model.settings['horizon']+1, device=device)*dt
        cv = p[:, -1:] + tau[None, :, None]*(p[:, -1:]-p[:, -2:-1])/dt
        for key, value in [('model', result['pred_enu']), ('reference', result['baseline_enu']), ('cv', cv)]:
            accumulators[key].update(value.cpu().numpy(), target.cpu().numpy())
        for name, raw in zip(batch['flight_file'], batch['raw_start']):
            window_digest.update(f'{name}:{int(raw)}\n'.encode())
        if output_dir:
            rows.extend({'flight_file': name, 'raw_start': int(raw)} for name, raw in zip(batch['flight_file'], batch['raw_start']))
        clipped += result['geo_clipped'].sum((0, 1)).cpu(); observed += p.shape[0]*p.shape[1]
        total += p.shape[0]
    if not total: raise ValueError('Empty evaluation set')
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    report = {'windows': total, 'window_cap': config['data'].get('val_max_windows', 0),
              'geo_clip_fraction_xyz': (clipped/observed).tolist(),
              'window_order_sha256': window_digest.hexdigest(),
              'elapsed_seconds_including_data_and_kf': time.perf_counter()-start}
    for key, accumulator in accumulators.items():
        report[key] = accumulator.result()
        report[key]['mde_m'] = report[key]['ade_m']
    report['reference_options'] = model.reference_options
    if model.reference_options['baseline'] == 'kf': report['kf'] = report['reference']
    if output_dir: write_json(Path(output_dir)/'window_index.json', rows)
    return report


@torch.no_grad()
def diagnostic(model, dataset, config, device):
    dataset = select(dataset, config['data']['diagnostic_max_windows'])
    ks = sorted(set([k for k in (2, 4, 6, 8, 12, model.settings['basis_k']) if k <= model.settings['horizon']]))
    records = {}; operators = {}
    orders = sorted(set([1, 2, model.settings['integration_order']]))
    for order in orders:
        for k in ks:
            decoder = IntegratedBasisDecoder(model.settings['horizon'], k, model.kalman.dt,
                                             model.decoder.scale.tolist(), order).to(device)
            phi = decoder.phi.double()
            if model.settings['initial_velocity']:
                phi = torch.cat((phi, (decoder.tau/(decoder.horizon*decoder.dt)).double()[:, None]), 1)
            singular = torch.linalg.svdvals(phi)
            key = f'dct_order{order}_k{k}'
            operators[key] = (phi, torch.linalg.pinv(phi), singular)
            records[key] = {'singular_values': singular.tolist(), 'condition_number': float(singular[0]/singular[-1]),
                            'error_sum': torch.zeros(model.settings['horizon'], dtype=torch.float64)}
    if model.decoder_kind == 'direct':
        phi = torch.eye(model.settings['horizon'], dtype=torch.float64, device=device)
        operators['direct_position_head'] = (phi, phi, torch.ones(len(phi), device=device))
        records['direct_position_head'] = {'singular_values': [1.]*len(phi), 'condition_number': 1.,
                                          'error_sum': torch.zeros(len(phi), dtype=torch.float64)}
    count = 0
    for batch in DataLoader(dataset, batch_size=config['training']['eval_batch_size']):
        p, _ = inputs(batch, device); physical = model.physical(p)
        local = ((batch['future_positions_m'].to(device)-physical['baseline_enu']) @ physical['rotation']).double()
        normalized = local/model.decoder.scale.double()
        for key, (phi, pinv, _) in operators.items():
            reconstructed = (phi @ (pinv @ normalized))*model.decoder.scale.double()
            records[key]['error_sum'] += (reconstructed-local).norm(dim=-1).sum(0).cpu()
        count += len(p)
    for value in records.values(): value.update(metrics((value.pop('error_sum')/count)[None]))
    return {'oracle_only_not_prediction': True, 'windows': count, 'basis_comparison': records,
            'reference_options': model.reference_options, 'actual_decoder': model.decoder_kind,
            'actual_integration_order': model.settings['integration_order'] if model.decoder_kind != 'direct' else None}


def checkpoint(path, model, optimizer, config, statistics, epoch, best, stale):
    # Atomic replacement makes interruptions leave the preceding checkpoint usable.
    path = Path(path); tmp = path.with_suffix('.tmp')
    torch.save({'config': config, 'statistics': statistics, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'epoch': epoch, 'best_mde': best, 'stale': stale,
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, tmp)
    tmp.replace(path)


def load_checkpoint(path, device):
    record = torch.load(path, map_location='cpu', weights_only=True)
    model = Route1Model(record['config'], record['statistics']).to(device)
    model.load_state_dict(record['model'], strict=True)
    return model, record


def train(config, out, device, resume=None):
    data, manifest, split = datasets(config)
    contract = {'provenance': provenance(config), 'kalman': config['kalman'],
                'window': {k: config['model'][k] for k in ('history_length', 'horizon', 'geo_resolutions_m')},
                'sampling': {k: config['data'][k] for k in ('train_max_windows', 'statistics_max_windows')}}
    options = reference_options(config)
    if options != {'baseline': 'kf', 'alignment': 'motion'}: contract['reference_options'] = options
    if resume:
        model, record = load_checkpoint(resume, device)
        if record['config'] != config: raise ValueError('Resume requires the exact saved config')
        statistics = record['statistics']
        if statistics['provenance'] != provenance(config): raise ValueError('Dataset changed since checkpoint')
    else:
        cache = config['training'].get('statistics_cache')
        if cache and Path(cache).exists():
            statistics = read_json(cache)
            if statistics.get('fit_contract') != contract: raise ValueError('Shared statistics contract changed')
            print('Reusing verified train-only statistics: '+str(cache), flush=True)
        else:
            print('Fitting GE/motion statistics and residual scales on training data only', flush=True)
            statistics = fit_statistics(config, data['train'], manifest, split)
            statistics['fit_contract'] = contract
            if cache: write_json(cache, statistics)
        model = Route1Model(config, statistics).to(device)
    write_json(out/'statistics.json', statistics); write_json(out/'resolved_config.json', config)
    write_json(out/'runtime.json', {'python': sys.executable, 'prefix': sys.prefix, 'torch': torch.__version__,
                                   'device': str(device), 'parameters': sum(p.numel() for p in model.parameters()),
                                   'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
                                   'reference_options': options})
    # Mandatory pre-training representation check, using train/validation only.
    for group in ('train', 'val'):
        print('Computing oracle representation diagnostic: '+group, flush=True)
        write_json(out/f'oracle_{group}.json', diagnostic(model, data[group], config, device))
    t = config['training']; optimizer = torch.optim.AdamW(model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    epoch_start, best, stale = 0, float('inf'), 0
    if resume:
        optimizer.load_state_dict(record['optimizer']); epoch_start = record['epoch']+1
        best, stale = record['best_mde'], record['stale']
        torch.set_rng_state(record['torch_rng'])
        if record['cuda_rng'] and torch.cuda.is_available(): torch.cuda.set_rng_state_all(record['cuda_rng'])
    generator = torch.Generator() if 'shuffle_seed' in t else None
    loader = DataLoader(data['train'], batch_size=t['batch_size'], shuffle=True, num_workers=t['num_workers'], generator=generator)
    accumulation = t.get('gradient_accumulation_steps', 1)
    if accumulation < 1: raise ValueError('gradient_accumulation_steps must be positive')
    print(f'TRAIN_WINDOWS={len(data["train"])} VAL_WINDOWS={len(data["val"])} MICRO_BATCH={t["batch_size"]} ACCUMULATION={accumulation}', flush=True)
    history = sorted(out.glob('epoch_*.json'))
    if resume and not history: history = sorted(Path(resume).parent.glob('epoch_*.json'))
    epoch_seconds = [read_json(p)['epoch_seconds'] for p in history if 'epoch_seconds' in read_json(p)]
    if resume:
        prior_best = Path(resume).parent/'best.pt'
        if prior_best.exists() and not (out/'best.pt').exists():
            import shutil
            shutil.copy2(prior_best, out/'best.pt')
    for epoch in range(epoch_start, t['epochs']):
        if generator is not None: generator.manual_seed(t['shuffle_seed']+epoch)
        epoch_started = time.perf_counter()
        model.train(); loss_sum = 0.; count = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            p, motion = inputs(batch, device); target = batch['future_positions_m'].to(device)
            loss = physical_loss(model(p, motion), target, p, config)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            group_start = ((step-1)//accumulation)*accumulation
            group_samples = min(accumulation*t['batch_size'], len(data['train'])-group_start*t['batch_size'])
            (loss*(len(p)/group_samples)).backward()
            if step % accumulation == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), t['max_grad_norm'], error_if_nonfinite=True)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())*len(p); count += len(p)
            if step % t.get('log_steps', 100) == 0 or step == 1:
                elapsed = time.perf_counter()-epoch_started
                write_json(out/'progress.json', {'status': 'training', 'epoch': epoch+1, 'epochs': t['epochs'],
                           'batch': step, 'batches': len(loader), 'train_loss': loss_sum/count,
                           'elapsed_epoch_seconds': elapsed, 'estimated_training_epoch_seconds': elapsed/step*len(loader)})
                print(f'epoch={epoch+1} batch={step}/{len(loader)} train_loss={loss_sum/count:.6f}', flush=True)
        report = evaluate(model, data['val'], config, device)
        score = report['model']['mde_m']; improved = score < best
        best = min(best, score); stale = 0 if improved else stale+1
        report.update(epoch=epoch+1, train_loss=loss_sum/count, best_validation_mde_m=best)
        write_json(out/f'epoch_{epoch+1:03d}.json', report)
        checkpoint(out/'last.pt', model, optimizer, config, statistics, epoch, best, stale)
        if improved: checkpoint(out/'best.pt', model, optimizer, config, statistics, epoch, best, stale)
        duration = time.perf_counter()-epoch_started; epoch_seconds.append(duration)
        report.update(epoch_seconds=duration, elapsed_training_seconds=sum(epoch_seconds),
                      estimated_remaining_seconds=float(np.median(epoch_seconds[-3:]))*(t['epochs']-epoch-1))
        write_json(out/f'epoch_{epoch+1:03d}.json', report)
        write_json(out/'progress.json', dict(report, status='epoch_complete', epochs=t['epochs']))
        print(f'epoch={epoch+1} loss={loss_sum/count:.6f} val_mde_m={score:.3f} epoch_seconds={duration:.1f} eta_seconds={report["estimated_remaining_seconds"]:.1f}', flush=True)
        if stale >= t['patience']: break
    # Retain a previously selected best model when resuming in a new output directory.
    if not (out/'best.pt').exists() and resume:
        prior_best = Path(resume).parent/'best.pt'
        if prior_best.exists():
            import shutil
            shutil.copy2(prior_best, out/'best.pt')
    write_json(out/'result.json', {'status': 'complete', 'completed_epochs': epoch+1 if epoch_start < t['epochs'] else epoch_start,
                'best_validation_mde_m': best, 'early_stopped': stale >= t['patience'],
                'mean_epoch_seconds': float(np.mean(epoch_seconds)) if epoch_seconds else None,
                'last_checkpoint': str(out/'last.pt'), 'best_checkpoint': str(out/'best.pt')})


def synthetic_statistics():
    return {'geo_lower': [-1e5, -1e5, -1000], 'geo_upper': [1e5, 1e5, 20000],
            'geo_bits': [[5, 5, 5], [8, 8, 8], [12, 12, 12]],
            'motion_mean': [0.]*13, 'motion_scale': [1.]*13, 'residual_scale': [100., 100., 10.]}


def smoke(config, out, device):
    c = deepcopy(config); c['training']['epochs'] = 1
    stats = synthetic_statistics(); model = Route1Model(c, stats).to(device)
    b, t, h = 4, c['model']['history_length'], c['model']['horizon']
    dt = model.kalman.dt
    velocity = torch.tensor([40., 30., 2.], device=device)
    p = torch.arange(t, device=device)[None, :, None]*dt*velocity + torch.zeros(b, t, 3, device=device)
    target = p[:, -1:] + torch.arange(1, h+1, device=device)[None, :, None]*dt*velocity
    target = target + torch.linspace(0, 50, h, device=device)[None, :, None]
    motion = torch.randn(b, t, 13, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    losses = []
    for _ in range(3):
        optimizer.zero_grad(); loss = physical_loss(model(p, motion), target, p, c)
        loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad(): before = model(p, motion)['pred_enu']
    checkpoint(out/'smoke.pt', model, optimizer, c, stats, 0, losses[-1], 0)
    restored, _ = load_checkpoint(out/'smoke.pt', device); restored.eval()
    with torch.no_grad(): after = restored(p, motion)['pred_enu']
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    if not torch.isfinite(after).all(): raise AssertionError('Nonfinite predictions')
    write_json(out/'smoke.json', {'synthetic_only': True, 'losses': losses, 'prediction_shape': list(after.shape),
                                 'parameters': sum(p.numel() for p in model.parameters()), 'reload_exact': True,
                                 'python': sys.executable, 'torch': torch.__version__, 'device': str(device)})


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['smoke', 'diagnose', 'train', 'evaluate', 'infer'])
    parser.add_argument('--config', default=str(ROOT/'configs/route1_default.json'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--input', type=Path, help='NPZ with past_positions_m [B,T,3], past_motion [B,T,13]')
    args = parser.parse_args()
    c = load_config(args.config); seed_all(c['seed']); torch.set_num_threads(min(8, torch.get_num_threads()))
    out = args.output or ROOT/c['artifact_root']/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    if args.command == 'smoke': smoke(c, out, args.device)
    elif args.command == 'train': train(c, out, args.device, args.resume)
    elif args.command == 'diagnose':
        data, manifest, split = datasets(c)
        stats = fit_statistics(c, data['train'], manifest, split)
        write_json(out/'statistics.json', stats)
        model = Route1Model(c, stats).to(args.device)
        for group in ('train', 'val'):
            write_json(out/f'oracle_{group}.json', diagnostic(model, data[group], c, args.device))
            write_json(out/f'baselines_{group}.json', evaluate(model, select(data[group], c['data']['diagnostic_max_windows']), c, args.device))
    else:
        if not args.checkpoint: parser.error('--checkpoint required')
        model, record = load_checkpoint(args.checkpoint, args.device); model.eval(); c = record['config']
        if args.command == 'infer':
            if not args.input: parser.error('--input required')
            with np.load(args.input, allow_pickle=False) as x, torch.no_grad():
                result = model(torch.tensor(x['past_positions_m'], device=args.device, dtype=torch.float32),
                               torch.tensor(x['past_motion'], device=args.device, dtype=torch.float32))
            np.savez_compressed(out/'predictions.npz', **{k: result[k].cpu().numpy() for k in
                                ('pred_enu', 'baseline_enu', 'residual_local', 'coefficients')})
        else:
            data, _, _ = datasets(c, (args.split,))
            if record['statistics']['provenance'] != provenance(c): raise ValueError('Dataset provenance changed')
            report = evaluate(model, data[args.split], c, args.device, out)
            report.update(split=args.split, window_cap=c['data'].get(args.split+'_max_windows', 0))
            write_json(out/'evaluation.json', report)
    print('RUN_DIRECTORY='+str(out), flush=True)


if __name__ == '__main__': main()
