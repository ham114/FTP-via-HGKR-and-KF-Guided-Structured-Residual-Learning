"""Reuse the baseline NASA cache and exact flight/window membership."""
from pathlib import Path
import logging
import math
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from ..data import FEATURES, FlightWindows, RunningMoments, prepare_cache, read_json, sha256
from .model import KalmanBaseline, reference_options, reference_trajectory


def expand_motion(values):
    """All four angular inputs use sin/cos; source accelerations keep source units."""
    angles = np.deg2rad(values[..., 3:7])
    return np.concatenate((np.sin(angles), np.cos(angles), values[..., 7:12]), -1).astype('float32')


class Route1Windows(FlightWindows):
    def __getitem__(self, index):
        name, start = self.locate(int(index))
        values, _ = self._arrays(name)
        offsets = start + np.arange(self.history+self.horizon)*self.period
        raw = np.array(values[offsets], dtype='float32')
        return {'past_positions_m': raw[:self.history, :3], 'past_motion': expand_motion(raw[:self.history]),
                'future_positions_m': raw[self.history:, :3], 'flight_file': name, 'raw_start': start}


def select(dataset, maximum):
    if maximum < 0:
        raise ValueError('Window cap must be nonnegative (0 means all)')
    if maximum and maximum < len(dataset):
        return Subset(dataset, np.linspace(0, len(dataset)-1, maximum, dtype=np.int64).tolist())
    return dataset


def datasets(config, groups=('train', 'val')):
    d, m = config['data'], config['model']
    manifest = prepare_cache(d['source_root'], d['split_file'], d['cache_root'], logging.getLogger('route1'))
    if manifest['feature_names'] != FEATURES or manifest['position_units'] != ['m']*3:
        raise ValueError('Expected baseline NASA 12-feature metre cache')
    split = read_json(d['split_file'])
    if manifest['train_files_for_scaler'] != split['train_files']:
        raise ValueError('Cache training membership mismatch')
    result = {}
    for group in groups:
        ds = Route1Windows(d['cache_root'], split, group, m['history_length'], m['horizon'],
                           d['period_raw_rows'], d['window_stride_raw_rows'])
        result[group] = select(ds, d.get(group+'_max_windows', 0))
        if not len(result[group]):
            raise ValueError('Empty '+group+' dataset')
    return result, manifest, split


def provenance(config):
    d = config['data']
    return {'split_sha256': sha256(d['split_file']),
            'manifest_sha256': sha256(Path(d['cache_root'])/'manifest.json'),
            'window': {k: d[k] for k in ('period_raw_rows', 'window_stride_raw_rows', 'raw_dt_seconds')},
            'coordinate': 'baseline NASA per-flight E/N plus ALT height, metres; not geometric Up'}


def fit_statistics(config, train, manifest, split):
    """GE/motion fit full training flights; residual RMS fit deterministic training windows."""
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    moments = RunningMoments(13)
    for name in split['train_files']:
        raw = np.load(Path(config['data']['cache_root'])/manifest['flights'][name]['values_file'], mmap_mode='r')
        for start in range(0, len(raw), 65536):
            x = raw[start:start+65536]
            lower = np.minimum(lower, x[:, :3].min(0)); upper = np.maximum(upper, x[:, :3].max(0))
            moments.update(expand_motion(x))
    margin = np.maximum(upper-lower, 1.)*.01
    lower -= margin; upper += margin
    # Physical resolution targets: coarse 4km/400m, middle 500m/50m, fine 50m/5m.
    bits = []
    for resolution in config['model']['geo_resolutions_m']:
        proposed = [max(1, math.ceil(math.log2(max(2., float(span)/r)))) for span, r in zip(upper-lower, resolution)]
        if bits: proposed = [max(b, old+1) for b, old in zip(proposed, bits[-1])]
        if max(proposed) > 30: raise ValueError('GE range requires more than 30 bits')
        bits.append(proposed)
    dt = config['data']['raw_dt_seconds']*config['data']['period_raw_rows']
    kf = KalmanBaseline(dt, config['model']['horizon'], **config['kalman'])
    diagnostic = select(train, config['data']['statistics_max_windows'])
    squares, count = torch.zeros(3, dtype=torch.float64), 0
    for batch in DataLoader(diagnostic, batch_size=256):
        physical = reference_trajectory(batch['past_positions_m'], kf, **reference_options(config))
        local = (batch['future_positions_m']-physical['baseline_enu']) @ physical['rotation']
        squares += local.double().square().sum((0, 1)); count += local.shape[0]*local.shape[1]
    return {'geo_lower': lower.tolist(), 'geo_upper': upper.tolist(), 'geo_bits': bits,
            'actual_geo_resolution_m': [((upper-lower)/2**np.array(b)).tolist() for b in bits],
            'motion_mean': moments.result()['mean'], 'motion_scale': moments.result()['scale'],
            'residual_scale': (squares/count).sqrt().clamp_min(1.).tolist(),
            'fit_split': 'train', 'residual_fit_windows': len(diagnostic), 'provenance': provenance(config)}
