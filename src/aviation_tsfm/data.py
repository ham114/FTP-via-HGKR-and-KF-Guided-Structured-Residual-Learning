from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

FEATURES = ['east_m', 'north_m', 'height_m', 'pitch_deg', 'roll_deg',
            'heading_deg', 'track_deg', 'ground_speed_mps', 'vertical_rate_mps',
            'long_accel_source', 'vertical_accel_source', 'lateral_accel_source']
SOURCE = ['LATP', 'LONP', 'ALT', 'PTCH', 'ROLL', 'MH', 'TRK', 'GS', 'ALTR', 'LONG', 'VRTG', 'LATG', 'PH_NEW']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split(path, data_root):
    split = read_json(path)
    paper_path = Path(split['paper_split_path'])
    if not paper_path.is_absolute():
        paper_path = Path(path).resolve().parent / paper_path
    if sha256(paper_path) != split['paper_split_sha256']:
        raise ValueError('Paper split changed')
    paper = read_json(paper_path)
    groups = [split[f'{key}_files'] for key in ('train', 'val', 'test')]
    flat = sum(groups, [])
    available = sorted(p.name for p in Path(data_root).glob('*.csv'))
    if len(flat) != len(set(flat)) or sorted(flat) != available:
        raise ValueError('Split overlaps or does not cover current CSV files')
    if groups[2] != paper['test_files'] or set(groups[0] + groups[1]) != set(paper['train_files']):
        raise ValueError('Paper test membership was not preserved')
    return split


def geographic_positions(lat_deg, lon_deg, alt_ft):
    """Paper-compatible E/N projection; third axis is ALT in metres, not ENU Up."""
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    height = np.asarray(alt_ft, dtype=np.float64) * 0.3048
    eccentricity = (1 / 298.257223563) * (2 - 1 / 298.257223563)
    radius = 6378137.0 / np.sqrt(1 - eccentricity * np.sin(lat)**2)
    x = (radius + height) * np.cos(lat) * np.cos(lon)
    y = (radius + height) * np.cos(lat) * np.sin(lon)
    z = (radius * (1 - eccentricity) + height) * np.sin(lat)
    dx, dy, dz = x - x[0], y - y[0], z - z[0]
    east = -np.sin(lon[0]) * dx + np.cos(lon[0]) * dy
    north = -np.sin(lat[0])*np.cos(lon[0])*dx - np.sin(lat[0])*np.sin(lon[0])*dy + np.cos(lat[0])*dz
    east[0] = north[0] = 0
    return np.column_stack((east, north, height))


class RunningMoments:
    def __init__(self, width):
        self.count, self.mean, self.m2 = 0, np.zeros(width), np.zeros(width)

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        n = len(values)
        mean = values.mean(axis=0)
        delta = mean - self.mean
        total = self.count + n
        self.m2 += ((values - mean)**2).sum(axis=0) + delta**2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def result(self):
        std = np.sqrt(self.m2 / self.count)
        return {'count': self.count, 'mean': self.mean.tolist(), 'scale': np.where(std > 1e-12, std, 1).tolist(),
                'constant_features': np.flatnonzero(std <= 1e-12).tolist(), 'ddof': 0}


class Standardizer:
    def __init__(self, record):
        self.mean = np.asarray(record['mean'], dtype=np.float64)
        self.scale = np.asarray(record['scale'], dtype=np.float64)

    def transform(self, values, columns=None):
        columns = slice(None) if columns is None else columns
        return (values - self.mean[columns]) / self.scale[columns]

    def inverse(self, values, columns=None):
        columns = slice(None) if columns is None else columns
        return values * self.scale[columns] + self.mean[columns]


def prepare_cache(data_root, split_path, cache_root, logger):
    data_root, cache_root = Path(data_root), Path(cache_root)
    split = validate_split(split_path, data_root)
    files = sorted(data_root.glob('*.csv'))
    fingerprints = {p.name: {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in files}
    split_digest = sha256(split_path)
    manifest_path = cache_root/'manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest['source_fingerprints'] != fingerprints or manifest['split_sha256'] != split_digest or manifest['schema_version'] != 1:
            raise ValueError('Cache provenance differs; use a new cache directory')
        for entry in manifest['flights'].values():
            for key in ('values_file', 'phase_file'):
                if not (cache_root/entry[key]).is_file():
                    raise ValueError('Incomplete cache')
        logger.info('Using existing continuous cache: %s', cache_root)
        return manifest
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root/'flights').mkdir(exist_ok=True)
    moments = RunningMoments(len(FEATURES))
    train_names = set(split['train_files'])
    flights = {}
    for i, path in enumerate(files):
        frame = pd.read_csv(path, usecols=SOURCE).apply(pd.to_numeric, errors='raise')
        source = frame[SOURCE].to_numpy(dtype=np.float64)
        if not np.isfinite(source).all():
            raise ValueError(f'Nonfinite source values in {path.name}')
        if (np.abs(frame.LATP) > 90).any() or (np.abs(frame.LONP) > 180).any():
            raise ValueError(f'Invalid coordinates: {path.name}')
        positions = geographic_positions(frame.LATP.to_numpy(), frame.LONP.to_numpy(), frame.ALT.to_numpy())
        values = np.column_stack((positions, frame.PTCH, frame.ROLL, frame.MH, frame.TRK,
                                  frame.GS * (1852/3600), frame.ALTR * (0.3048/60), frame.LONG, frame.VRTG, frame.LATG)).astype('float32')
        phase_values = frame.PH_NEW.to_numpy()
        if not np.equal(phase_values, np.rint(phase_values)).all():
            raise ValueError(f'Noninteger PH_NEW: {path.name}')
        phase = phase_values.astype('int16')
        if path.name in train_names:
            moments.update(values)
        stem = path.stem
        for suffix, array in [('values', values), ('phase', phase)]:
            target = cache_root/'flights'/f'{stem}.{suffix}.npy'
            with target.with_suffix('.tmp').open('wb') as stream:
                np.save(stream, array, allow_pickle=False)
            target.with_suffix('.tmp').replace(target)
        flights[path.name] = {'length': len(values), 'values_file': f'flights/{stem}.values.npy',
                              'phase_file': f'flights/{stem}.phase.npy', 'source_sha256': sha256(path),
                              'origin_lat_lon_alt_ft': frame[['LATP', 'LONP', 'ALT']].iloc[0].tolist(),
                              'negative_gs_rows': int((frame.GS < 0).sum()), 'source_policy': 'preserved_no_clipping_or_smoothing'}
        if (i+1) % 50 == 0:
            logger.info('Prepared %d/%d flights', i+1, len(files))
    manifest = {'schema_version': 1, 'feature_names': FEATURES, 'position_columns': [0, 1, 2],
                'position_units': ['m', 'm', 'm'], 'coordinate_note': 'per-flight first-point horizontal EN projection plus ALT height, not geometric Up',
                'source_root': str(data_root), 'source_fingerprints': fingerprints, 'split_sha256': split_digest,
                'train_files_for_scaler': split['train_files'], 'scaler': moments.result(), 'flights': flights}
    write_json(manifest_path, manifest)
    logger.info('Cache complete: %d flights; scaler fitted to %d training rows', len(flights), moments.count)
    return manifest


class FlightWindows(Dataset):
    def __init__(self, cache_root, split, group, history=36, horizon=36, period=5, stride=1, normalized=False):
        if min(history, horizon, period, stride) < 1:
            raise ValueError('Window parameters must be positive')
        self.root = Path(cache_root)
        self.manifest = read_json(self.root/'manifest.json')
        self.history, self.horizon, self.period, self.stride = history, horizon, period, stride
        self.span = (history+horizon-1)*period+1
        self.names = list(split[group+'_files'])
        self.counts = [max(0, (self.manifest['flights'][name]['length']-self.span)//stride+1) for name in self.names]
        self.ends = np.cumsum(self.counts).tolist()
        self.maps = OrderedDict()
        self.normalized = normalized
        self.scaler = Standardizer(self.manifest['scaler'])

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        flight = bisect_right(self.ends, index)
        previous = self.ends[flight-1] if flight else 0
        return self.names[flight], (index-previous)*self.stride

    def _arrays(self, name):
        if name not in self.maps:
            entry = self.manifest['flights'][name]
            self.maps[name] = tuple(np.load(self.root/entry[key], mmap_mode='r', allow_pickle=False) for key in ('values_file', 'phase_file'))
        self.maps.move_to_end(name)
        while len(self.maps) > 16:
            self.maps.popitem(last=False)
        return self.maps[name]

    def __getitem__(self, index):
        name, start = self.locate(int(index))
        values, phase = self._arrays(name)
        offsets = start + np.arange(self.history+self.horizon)*self.period
        positions = np.array(values[offsets, :3], dtype=np.float32)
        past = positions[:self.history]
        future = positions[self.history:]
        return {'past_values': self.scaler.transform(past, slice(0, 3)).astype('float32') if self.normalized else past,
                'future_values': self.scaler.transform(future, slice(0, 3)).astype('float32') if self.normalized else future,
                'past_positions_m': past, 'future_positions_m': future,
                'past_observed_mask': np.ones_like(past, dtype=bool), 'future_observed_mask': np.ones_like(future, dtype=bool),
                'future_phase': np.array(phase[offsets[self.history:]], dtype=np.int16),
                'flight_file': name, 'raw_start': start}
