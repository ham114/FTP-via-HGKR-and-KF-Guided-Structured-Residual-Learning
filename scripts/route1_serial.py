"""Reusable immutable serial queue. Plan by default; --launch detaches, --run executes."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from aviation_tsfm.data import read_json, write_json, sha256
from aviation_tsfm.route1.cli import load_config


def stamp():
    return datetime.now(timezone.utc).isoformat()


def absolute(path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT/p).resolve()


def merge(base, patch):
    result = deepcopy(base)
    for key, value in patch.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


@contextmanager
def controller_lock(path):
    """OS lock is released after crash; stale PID files cannot block recovery."""
    with Path(path).open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream, fcntl.LOCK_UN)


def plan(queue, output):
    base = load_config(absolute(queue['base_config']))
    jobs, seen = [], set()
    for entry in queue['jobs']:
        name = entry['name']
        if not name or name in seen or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in name):
            raise ValueError('Unique safe job names are required')
        seen.add(name)
        c = merge(base, queue.get('overrides', {})); c = merge(c, entry.get('overrides', {}))
        # Baseline/frame interventions require their own train-only residual RMS.
        baseline = c['model'].get('baseline', 'kf'); alignment = c['model'].get('alignment', 'motion')
        if baseline not in ('kf', 'cv') or alignment not in ('motion', 'global'):
            raise ValueError('Invalid reference intervention')
        suffix = '' if (baseline, alignment) == ('kf', 'motion') else f'_{baseline}_{alignment}'
        c['training']['statistics_cache'] = str(output/f'shared_statistics{suffix}.json')
        if c['data'] != merge(base, queue.get('overrides', {}))['data']:
            raise ValueError('Every job must share data membership and sampling')
        if c['model']['d_model'] != 768: raise ValueError('This queue fixes the agreed 768-dimensional embedding')
        jobs.append({'name': name, 'config': c, 'config_path': str(output/'configs'/f'{name}.json')})
    if not jobs: raise ValueError('Empty queue')
    files = [*sorted((ROOT/'src/aviation_tsfm/route1').glob('*.py')), ROOT/'src/aviation_tsfm/data.py',
             ROOT/'src/aviation_tsfm/metrics.py', Path(__file__), ROOT/'scripts/route1.py']
    files += [absolute(p) for p in queue.get('source_files', [])]
    return {'format': 'route1_serial_v1', 'jobs': jobs,
            'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in files}}


def execute(queue, output, device='cuda', run=False):
    output = absolute(output); output.mkdir(parents=True, exist_ok=True)
    with controller_lock(output/'controller.lock'):
        resolved = plan(queue, output)
        fingerprint = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
        status_path = output/'status.json'
        state = read_json(status_path) if status_path.exists() else {'plan_sha256': fingerprint, 'status': 'planned', 'jobs': {}}
        if state['plan_sha256'] != fingerprint: raise ValueError('Queue/config/code changed; use a new output directory')
        write_json(output/'plan.json', resolved)
        for job in resolved['jobs']: write_json(job['config_path'], job['config'])
        write_json(status_path, state)
        if not run: return state
        state.update(status='running', controller_pid=os.getpid(), updated=stamp(), current=None)
        write_json(status_path, state)
        process = None
        try:
            for job in resolved['jobs']:
                name = job['name']; prior = state['jobs'].get(name, {})
                if prior.get('status') == 'complete':
                    for key, digest in prior['checkpoint_sha256'].items():
                        if sha256(key) != digest: raise ValueError('Completed checkpoint changed: '+key)
                    continue
                attempt = len(prior.get('attempts', []))+1
                folder = output/'jobs'/name/f'attempt_{attempt:02d}'
                log = output/f'{name}_attempt_{attempt:02d}.log'
                command = [sys.executable, '-u', str(ROOT/'scripts/route1.py'), 'train', '--config', job['config_path'],
                           '--device', device, '--output', str(folder)]
                previous_attempts = prior.get('attempts', [])
                for old in reversed(previous_attempts):
                    last = Path(old['output'])/'last.pt'
                    if last.exists():
                        command += ['--resume', str(last)]; break
                row = {'status': 'running', 'log': str(log), 'output': str(folder), 'started': stamp(),
                       'attempts': previous_attempts+[{'output': str(folder), 'log': str(log), 'started': stamp()}]}
                state['jobs'][name] = row; state['current'] = name
                print(f'START {name} LOG={log}', flush=True)
                started = time.perf_counter()
                with log.open('w', encoding='utf-8') as stream:
                    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                               stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
                    row['pid'] = process.pid; write_json(status_path, state)
                    while process.poll() is None:
                        progress = folder/'progress.json'
                        if progress.exists(): row['progress'] = read_json(progress)
                        row['wall_seconds'] = time.perf_counter()-started
                        state['updated'] = stamp(); write_json(status_path, state)
                        time.sleep(10)
                row['exit_code'] = process.returncode
                if process.returncode: raise RuntimeError(f'{name} exited {process.returncode}; see {log}')
                result = read_json(folder/'result.json')
                if result['status'] != 'complete': raise ValueError('Training did not finish normally')
                row.update(status='complete', result=result, finished=stamp(), wall_seconds=time.perf_counter()-started,
                           checkpoint_sha256={str(folder/f): sha256(folder/f) for f in ('best.pt', 'last.pt')})
                write_json(status_path, state)
                write_json(output/'comparison.json', {k: v['result'] for k, v in state['jobs'].items() if v['status'] == 'complete'})
                print(f'COMPLETE {name} best_mde={result["best_validation_mde_m"]:.3f}', flush=True)
            state.update(status='complete', current=None, finished=stamp())
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate(); process.wait()
            if state.get('current'): state['jobs'][state['current']]['status'] = 'failed'
            state.update(status='failed', error=repr(error), updated=stamp())
            write_json(status_path, state)
            raise
        write_json(status_path, state)
        return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue', default=str(ROOT/'configs/route1_serial_768.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    mode = p.add_mutually_exclusive_group(); mode.add_argument('--run', action='store_true'); mode.add_argument('--launch', action='store_true'); mode.add_argument('--status', action='store_true')
    a = p.parse_args(); output = absolute(a.output)
    if a.status:
        print(json.dumps(read_json(output/'status.json'), ensure_ascii=False, indent=2)); return
    queue = read_json(absolute(a.queue))
    if a.launch:
        state = execute(queue, output, a.device, False)
        if state['status'] == 'running': raise RuntimeError('Queue is already running; use --status')
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--queue', str(absolute(a.queue)),
                   '--output', str(output), '--device', a.device, '--run']
        with (output/'controller.log').open('a', encoding='utf-8') as stream:
            options = {'creationflags': subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, **options)
        write_json(output/'launcher.json', {'pid': child.pid, 'started': stamp(), 'command': command})
        print(f'CONTROLLER_PID={child.pid}\nCONTROLLER_LOG={output/"controller.log"}\nSTATUS={output/"status.json"}')
    else:
        state = execute(queue, output, a.device, a.run)
        print('STATUS='+state['status'])


if __name__ == '__main__': main()
