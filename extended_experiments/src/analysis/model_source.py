"""Read-only access to the model team's delivered results (a project folder or its ZIP).

The model code, training runs and predictions live in Qingyu Yan's project. This
module only reads their files; it never executes model code or writes into it.
"""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import zipfile

REQUIRED = ('results/eval/per_image_metrics.csv', 'results/selection.json')


def _safe(rel):
    path = PurePosixPath(rel)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe model-results path: {rel}')
    return path.as_posix()


class ModelResults:
    """Files from the model project, addressed by paths relative to its root.

    `location` is either the model project root (the folder that contains
    `results/eval/per_image_metrics.csv`) or a ZIP of that folder.
    """

    def __init__(self, location, results_subdir='results'):
        self.results_subdir = _safe(results_subdir)
        if self.results_subdir in ('', '.'):
            raise ValueError('A results subdirectory is required')
        self.required = tuple(self.results_path(p) for p in ('eval/per_image_metrics.csv', 'selection.json'))
        self.location = Path(location).expanduser().resolve()
        self._zip = None
        self._prefix = ''
        if self.location.is_dir():
            root = self.location
            if not (root / self.required[0]).is_file():
                nested = [p.parents[len(PurePosixPath(self.required[0]).parts) - 1]
                          for p in root.glob('*/' + self.required[0])]
                if len(nested) == 1:
                    root = nested[0]
            self.location = root
        elif zipfile.is_zipfile(self.location):
            self._zip = zipfile.ZipFile(self.location)
            names = set(self._zip.namelist())
            hits = [n[:-len(self.required[0])] for n in names if n.endswith(self.required[0])]
            if len(hits) != 1:
                raise ValueError(f'Expected one {self.required[0]} inside {self.location}')
            self._prefix = hits[0]
        else:
            raise FileNotFoundError(f'Model results not found: {self.location}')
        for rel in self.required:
            self.read(rel)

    def results_path(self, rel):
        """Resolve a results-relative name without changing read()'s legacy API."""
        return _safe(self.results_subdir + '/' + _safe(rel))

    def selection_lock(self):
        """Verify both immutable lock hashes and the evaluated selection's binding."""
        raw = self.read(self.results_path('selection_locked.json'))
        digest = sha256(raw).hexdigest()
        sidecar = self.read(self.results_path('selection_locked.sha256')).decode().split()
        if not sidecar or sidecar[0] != digest:
            raise ValueError('Selection lock byte SHA256 disagrees with its sidecar')
        lock = json.loads(raw)
        payload = {k: v for k, v in lock.items() if k != 'payload_sha256'}
        canonical = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        if lock.get('payload_sha256') != sha256(canonical).hexdigest():
            raise ValueError('Selection lock payload SHA256 mismatch')
        if lock.get('protocol_version') != 2:
            raise ValueError('Expected retraining selection lock protocol 2')
        for field in ('selection_seeds', 'final_seeds'):
            seeds = lock.get(field, [])
            if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
                raise ValueError(f'Invalid locked {field}')
        selection = json.loads(self.read(self.results_path('selection.json')))
        if selection.get('selection_locked_sha256') != digest:
            raise ValueError('Selection JSON is not bound to these selection lock bytes')
        validate_locked_runs(selection.get('selected', []), lock)
        return lock

    def read(self, rel):
        rel = _safe(rel)
        if self._zip is not None:
            return self._zip.read(self._prefix + rel)
        path = (self.location / rel).resolve()
        if not path.is_relative_to(self.location) or not path.is_file():
            raise FileNotFoundError(f'Missing model-results file: {rel}')
        return path.read_bytes()

    def sha256(self, rel):
        return sha256(self.read(rel)).hexdigest()

    def describe(self):
        kind = 'zip' if self._zip is not None else 'directory'
        return {'kind': kind, 'results_subdir': self.results_subdir,
                'per_image_metrics_sha256': self.sha256(self.required[0]),
                'selection_json_sha256': self.sha256(self.required[1])}

    def close(self):
        if self._zip is not None:
            self._zip.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def locked_configs(lock):
    """Return the lock's arm settings, accepting keyed or row-oriented JSON."""
    records = lock['selected_configs']
    if isinstance(records, dict):
        records = [dict(value, arm=arm) for arm, value in records.items()]
    result = {r['arm']: r for r in records}
    if len(records) != 4 or set(result) != {'E0', 'E1', 'E2', 'E3'}:
        raise ValueError('Lock must select exactly one setting for E0–E3')
    return result


def validate_locked_runs(runs, lock):
    """Require one selected run per locked arm/seed, with identical settings."""
    configs = locked_configs(lock)
    expected = {(a, s) for a in configs for s in lock['final_seeds']}
    actual, ids = [], []
    for run in runs:
        config = run['config']; arm = config['arm']
        actual.append((arm, config['seed'])); ids.append(run['run_id'])
        if arm not in configs or any(config[key] != configs[arm][key] for key in ('kernel', 'clip')):
            raise ValueError('Selected run settings disagree with validation lock')
        for key, value in lock.get('recipe', {}).items():
            if key in config and config[key] != value:
                raise ValueError(f'Selected run recipe disagrees with lock: {key}')
    if len(actual) != len(expected) or set(actual) != expected or len(set(ids)) != len(ids):
        raise ValueError('Expected one unique selected run for every locked arm/seed')
    return {r['run_id']: r for r in runs}
