"""Read-only access to the model team's delivered results (a project folder or its ZIP).

The model code, training runs and predictions live in Qingyu Yan's project. This
module only reads their files; it never executes model code or writes into it.
"""
from hashlib import sha256
from pathlib import Path, PurePosixPath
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

    def __init__(self, location):
        self.location = Path(location).expanduser().resolve()
        self._zip = None
        self._prefix = ''
        if self.location.is_dir():
            root = self.location
            if not (root / REQUIRED[0]).is_file():
                nested = [p.parent.parent.parent for p in root.glob('*/' + REQUIRED[0])]
                if len(nested) == 1:
                    root = nested[0]
            self.location = root
        elif zipfile.is_zipfile(self.location):
            self._zip = zipfile.ZipFile(self.location)
            names = set(self._zip.namelist())
            hits = [n[:-len(REQUIRED[0])] for n in names if n.endswith(REQUIRED[0])]
            if len(hits) != 1:
                raise ValueError(f'Expected one {REQUIRED[0]} inside {self.location}')
            self._prefix = hits[0]
        else:
            raise FileNotFoundError(f'Model results not found: {self.location}')
        for rel in REQUIRED:
            self.read(rel)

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
        return {'kind': kind, 'per_image_metrics_sha256': self.sha256(REQUIRED[0]),
                'selection_json_sha256': self.sha256(REQUIRED[1])}

    def close(self):
        if self._zip is not None:
            self._zip.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
