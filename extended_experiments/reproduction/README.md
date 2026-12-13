# Reproduction entry points

Run from `extended_experiments/`:

- `python -m reproduction verify`: retained-file hashes, frozen assets, source/locks/checkpoints and all GT/PNG metrics; no inference.
- `python -m reproduction tests`: the full teacher-package test suite.
- `python -m reproduction stage --variant main|e4 --destination <new-folder>`: isolated copy with the required runtime paths.
- `python -m reproduction analyze --target main|e4`: regenerate current tables and figures in a fresh copy.
- `python -m reproduction replay`: original CUDA replay, retaining recorded-device guards.
- `python -m reproduction.train_e4`: fresh-output E4 stages, without inheriting old approvals.

See [README](../README.md) and [fresh training commands](../docs/REPRODUCING.md).
