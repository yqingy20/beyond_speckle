# Fresh-output reproduction commands

Run commands from `extended_experiments/` with the environment in README.md active. Keep the delivered
results and protocol evidence intact. New experiments use separate output directories.

## Main grid, final seeds and evaluation

```powershell
& $pythonExe -m reproduction stage --variant main --destination replication/main-rerun
Push-Location replication/main-rerun/Qingyu
$recipe = @('--device','cuda','--threads','2','--stem','1','--width','16',
  '--lr','0.0003','--weight-decay','0.01','--schedule','cosine','--warmup','3',
  '--grad-clip','1','--batch','16','--epochs','150','--min-epochs','30','--patience','30')
& $pythonExe -m src.experiment --stage grid --arms E0,E1,E2,E3 --select-seeds 0,1,2 `
  --seeds 0,1,2,3,4 --output replication_main @recipe
Get-FileHash replication_main/selection_locked.json -Algorithm SHA256
& $pythonExe -m src.experiment --stage final --seeds 0,1,2,3,4 --output replication_main @recipe
& $pythonExe -m src.experiment --stage eval --eval-all --seeds 0,1,2,3,4 --output replication_main @recipe
& $pythonExe -m src.verify_results --output replication_main --replay
& $pythonExe -m src.analysis_v2 --output replication_main --yishan-root ../Yishan
Pop-Location
```

The five-seed target and validation-only selection protocol remain fixed. Grid trains27 distinct
candidate/seed runs, writes the immutable lock and its whole-file SHA256, then final adds8 selected
runs. Test inference only occurs in eval after the lock. Record the actual runtime environment and
stage durations; never edit an archived config or force a source hash match. The fresh output `replication_main` is distinct from the
archived `results_v2`. The historical pilot was accepted as a documented deviation; reproducing
that accepted fixed recipe is different from claiming to rerun and pass all pilot criteria.

A new-output run may differ numerically and may select different pipeline parameters. Report its
actual validation choice, failed runs and new test results. Do not overwrite the old lock/metrics,
replace a failed seed, or use test performance to choose the recipe.

## E4 fixed-configuration rerun against archived E0–E3

```powershell
& $pythonExe -m reproduction stage --variant e4 --destination replication/e4-rerun
& $pythonExe -m reproduction.train_e4 --workspace replication/e4-rerun --output replication_e4 --stage plan
& $pythonExe -m reproduction.train_e4 --workspace replication/e4-rerun --output replication_e4 --stage repro
# Continue only if the newly registered gate passes; otherwise stop and retain evidence.
& $pythonExe -m reproduction.train_e4 --workspace replication/e4-rerun --output replication_e4 --stage train
& $pythonExe -m reproduction.train_e4 --workspace replication/e4-rerun --output replication_e4 --stage eval
```

The wrapper changes only the experiment output root in memory; it does not change the model,
training recipe, seeds, protected reference results, original source bytes or gate threshold.
It creates an inventory of retained main-reference files, but never copies historical STOP/approval
files into a new experiment. Exact recorded hardware, driver, Python and installed-package guards
remain in force. A gate failure is a stop and requires a new user decision. New E4 analysis should
receive the same explicit output-root setting in a separate process; the delivery's standard
analysis command intentionally targets only the archived experiment in a fresh copied workspace.

## Copy and source rules

A destination must not already exist. Inside extended_experiments, staging is restricted to `replication/`.
`main` replaces only the staged model.py with the exact pre-E4 source from protocol/main_model.py;
the other registered main training sources are shared and unchanged. `e4` keeps the E4-compatible model.
Both preserve original data, checkpoints and predictions byte-for-byte.
The historical workspace names are recreated only inside these reproduction copies because
registered source/protected-file guards refer to those paths. They are not new top-level GitHub
components. Training/preprocessing code and original feature definitions retain their recorded hashes.
Analysis imports support the compact package layout. No helper silently deletes, retrains or overwrites the delivered experiment.
