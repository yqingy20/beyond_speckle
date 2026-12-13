# Accepted main-experiment recipe

The recipe was determined using E0 train/validation only; test data were not used for selection.
The prespecified third-pilot criteria **did not strictly pass**: seed1 epoch2 produced validation
Dice0 and positive-pixel fraction0 during warmup. Warmup was not exempt. Continuation was explicitly
approved as a protocol deviation, not reclassified as a strict pass.

Pilot mean best validation Dice: 0.7582548396; sample seed SD: 0.0032731050.
Best epochs for seeds0/1/2:95/68/84. Evidence: [pilot acceptance](../protocol/pilot/round3_acceptance.csv),
[all acceptance records and third-pilot histories](../protocol/pilot/),
[approval](recipe_acceptance_deviation.json), and pilot_curves.png.
The first two pilot rounds retain acceptance summaries; development weights/logs are excluded.

## Frozen recipe

```json
{
  "epochs": 150,
  "patience": 30,
  "batch": 16,
  "lr": 0.0003,
  "weight_decay": 0.01,
  "stem": 1,
  "width": 16,
  "schedule": "cosine",
  "warmup": 3,
  "grad_clip": 1.0,
  "min_epochs": 30,
  "threads": 2,
  "manifest": "aa615b2ceddd19813552f9c603ddad1849d70e6260a986db8c78795f1305fef3",
  "code": "f6ab3fce98c34d6a32839d19cb6f500462af136721a49a58ddff897f1a1a8d56",
  "device": "cuda",
  "python": "3.12.10",
  "torch": "2.2.2+cu121",
  "numpy": "1.26.4",
  "opencv": "4.11.0"
}
```

The U-Net has 487713 parameters and uses 256×256 letterboxing. Main training uses
AdamW, batch16, max150epochs, min30, patience30, cosine/warmup3 and no AMP.
Environment and package versions: [training_environment.json](../protocol/training_environment.json).

## Selection and failures

Selection seeds0/1/2; final seeds0/1/2/3/4. Nine configurations give27 grid runs and8 additional
final runs,35 unique models. Select by three-seed mean best validation Dice, using stable
candidate order for ties. All-background/collapsed runs participate with their actual score,
including zero; no scientific-failure seed is replaced. Histories and final records remain in runs/.

Test inference occurs only after the immutable selection lock and its SHA256 sidecar.
The exact main training model source is ../protocol/main_model.py; the other three registered
training source files are shared and unchanged. No new training is performed by the saved-result audit.
