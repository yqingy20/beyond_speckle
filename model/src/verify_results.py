"""Independently verify result keys, prediction pixels, overlap metrics and checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from src.data.audit import file_sha256, read_csv


def verify(output, replay=False):
    manifest = {r["image_id"]:r for r in read_csv("data/manifest.csv")}
    selection = json.loads((output/"selection.json").read_text())
    rows = read_csv(output/"eval/per_image_metrics.csv")
    expected = set()
    lookup = {}
    for run in selection["selected"]:
        cfg = run["config"]
        path = output/"runs"/run["run_id"]/"best.pt"
        assert file_sha256(path)==run["checkpoint_sha256"], path
        assert file_sha256("data/manifest.csv")==cfg["manifest"]
        keys = [(i, r["split"], cfg["arm"], cfg["seed"]) for i,r in manifest.items() if r["split"] in ("val","test")]
        assert not expected.intersection(keys)
        expected.update(keys)
        lookup[(cfg["arm"],cfg["seed"])] = run
    assert set(lookup)=={(arm,s) for arm,_ in lookup for s in (0,1,2)}
    assert len(rows)==len(expected)
    mask_cache = {}
    for r in rows:
        ident, split, arm, seed = r["image_id"], r["split"], r["arm"], int(r["seed"])
        expected.remove((ident,split,arm,seed))
        meta = manifest[ident]
        assert all(meta[k]==r[k] for k in ("split","group_id","class_label"))
        assert r["run_id"]==lookup[(arm,seed)]["run_id"]
        if ident not in mask_cache:
            mask_cache[ident]=cv2.imread(meta["mask_path"],cv2.IMREAD_GRAYSCALE)>0
        truth=mask_cache[ident]
        mask=cv2.imread(r["pred_path"],cv2.IMREAD_UNCHANGED)
        assert mask is not None and mask.dtype==np.uint8 and mask.shape==truth.shape
        assert np.logical_or(mask==0,mask==255).all()
        pred = mask.astype(bool)
        tp, fp, fn = [np.count_nonzero(m) for m in (pred & truth, pred & ~truth, ~pred & truth)]
        fractions = [(2*tp,2*tp+fp+fn),(tp,tp+fp+fn),(tp,tp+fp),(tp,tp+fn)]
        for key,(a,b) in zip(("dice","iou","precision","recall"),fractions):
            assert abs(float(r[key])-a/max(1,b))<1e-10, (r["pred_path"],key)
    assert not expected
    if replay:
        import torch
        from src.model import UNet
        from src.data.dataset import Lesions, restore
        # Compare soft-boundary differences with a tolerance across hardware/batch shapes.
        torch.set_num_threads(2)
        for run in selection["selected"]:
            cfg=run["config"]
            r=next(row for row in rows if row["run_id"]==run["run_id"] and row["split"]=="test")
            data=Lesions([manifest[r["image_id"]]],cfg["arm"],cfg["kernel"],cfg["clip"],cfg["seed"])
            model=UNet(learned_input=cfg["arm"]=="E4").eval()
            model.load_state_dict(torch.load(output/"runs"/run["run_id"]/"best.pt",map_location="cpu",weights_only=True))
            with torch.no_grad():
                p=model(data[0][0].unsqueeze(0)).sigmoid().numpy()[0,0]
            geom,truth=data.native[0]
            recomputed=restore(p,geom,truth.shape)
            saved=cv2.imread(r["pred_path"],cv2.IMREAD_GRAYSCALE)>0
            assert np.mean(recomputed!=saved)<.0001, run["run_id"]
    record = dict(rows=len(rows), png_metrics_verified=len(rows), validation_images=sum(r["split"]=="val" for r in manifest.values()),
                  test_images=sum(r["split"]=="test" for r in manifest.values()), selected_checkpoints=len(lookup),
                  checkpoint_replays=len(lookup) if replay else 0)
    record["config_sha256"] = {
        run["run_id"]: hashlib.sha256(json.dumps(run["config"], sort_keys=True,
                                                 separators=(",", ":")).encode()).hexdigest()
        for run in selection["candidates"] + selection["selected"]
    }
    print(json.dumps(record,indent=2))
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    verify(args.output,args.replay)
