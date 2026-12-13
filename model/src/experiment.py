"""Train validation-only candidates, freeze a selection, then score held-out images."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data.audit import file_sha256, read_csv
from src.data.dataset import Lesions, restore
from src.model import UNet, objective


def save_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def scores(pred, truth):
    tp = np.count_nonzero(pred & truth)
    area, target = pred.sum(), truth.sum()
    return dict(dice=2*tp/max(1, area+target), iou=tp/max(1, area+target-tp),
                precision=tp/max(1, area), recall=tp/max(1, target))


@torch.inference_mode()
def evaluate(net, dataset, device, batch_size, prediction_dir=None):
    net.eval()
    result = []
    for images, _ in DataLoader(dataset, batch_size=batch_size):
        probability = net(images.to(device)).sigmoid().cpu().numpy()[:, 0]
        for p in probability:
            i = len(result)
            geom, truth = dataset.native[i]
            pred = restore(p, geom, truth.shape)
            record = scores(pred, truth)
            if prediction_dir:
                prediction_dir.mkdir(parents=True, exist_ok=True)
                path = prediction_dir / (dataset.rows[i]["image_id"] + ".png")
                if not cv2.imwrite(str(path), pred.astype(np.uint8)*255):
                    raise IOError(path)
                record["pred_path"] = path.as_posix()
            result.append(record)
    return result


def fit(rows, config, folder, device):
    """A completion record is committed last. An interrupted candidate restarts from its seed."""
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        saved = json.loads(done.read_text())
        if (saved["config"] != config or saved["checkpoint_sha256"] != file_sha256(folder/"best.pt")):
            raise ValueError(f"Stale or altered run in {folder}; choose a fresh output directory")
        return saved
    seed = config["seed"]
    torch.manual_seed(seed)
    net = UNet(learned_input=config["arm"] == "E4").to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=.01)
    kwargs = [config[k] for k in ("arm", "kernel", "clip", "seed")]
    train = Lesions([r for r in rows if r["split"] == "train"], *kwargs, training=True)
    val = Lesions([r for r in rows if r["split"] == "val"], *kwargs)
    loader = DataLoader(train, batch_size=config["batch"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, config["epochs"]+1):
        start = time.monotonic()
        train.epoch = epoch
        net.train()
        loss_sum = 0.
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(x)
        metrics = evaluate(net, val, device, config["batch"])
        score = float(np.mean([m["dice"] for m in metrics]))
        history.append(dict(epoch=epoch, loss=loss_sum/len(train), val_dice=score,
                            seconds=time.monotonic()-start))
        write_table(folder/"history.csv", history)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(net.state_dict(), folder/"best.tmp")
            (folder/"best.tmp").replace(folder/"best.pt")
        print(f"{folder.name} {epoch:2d} val={score:.4f} {history[-1]['seconds']:.1f}s", flush=True)
        if epoch - best_epoch >= config["patience"]:
            break
    record = dict(config=config, best_val=best, best_epoch=best_epoch, run_id=folder.name,
                  checkpoint_sha256=file_sha256(folder/"best.pt"))
    save_json(done, record)
    return record


def study(args):
    root = Path(args.output)
    if root.is_absolute():
        raise ValueError("Use a project-relative output path for portable prediction paths")
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    rows = read_csv(Path("data/manifest.csv"))
    code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in [
        Path(__file__), Path("src/model.py"), Path("src/data/dataset.py"), Path("src/data/preprocess.py")
    ])).hexdigest()
    base = dict(epochs=args.epochs, patience=args.patience, batch=args.batch, lr=.003,
                manifest=file_sha256("data/manifest.csv"), code=code_hash, device=device,
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                opencv=cv2.__version__, threads=args.threads)
    arms = ["E0","E1","E2","E3"] + (["E4"] if args.learned else [])
    selected, candidates = {}, []
    for arm in arms:
        kernels = [3,5] if args.grid and arm in ("E1","E3") else [3]
        clips = [2.,3.] if args.grid and arm in ("E2","E3") else [2.]
        options = []
        for k, c in itertools.product(kernels, clips):
            config = dict(base, arm=arm, kernel=k, clip=c, seed=0)
            folder = root/"runs"/f"{arm}_k{k}_c{c:g}_s0"
            options.append(fit(rows, config, folder, device))
        candidates.extend(options)
        selected[arm] = max(options, key=lambda r:r["best_val"])
    locked = []
    for arm, winner in selected.items():
        for seed in (0,1,2):
            config = dict(winner["config"], seed=seed)
            folder = root/"runs"/winner["run_id"].replace("_s0", f"_s{seed}")
            locked.append(fit(rows, config, folder, device))
    save_json(root/"selection.json", dict(candidates=candidates, selected=locked))
    results = []
    for record in locked:
        cfg = record["config"]
        net = UNet(learned_input=cfg["arm"]=="E4").to(device)
        net.load_state_dict(torch.load(root/"runs"/record["run_id"]/"best.pt", map_location=device, weights_only=True))
        for split in ("val", "test"):
            subset = [r for r in rows if r["split"]==split]
            dataset = Lesions(subset, *[cfg[key] for key in ("arm","kernel","clip","seed")])
            path = root/"eval"/"predictions"/record["run_id"]/split
            for row, metric in zip(subset, evaluate(net,dataset,device,args.batch,path)):
                item = {key:row[key] for key in ("image_id","group_id","class_label","split")}
                results.append(dict(item, arm=cfg["arm"], seed=cfg["seed"], run_id=record["run_id"], **metric))
    write_table(root/"eval"/"per_image_metrics.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", choices=["auto","cpu","cuda","mps"], default="auto")
    parser.add_argument("--grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learned", action="store_true", help="Include exploratory E4")
    args = parser.parse_args()
    if min(args.epochs,args.patience,args.batch,args.threads) < 1:
        parser.error("All budgets and batch sizes must be positive")
    study(args)
