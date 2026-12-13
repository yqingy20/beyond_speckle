"""Train-only wiring check on the ten designated images; exercises geometry and learning."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from src.data.audit import read_csv
from src.data.dataset import Lesions, restore
from src.model import UNet, objective
from src.experiment import evaluate, scores

def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    ids = {r["image_id"] for r in read_csv("data/metadata/smoke_train.csv")}
    rows = [r for r in read_csv("data/manifest.csv") if r["image_id"] in ids and r["split"]=="train"]
    assert len(rows)==10
    data = Lesions(rows, "E0", 3, 2., 0)
    roundtrips = [scores(restore(m.astype(np.float32)/255, g, t.shape),t)["dice"]
                  for (_,m),(g,t) in zip(data.items,data.native)]
    net = UNet()
    x, y = next(iter(torch.utils.data.DataLoader(data,batch_size=10)))
    opt = torch.optim.AdamW(net.parameters(), lr=.004)
    def mean_dice():
        return float(np.mean([r["dice"] for r in evaluate(net,data,"cpu",10)]))
    before = mean_dice()
    for _ in range(160):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x),y)
        loss.backward()
        opt.step()
    after = mean_dice()
    summary = dict(n=len(data), initial_dice=before, final_dice=after, steps=160,
                   min_roundtrip_dice=min(roundtrips))
    print(summary,flush=True)
    if after < .70 or after-before < .25 or min(roundtrips)<.9:
        raise RuntimeError("Inspect input, alignment or optimization before training")
    Path("results").mkdir(exist_ok=True)
    Path("results/integration.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
