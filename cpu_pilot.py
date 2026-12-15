"""Local, box-prompted SAMURAI decoder pilot. No cloud execution."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from kaggle_worker import REVISION, AdaptiveMemoryFilter, SpatialMemoryFilter, add_memory_filter

repo = Path(".local-models") / ("samurai-" + REVISION)
add_memory_filter(repo)
sys.path.insert(0, str(repo.resolve() / "sam2"))
from sam2.build_sam import build_sam2_video_predictor

out = Path(".jobs/cpu-pilot")
out.mkdir(exist_ok=True)
size = 384
DEFAULT_CPU_THREADS = 8
torch.manual_seed(42)


def build(cpu_threads=DEFAULT_CPU_THREADS):
    torch.set_num_threads(cpu_threads)
    return build_sam2_video_predictor("configs/samurai/sam2.1_hiera_t.yaml",
        ".jobs/sam2.1_hiera_tiny.pt", device="cpu",
        hydra_overrides_extra=[f"model.image_size={size}", "++model.fill_hole_area=0"])


def samples(train):
    davis = Path(".jobs/data/pilot/DAVIS")
    split = "train" if train else "val"
    names = sorted((davis / f"ImageSets/2017/{split}.txt").read_text().split())
    for name in names[:8 if train else 1]:
        yield "DAVIS", name, davis/"JPEGImages/480p"/name, davis/"Annotations/480p"/name
    split = "train" if train else "valid"
    root = Path(".jobs/data/lvos") / split / split
    for folder in sorted((root/"JPEGImages").iterdir()):
        yield "LVOS", folder.name, folder, root/"Annotations"/folder.name


def label(file):
    with Image.open(file) as image:
        return np.array(image)


def box(mask):
    y, x = np.where(mask)
    return np.array([x.min(), y.min(), x.max()+1, y.max()+1], dtype=np.float32)


def train_decoder():
    net = build(cpu_threads=4).requires_grad_(False)
    decoder = net.sam_mask_decoder
    decoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-5)
    print("Trainable", sum(p.numel() for p in net.parameters() if p.requires_grad),
          "total", sum(p.numel() for p in net.parameters()))
    rows = []
    for dataset, name, images, masks in samples(True):
        pairs = sorted(images.glob("*.jpg"))
        assert len(pairs) == 3, name
        for file in pairs:
            truth = label(masks / (file.stem+".png"))
            ids = np.unique(truth)
            ids = ids[(ids > 0) & (ids < 255)]
            if not len(ids):
                continue
            mask = truth == ids[0]
            h, w = mask.shape
            rect = box(mask) * np.array([size/w, size/h]*2)
            with torch.no_grad():
                rgb = np.array(Image.open(file).convert("RGB").resize((size, size)))
                x = torch.from_numpy(rgb).float()/255
                x = (x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
                feats = net.forward_image(x.permute(2,0,1)[None])["backbone_fpn"]
                low = feats[-1] + net.no_mem_embed.reshape(1,-1,1,1)
                sparse, dense = net.sam_prompt_encoder(
                    points=(torch.tensor(rect).float().reshape(1,2,2), torch.tensor([[2,3]])),
                    boxes=None, masks=None)
                target = F.interpolate(torch.from_numpy(mask).float()[None,None], (size//4,)*2,
                                       mode="nearest")
            rows.append((dataset, name, file.stem, low, feats[:-1], sparse, dense, target))
        print("Encoded", dataset, name, len(rows))
    assert {row[0] for row in rows} == {"DAVIS", "LVOS"}
    rng = random.Random(42)
    losses = []
    decoder.train()
    for epoch in range(2):
        rng.shuffle(rows)
        values = []
        for dataset, name, frame, low, high, sparse, dense, y in rows:
            logits, _, _, _ = decoder(image_embeddings=low, image_pe=net.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                multimask_output=False, repeat_image=False, high_res_features=high)
            prob = logits.sigmoid()
            loss = F.binary_cross_entropy_with_logits(logits,y) + 1-(2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.)
            optimizer.step()
            values.append(loss.item())
        losses.append(float(np.mean(values)))
        print("Epoch", epoch+1, losses[-1])
    torch.save(decoder.state_dict(), out/"decoder.pt")
    (out/"training.json").write_text(json.dumps(dict(losses=losses, samples=[r[:3] for r in rows]),indent=2))


def metrics(pred, target):
    import cv2
    union = (pred | target).sum()
    j = float((pred & target).sum()/union) if union else 1.
    radius = int(np.ceil(.008*np.hypot(*pred.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    def edge(mask):
        m = mask.astype(np.uint8)
        return m - cv2.erode(m, np.ones((3,3), np.uint8))
    a, b = edge(pred), edge(target)
    if not a.any() or not b.any():
        return j, float(a.any() == b.any())
    p = (a & cv2.dilate(b,kernel)).sum()/a.sum()
    r = (b & cv2.dilate(a,kernel)).sum()/b.sum()
    return j, float(2*p*r/(p+r)) if p+r else 0.


@torch.inference_mode()
def evaluate():
    results = []
    for dataset, name, images, masks in samples(False):
        frames = sorted(images.glob("*.jpg"))
        assert len(frames) == 20
        labels = [label(masks/(f.stem+".png")) for f in frames]
        target = int(min(i for i in np.unique(labels[0]) if 0 < i < 255))
        truth = [x == target for x in labels]
        for tuned in (False, True):
            for method, factory in [("original", None), ("cosine", SpatialMemoryFilter),
                                    ("adaptive", AdaptiveMemoryFilter)]:
                net = build(cpu_threads=4)
                if tuned:
                    net.sam_mask_decoder.load_state_dict(torch.load(out/"decoder.pt", map_location="cpu",
                                                                   weights_only=True))
                policy = factory() if factory else None
                def cpu_memory(entries):
                    selected = policy(entries) if policy else entries
                    # The upstream predictor stores bfloat16 even on a float32 CPU.
                    for _, item in selected:
                        if item is not None:
                            item["maskmem_features"] = item["maskmem_features"].float()
                    return selected
                net.fieldtrack_memory_filter = cpu_memory
                state = net.init_state(str(images), offload_video_to_cpu=True, offload_state_to_cpu=True)
                net.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box(truth[0]))
                predictions = []
                start = time.perf_counter()
                for index, _, logits in net.propagate_in_video(state):
                    assert index == len(predictions)
                    predictions.append(logits[0,0].gt(0).numpy())
                seconds = time.perf_counter()-start
                assert len(predictions) == len(truth)
                scores = [metrics(p,t) for p,t in zip(predictions[1:],truth[1:])]
                j, f = np.mean(scores,axis=0)
                row = dict(dataset=dataset, sequence=name, target=target, tuned=tuned, method=method,
                           J=float(j), F=float(f), JF=float((j+f)/2), fps=len(frames)/seconds,
                           candidates=policy.candidates if policy else None,
                           retained=policy.retained if policy else None,
                           histogram=getattr(policy,"histogram",None), per_frame=scores)
                print({k:v for k,v in row.items() if k!="per_frame"})
                results.append(row)
                np.savez_compressed(out/f"{dataset}-{tuned}-{method}.npz", masks=predictions)
                (out/"results.json").write_text(json.dumps(results,indent=2))
                del net, state


def summarize():
    rows = json.loads((out/"results.json").read_text())
    assert len(rows) == 12
    for row in rows:
        j, f = np.mean(row["per_frame"], axis=0)
        assert len(row["per_frame"]) == 19 and np.isclose(row["JF"], (j+f)/2)
        assert 0 <= row["JF"] <= 1
    for tuned in (False, True):
        for method in ("original", "cosine", "adaptive"):
            group = [row for row in rows if row["method"] == method and row["tuned"] == tuned]
            assert {r["dataset"] for r in group} == {"DAVIS", "LVOS"} and len(group)==2
            averages = [100*np.mean([r[key] for r in group]) for key in ("J","F","JF")]
            fps = 2/sum(1/r["fps"] for r in group)
            skipped = 0 if method=="original" else 100*(1-sum(r["retained"] for r in group)/
                                                     sum(r["candidates"] for r in group))
            print("tuned" if tuned else "stock", method, *(round(float(v),3)
                  for v in [*averages, fps, skipped]))


if __name__ == "__main__":
    if "train" in sys.argv:
        train_decoder()
    if "evaluate" in sys.argv:
        evaluate()
    if "summary" in sys.argv:
        summarize()
