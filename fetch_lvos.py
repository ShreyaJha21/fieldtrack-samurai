"""Fetch only selected annotated pairs for the CPU pilot."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from app import load_legacy_credentials

root = Path(".jobs/data/lvos")
load_legacy_credentials(Path(sys.argv[1]))
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()


def fetch(name):
    file = root / name
    if not file.is_file() or not file.stat().st_size:
        api.dataset_download_file("lingyihong/longterm-vos", name, path=str(root), quiet=True)
    if not file.is_file():
        raise FileNotFoundError(name)
    return file


files = []
for split in ("train", "valid"):
    meta = json.loads(fetch(f"meta_jsons/{split}_meta.json").read_text())
    names = [name for name, data in meta["videos"].items()
             if any(int(obj["frame_range"]["start"]) == 1 for obj in data["objects"].values())]
    for name in names[:8 if split == "train" else 1]:
        for index in (range(1, 62, 30) if split == "train" else range(1, 101, 5)):
            for folder, ext in (("Annotations","png"), ("JPEGImages","jpg")):
                files.append(f"{split}/{split}/{folder}/{name}/{index:08d}.{ext}")
with ThreadPoolExecutor(4) as pool:
    for path in pool.map(fetch, files):
        print(path, flush=True)
