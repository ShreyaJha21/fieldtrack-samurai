from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from app import load_legacy_credentials

root = Path(".jobs/data/pilot")
load_legacy_credentials(Path(sys.argv[1]))
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()


def fetch(name):
    file = root / name
    if not file.is_file() or not file.stat().st_size:
        api.dataset_download_file("namisanajahraisa/davis-2017-trainval-480p", name,
                                  path=str(root), quiet=True)
    if not file.is_file():
        raise FileNotFoundError(name)
    return file


files = []
for split in ("train", "val"):
    names = fetch(f"DAVIS/ImageSets/2017/{split}.txt").read_text().split()
    for name in sorted(names)[:8 if split == "train" else 1]:
        for index in ((0, 5, 10) if split == "train" else range(20)):
            for folder, ext in (("Annotations","png"), ("JPEGImages","jpg")):
                files.append(f"DAVIS/{folder}/480p/{name}/{index:05d}.{ext}")
with ThreadPoolExecutor(4) as pool:
    for path in pool.map(fetch, files):
        print(path, flush=True)
