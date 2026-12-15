"""Find LVOS visibility dips for visual review before evaluating any models."""
import json
import numpy as np
from PIL import Image

from lvos_recovery import OUTPUT, ROOT, labeled_mask


def scan():
    original_clips = {clip["sequence"] for clip in json.loads((OUTPUT / "clips.json").read_text())}
    excluded = original_clips | {"ScFTYisJ"}  # Elephant footage was excluded from evaluation.
    candidates = []
    for folder in sorted((ROOT / "valid/valid/Annotations").iterdir()):
        sequence = folder.name
        if sequence in excluded:
            continue
        files = sorted(folder.glob("*.png"))
        files = [file for i, file in enumerate(files) if int(file.stem) == 1 + 5*i]
        if len(files) < 92:
            continue
        counts = []
        for file in files:
            with Image.open(file) as image:
                counts.append(np.bincount(np.asarray(image).ravel(), minlength=256))
        counts = np.asarray(counts)
        for target in np.flatnonzero(counts[:, 1:255].max(axis=0) > 1000) + 1:
            area = counts[:, target]
            best = None
            for gone in range(15, len(area)-17):
                before = np.median(area[gone-8:gone])
                if before < 1000 or area[gone] > .28 * before:
                    continue
                if area[gone-1] < .28 * before:
                    continue
                back = next((pos for pos in range(gone+3, min(gone+50, len(area)-13))
                             if np.all(area[pos:pos+5] >= .48 * before)), None)
                if back is None or np.median(area[gone:back]) > .30 * before:
                    continue
                if not np.all(area[back:back+10] > 0):
                    continue
                start = max(0, gone-62)
                end = max(start+88, back+20)
                if end > len(area):
                    continue
                initial = next((pos for pos in range(start, gone-14)
                                if area[pos] >= .40 * before), None)
                if initial is None or end - initial < 70:
                    continue
                borders = []
                for pos in (gone-1, back):
                    mask = labeled_mask(sequence, int(files[pos].stem)) == target
                    y, x = np.where(mask)
                    height, width = mask.shape
                    borders.append(min(x.min()/width, (width-1-x.max())/width,
                                       y.min()/height, (height-1-y.max())/height))
                if min(borders) < .008:
                    continue
                score = float((1 - np.median(area[gone:back])/before)
                              * min(30, back-gone) * min(.12, sum(borders)))
                clip = dict(sequence=sequence, target=int(target), start=int(files[initial].stem),
                            gone=int(files[gone].stem), back=int(files[back].stem),
                            frames=end-initial, gap=back-gone, partial=bool(area[gone:back].any()))
                if best is None or score > best[0]:
                    best = score, clip
            if best is not None:
                candidates.append(best)
        print(f"Screened {sequence} ({len(files)} frames)", flush=True)
    selected = []
    seen = set()
    for score, clip in sorted(candidates, key=lambda row: -row[0]):
        if clip["sequence"] not in seen:
            selected.append(clip)
            seen.add(clip["sequence"])
        if len(selected) == 14:
            break
    output = OUTPUT / "additional-candidates.json"
    output.write_text(json.dumps(selected, indent=2))
    print(output, len(selected))


if __name__ == "__main__":
    scan()
