"""Render three actual mask predictions and the label, using the same LVOS frames."""
import argparse
from pathlib import Path
import sys

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
import torch

from kaggle_worker import add_memory_filter, run
from lvos_recovery import ROOT, frame_path, labeled_mask


SEQUENCE = "0tCWPOrc"
INDICES = list(range(1, 100, 5))
OUT = Path(".jobs/model-preview")


@torch.inference_mode()
def predict_sam2(source, first_mask):
    add_memory_filter(source, "sam2/modeling/sam2_base.py")
    sys.path.insert(0, str(source.resolve()))
    from sam2.build_sam import build_sam2_video_predictor

    torch.set_num_threads(4)
    model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
        ".jobs/sam2.1_hiera_tiny.pt", device="cpu",
        hydra_overrides_extra=["model.image_size=384", "++model.fill_hole_area=0"])

    def cpu_memory(entries):
        for _, entry in entries:
            if entry is not None:
                entry["maskmem_features"] = entry["maskmem_features"].float()
        return entries

    model.fieldtrack_memory_filter = cpu_memory
    images = (ROOT / frame_path(SEQUENCE, 1, False)).parent
    if sorted(p.name for p in images.glob("*.jpg")) != [
        frame_path(SEQUENCE, i, False).name for i in INDICES
    ]:
        raise ValueError("The preview must use the exact same 20 frames as the saved predictions.")
    state = model.init_state(str(images), offload_video_to_cpu=True, offload_state_to_cpu=True)
    y, x = np.where(first_mask)
    first_box = np.array([x.min(), y.min(), x.max()+1, y.max()+1], dtype=np.float32)
    model.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=first_box)
    masks = []
    for index, _, mask in model.propagate_in_video(state):
        assert index == len(masks)
        masks.append(mask[0, 0].gt(0).numpy())
    return np.stack(masks)


def draw_label(image, text, point, size, color=(241, 244, 247), weight=1):
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def render(reference, predictions):
    width, height = 608, 342
    canvas_size = (1264, 860)
    intermediate = OUT / "comparison-intermediate.mp4"
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), 3, canvas_size)
    if not writer.isOpened():
        raise RuntimeError("Could not open the preview video writer")
    try:
        for number, i in enumerate(INDICES):
            source = cv2.imread(str(ROOT / frame_path(SEQUENCE, i, False)))
            if source is None:
                raise FileNotFoundError(i)
            frame = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
            canvas = np.full((canvas_size[1], canvas_size[0], 3), (31, 24, 19), dtype=np.uint8)
            draw_label(canvas, "Same video, three ways to track the target", (16, 38), .89, weight=2)
            draw_label(canvas, f"Frame {number+1:02d} / {len(INDICES)}", (1088, 36), .52)
            truth = reference[number]
            panels = [("Correct outline", reference, (123, 228, 113)),
                      ("SAM 2.1", predictions["sam2"], (245, 183, 88)),
                      ("SAMURAI", predictions["original"], (245, 183, 88)),
                      ("Our model: cosine pruning", predictions["cosine"], (60, 216, 255))]
            for panel, (title, masks, color) in enumerate(panels):
                left, top = 16 + (panel % 2) * (width + 16), 55 + (panel // 2) * 388
                mask = masks[number]
                scaled = cv2.resize(mask.astype(np.uint8), (width,height), interpolation=cv2.INTER_NEAREST)
                highlighted = frame.copy()
                highlighted[scaled > 0] = .55*frame[scaled > 0] + .45*np.array(color)
                contours, _ = cv2.findContours(scaled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(highlighted, contours, -1, color, 2)
                canvas[top:top+36, left:left+width] = (55, 45, 38)
                draw_label(canvas, title, (left+10,top+25), .64, color, 2)
                if panel:
                    union = (mask | truth).sum()
                    score = (mask & truth).sum()/union if union else 1
                    draw_label(canvas, f"Match: {score:.0%}", (left+width-134,top+25), .56)
                canvas[top+36:top+36+height,left:left+width] = highlighted
            writer.write(canvas)
            if number == 12:
                cv2.imwrite(str(OUT / "model-comparison-preview.jpg"), canvas)
    finally:
        writer.release()
    run(get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", intermediate,
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT / "model-comparison.mp4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("official_sam2", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reference = np.stack([labeled_mask(SEQUENCE, index) == 1 for index in INDICES])
    predictions = {}
    for method in ("original", "cosine"):
        with np.load(Path(".jobs/cpu-pilot") / f"LVOS-False-{method}.npz") as result:
            predictions[method] = result["masks"]
    predictions["sam2"] = predict_sam2(args.official_sam2, reference[0])
    assert all(masks.shape == reference.shape for masks in predictions.values())
    render(reference, predictions)


if __name__ == "__main__":
    main()
