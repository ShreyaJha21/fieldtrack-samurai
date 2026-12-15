"""Kaggle script submitted by the FieldTrack backend."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


WORKING = Path("/kaggle/working")
CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
)
REPOSITORY = "https://github.com/yangchris11/samurai.git"
REVISION = "76ba195984892b0d1e3db5d9c9f90bb62175680a"
MEMORY_LOOP = "            for t_pos, prev in t_pos_and_prevs:\n"


def run(*args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def install(work, use_text):
    repository = work / "samurai"
    run("git", "clone", "--quiet", REPOSITORY, repository)
    run("git", "-C", repository, "checkout", "--quiet", "--detach", REVISION)
    packages = ["eva-decord>=0.6.1", "loguru", "scipy"]
    if use_text:
        packages.append("transformers==4.55.4")
    run(sys.executable, "-m", "pip", "install", "--quiet", "--no-build-isolation",
        "-e", repository / "sam2", *packages, env={**os.environ, "SAM2_BUILD_CUDA": "0"})
    sys.path.insert(0, str(repository / "sam2"))
    return repository


def add_memory_filter(repository, source_path="sam2/sam2/modeling/sam2_base.py"):
    path = repository / source_path
    source = path.read_text(encoding="utf-8")
    hook = (
        '            memory_filter = getattr(self, "fieldtrack_memory_filter", None)\n'
        '            if memory_filter is not None:\n'
        '                t_pos_and_prevs = memory_filter(t_pos_and_prevs)\n'
    )
    if hook + MEMORY_LOOP in source:
        return
    if source.count(MEMORY_LOOP) != 1:
        raise RuntimeError("The SAMURAI revision has an unexpected memory loop.")
    path.write_text(source.replace(MEMORY_LOOP, hook + MEMORY_LOOP, 1), encoding="utf-8")


class SpatialMemoryFilter:
    """Compare recent SAMURAI spatial memories by cosine similarity."""

    def __init__(self, threshold=0.95, minimum=2):
        self.threshold = threshold
        self.minimum = minimum
        self.candidates = 0
        self.retained = 0

    def __call__(self, entries):
        import torch
        import torch.nn.functional as functional

        spatial = [(position, item) for position, item in reversed(entries) if position and item is not None]
        self.candidates += len(spatial)
        if len(spatial) <= self.minimum:
            self.retained += len(spatial)
            return entries
        pooled = []
        for _, item in spatial:
            if "_fieldtrack_descriptor" not in item:
                features = item["maskmem_features"]
                item["_fieldtrack_descriptor"] = features.mean(dim=(-2, -1), dtype=torch.float32).flatten()
            pooled.append(item["_fieldtrack_descriptor"])
        normalized = functional.normalize(torch.stack(pooled), dim=1)
        similarities = (normalized @ normalized.T).tolist()
        kept = [0]
        for index in range(1, len(spatial)):
            if all(similarities[index][previous] < self.threshold for previous in kept):
                kept.append(index)
        for index in range(len(spatial)):
            if len(kept) >= self.minimum:
                break
            if index not in kept:
                kept.append(index)
        self.retained += len(kept)
        positions = {spatial[index][0] for index in kept}
        return [(position, item) for position, item in entries if not position or position in positions]


class AdaptiveMemoryFilter:
    """Rank SAMURAI's eligible spatial memories, preserving temporal slots."""

    def __init__(self):
        self.candidates = self.retained = 0
        self.histogram = {}

    @staticmethod
    def describe(item):
        import torch
        import torch.nn.functional as F

        if "_adaptive" not in item:
            features = item["maskmem_features"].float()
            # Equal weight for each spatial scale, independent of cell count.
            levels = [F.normalize(F.adaptive_avg_pool2d(features, size).flatten(), dim=0)
                      for size in (1, 2, 4)]
            descriptor = F.normalize(torch.cat(levels), dim=0)
            quality = item["best_iou_score"].item()
            motion = item.get("kf_score")
            presence = item["object_score_logits"].float().sigmoid().item()
            item["_adaptive"] = (descriptor, max(0., min(1., quality)),
                                 .5 if motion is None else max(0., min(1., motion.item())),
                                 presence)
        return item["_adaptive"]

    @staticmethod
    def select(scores, similarities):
        quality, motion, presence = scores[0]
        # The newest observation signals difficulty even when it is unreliable.
        budget = (6 if presence < .5 or quality < .5 else
                  4 if motion < .5 or quality < .75 else
                  3 if motion < .8 or quality < .9 else 2)
        reliable = [i for i, (q, _, p) in enumerate(scores) if q >= .5 and p >= .5]
        available = reliable or list(range(len(scores)))
        kept = []
        while available and len(kept) < budget:
            def importance(i):
                q, m, p = scores[i]
                diversity = 1 - max((max(0., similarities[i][j]) for j in kept), default=0.)
                recency = 1 - i / max(1, len(scores) - 1)
                return .30 * diversity + .25 * q + .20 * m + .15 * p + .10 * recency
            best = max(available, key=importance)
            kept.append(best)
            available.remove(best)
        return kept

    def __call__(self, entries):
        spatial = [(pos, item) for pos, item in reversed(entries) if pos and item is not None]
        if not spatial:
            return entries
        import torch
        data = [self.describe(item) for _, item in spatial]
        vectors = torch.stack([row[0] for row in data])
        indices = self.select([row[1:] for row in data], (vectors @ vectors.T).tolist())
        positions = {spatial[i][0] for i in indices}
        self.candidates += len(spatial)
        self.retained += len(indices)
        self.histogram[len(indices)] = self.histogram.get(len(indices), 0) + 1
        return [(pos, item) for pos, item in entries if not pos or pos in positions]


class TargetError(Exception):
    pass


def select_target(frame, settings, detect=None):
    import cv2
    import numpy as np
    import torch

    height, width = frame.shape[:2]
    if settings["mode"] == "box":
        coordinates = np.array(settings["box"]) * [width, height, width, height]
    elif detect is not None:
        coordinates = detect(frame, settings["prompt"])
    else:
        from PIL import Image
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        model_id = "google/owlv2-base-patch16-ensemble"
        processor = Owlv2Processor.from_pretrained(model_id)
        detector = Owlv2ForObjectDetection.from_pretrained(model_id).eval().to("cuda")
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(text=[[settings["prompt"]]], images=image, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            detections = processor.post_process_grounded_object_detection(
                outputs=detector(**inputs), target_sizes=[(height, width)], threshold=0.15,
            )[0]
        if not len(detections["scores"]):
            raise TargetError("No matching object was found in the first frame. Try a simpler description or draw a box.")
        index = int(detections["scores"].argmax())
        coordinates = detections["boxes"][index].cpu().numpy()
        del detector, inputs, detections
        gc.collect()
        torch.cuda.empty_cache()
    coordinates = np.clip(coordinates, 0, [width, height, width, height]).astype(np.float32)
    if coordinates[2] - coordinates[0] < 2 or coordinates[3] - coordinates[1] < 2:
        raise TargetError("The target box is too small. Draw a larger box in the first frame.")
    return coordinates


def load_predictor(checkpoint):
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        "configs/samurai/sam2.1_hiera_t.yaml", str(checkpoint), device="cuda:0",
        hydra_overrides_extra=["model.image_size=640", "++model.fill_hole_area=0"],
    )


def worker_log(message):
    print(message, flush=True)


def process(work, inputs, settings, *, predictor=None, detect=None, ffmpeg="ffmpeg",
            output=None, log=worker_log, use_jpegs=False, observe_mask=None, recover_target=None):
    worker_started = time.perf_counter()
    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected tracking worker.")
    torch.cuda.reset_peak_memory_stats()
    log(f"GPU ready: {torch.cuda.get_device_name(0)}")
    log("Preparing the source video.")
    source = work / "source.mp4"
    run(ffmpeg, "-loglevel", "error", "-y", "-i", inputs / "source.mp4",
        "-t", str(settings["max_seconds"]), "-map", "0:v:0", "-an",
        "-vf", "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,fps=24",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", source)
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        valid, frame = capture.read()
        if not valid:
            raise TargetError("The video could not be decoded. Export it as H.264 MP4 and try again.")
        if predictor is None:
            log("Installing the SAMURAI runtime.")
            repository = install(work, settings["mode"] == "text")
            if settings["prune"]:
                add_memory_filter(repository)
        log("Selecting the target in the first frame.")
        box = select_target(frame, settings, detect)
        if predictor is None:
            checkpoint = work / "sam2.1_hiera_tiny.pt"
            log("Loading the SAM 2.1 Hiera Tiny checkpoint.")
            run("curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                "--output", checkpoint, CHECKPOINT_URL)
            predictor = load_predictor(checkpoint)
        method = settings.get("method", "cosine") if settings["prune"] else "original"
        memory_filter = {"adaptive": AdaptiveMemoryFilter, "cosine": SpatialMemoryFilter,
                         "original": lambda: None}[method]()
        predictor.fieldtrack_memory_filter = memory_filter
        frame_source = source
        if use_jpegs:
            frame_source = work / "frames"
            frame_source.mkdir()
            run(ffmpeg, "-loglevel", "error", "-y", "-i", source, "-q:v", "2",
                frame_source / "%06d.jpg")
        height, width = frame.shape[:2]
        raw_output = work / "annotated.mp4"
        writer = cv2.VideoWriter(str(raw_output), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create the intermediate video.")
        frames = 0
        overlay = np.array([34, 218, 252], dtype=np.float32)
        recovery_events = []
        decoded_index = 0

        def read_frame(index):
            nonlocal frame, decoded_index
            if index == decoded_index + 1:
                valid, frame = capture.read()
                if not valid:
                    raise RuntimeError("The tracker and video decoder returned different frame counts.")
                decoded_index = index
            if index != decoded_index:
                raise RuntimeError("The output decoder requires sequential frame access.")
            return frame

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            state = predictor.init_state(str(frame_source), offload_video_to_cpu=True,
                                         offload_state_to_cpu=True, async_loading_frames=use_jpegs)
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box)
            total_frames = state["num_frames"]
            log(f"Tracking {total_frames} frames.")
            torch.cuda.synchronize()
            start = time.perf_counter()
            if recover_target:
                predictions = recover_target(predictor, state, box, read_frame, recovery_events)
            else:
                predictions = ((index, objects, masks[0, 0].gt(0).cpu().numpy())
                               for index, objects, masks in predictor.propagate_in_video(state))
            for index, _, mask in predictions:
                frame = read_frame(index)
                if observe_mask is not None:
                    observe_mask(mask)
                if mask.any():
                    frame[mask] = frame[mask] * 0.59 + 0.41 * overlay
                    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
                    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (34, 218, 252), 2)
                writer.write(frame)
                frames += 1
                if frames == 1 or frames % 120 == 0 or frames == total_frames:
                    log(f"Tracked {frames}/{total_frames} frames.")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise RuntimeError("SAMURAI returned no frames.")
    encoding_started = time.perf_counter()
    log("Encoding the annotated MP4 for browser playback.")
    run(ffmpeg, "-loglevel", "error", "-y", "-i", raw_output, "-c:v", "libx264",
        "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output or WORKING / "tracked.mp4")
    finished = time.perf_counter()
    log("Annotated video is ready.")
    return {
        "frames": frames, "tracking_fps": round(frames / max(elapsed, 0.001), 1),
        "tracking_seconds": round(elapsed, 3),
        "worker_setup_seconds": round(start - worker_started, 3),
        "worker_seconds": round(finished - worker_started, 3),
        "encoding_seconds": round(finished - encoding_started, 3),
        "output_fps": 24,
        "output_width": width,
        "output_height": height,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "gpu": torch.cuda.get_device_name(0), "pruning": settings["prune"],
        "target_reprompts": len(recovery_events) if recover_target else None,
        "method": method, "retained_histogram": getattr(memory_filter, "histogram", None),
        "memory_candidates": memory_filter.candidates if memory_filter else None,
        "memories_attended": memory_filter.retained if memory_filter else None,
    }


def main():
    candidates = [path.parent for path in Path("/kaggle/input").rglob("source.mp4")
                  if (path.parent / "settings.json").is_file()]
    if len(candidates) != 1:
        raise RuntimeError("Expected one private FieldTrack input dataset.")
    inputs = candidates[0]
    settings = json.loads((inputs / "settings.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="fieldtrack-", dir="/tmp") as directory:
        try:
            report = process(Path(directory), inputs, settings)
        except TargetError as exc:
            report = {"error": str(exc)}
    (WORKING / "report.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
