"""Paired CPU evaluation around annotated target disappearances in LVOS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image


ROOT = Path(".jobs/data/lvos")
OUTPUT = Path(".jobs/lvos-recovery")
METADATA = ROOT / "meta_jsons/valid_meta.json"
DATASET = "lingyihong/longterm-vos"
VALIDATION_ZIP = ("https://drive.usercontent.google.com/download?"
                  "id=1msjV2AAKROc-UsXh8lUic2gQpsLKfjQ0&export=download&confirm=t")


class RemoteZipReader(io.RawIOBase):
    """Read ZIP members over HTTP ranges and cache neighboring members on disk."""

    block_size = 1024 * 1024

    def __init__(self):
        import requests
        self.http = requests.Session()
        self.position = 0
        self.cache = OUTPUT / "archive-blocks"
        self.cache.mkdir(exist_ok=True)
        with self.http.get(VALIDATION_ZIP + "&range_probe=1", headers={"Range": "bytes=0-0"},
                           stream=True, timeout=30) as response:
            if response.status_code != 206:
                raise OSError(f"Expected a partial response, got {response.status_code}")
            self.length = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def close(self):
        self.http.close()
        super().close()

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        self.position = base + offset
        if self.position < 0:
            raise OSError("Invalid negative seek")
        return self.position

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.position + size)
        parts = []
        while self.position < end:
            block, offset = divmod(self.position, self.block_size)
            start = block * self.block_size
            stop = min(self.length, start + self.block_size)
            path = self.cache / f"{self.length}-{block}.bin"
            if not path.is_file() or path.stat().st_size != stop - start:
                for attempt in range(3):
                    try:
                        with self.http.get(f"{VALIDATION_ZIP}&block={block}",
                                           headers={"Range": f"bytes={start}-{stop-1}"},
                                           stream=True, timeout=30) as response:
                            if (response.status_code != 206
                                    or response.headers.get("Content-Range")
                                    != f"bytes {start}-{stop-1}/{self.length}"):
                                raise OSError(f"Archive range request failed: {response.status_code}")
                            data = response.content
                            if len(data) != stop - start:
                                raise OSError("Incomplete archive range")
                        path.write_bytes(data)
                        break
                    except (OSError, ValueError):
                        if attempt == 2:
                            raise
                        time.sleep(attempt + 1)
            else:
                data = path.read_bytes()
            piece = data[offset:offset + end - self.position]
            parts.append(piece)
            self.position += len(piece)
        return b"".join(parts)


def archive_download(paths):
    with RemoteZipReader() as reader, zipfile.ZipFile(reader) as archive:
        # The official archive and the mirror differ only in the enclosing directory.
        members = {"/".join(info.filename.split("/")[-3:]): info
                   for info in archive.infolist() if not info.is_dir()}
        pending = [(path, members["/".join(path.parts[-3:])]) for path in paths
                   if not (ROOT/path).is_file()]
        for index, (path, member) in enumerate(sorted(pending, key=lambda p: p[1].header_offset), 1):
            output = ROOT / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(member))
            if index % 100 == 0 or index == len(pending):
                print(f"Extracted {index}/{len(pending)} dataset files", flush=True)


def frame_path(sequence, index, annotation=True):
    folder, suffix = ("Annotations", "png") if annotation else ("JPEGImages", "jpg")
    return Path(f"valid/valid/{folder}/{sequence}/{index:08d}.{suffix}")


def clip_indices(clip):
    start = clip.get("start", 1)
    return range(start, start + 5 * clip["frames"], 5)


def labeled_mask(sequence, index):
    with Image.open(ROOT / frame_path(sequence, index)) as image:
        return np.asarray(image)


def download(paths, credential):
    if credential is None:
        archive_download(paths)
        return
    from app import load_legacy_credentials
    load_legacy_credentials(credential)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    def get(path):
        if (ROOT / path).is_file() and (ROOT / path).stat().st_size:
            return
        for attempt in range(3):
            try:
                api.dataset_download_file(DATASET, path.as_posix(), path=str(ROOT), quiet=True)
                if (ROOT / path).stat().st_size:
                    return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise OSError(f"Empty download: {path}")

    milestones = len(paths)
    with ThreadPoolExecutor(8) as pool:
        for index, _ in enumerate(pool.map(get, paths), 1):
            if index % 100 == 0 or index == milestones:
                print(f"Checked {index}/{milestones} dataset files", flush=True)


def scan(credential, frames, limit, offset):
    meta = json.loads(METADATA.read_text())["videos"]
    # Scan contiguous annotated frames in deterministic sequence-name order.
    eligible = [name for name, data in sorted(meta.items()) if any(
        obj["frame_range"]["start"] == "00000001"
        and int(obj["frame_range"]["frame_nums"]) >= frames
        for obj in data["objects"].values()
    )]
    indices = list(range(1, frames * 5, 5))
    events = []
    for name in eligible[offset:offset+limit]:
        download([frame_path(name, i) for i in indices], credential)
        counts = [np.bincount(labeled_mask(name, i).ravel(), minlength=256) for i in indices]
        for target in np.flatnonzero(counts[0][1:255]) + 1:
            present = [row[target] > 0 for row in counts]
            start = None
            for pos, visible in enumerate(present):
                if not visible and start is None:
                    start = pos
                elif visible and start is not None:
                    if start >= 10 and pos - start >= 3 and all(present[pos:pos+10]) and pos+10 <= frames:
                        event = dict(sequence=name, target=int(target), gone=indices[start],
                                     back=indices[pos], frames=frames, gap=pos-start)
                        events.append(event)
                        print(event, flush=True)
                    start = None
        print(f"Scanned {name}", flush=True)
        (OUTPUT / f"events-{offset}-{frames}.json").write_text(json.dumps(events, indent=2))


def peak_working_set_mib():
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    size = ctypes.sizeof(ProcessMemoryCounters)
    counters = ProcessMemoryCounters(cb=size)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize / (1024 ** 2)


def run(clips, sam2_source=None, method_filter=None, profile_dir=None, frame_batch_size=None,
        legacy_async_frames=False, cpu_threads=4, native_cpu_attention=False, enable_recovery=False):
    from functools import partial
    import sys
    import torch
    from kaggle_worker import REVISION, SpatialMemoryFilter, add_memory_filter

    if sam2_source is not None:
        sam2_source = sam2_source.resolve()
        add_memory_filter(sam2_source, "sam2/modeling/sam2_base.py")
        sys.path.insert(0, str(sam2_source))
        from sam2.build_sam import build_sam2_video_predictor

        def build():
            return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
                ".jobs/sam2.1_hiera_tiny.pt", device="cpu",
                hydra_overrides_extra=["model.image_size=384", "++model.fill_hole_area=0"])
        torch.set_num_threads(4)
        torch.manual_seed(42)
    else:
        if frame_batch_size:
            from frame_batches import add_frame_loader_hook, load_frame_batches
            add_frame_loader_hook(Path(".local-models") / f"samurai-{REVISION}")
        from cpu_pilot import build as build_cpu
        build = partial(build_cpu, cpu_threads=cpu_threads)
        if native_cpu_attention:
            from sam2.modeling.sam import transformer
            transformer.ALLOW_ALL_KERNELS = True

    for number, clip in enumerate(clips):
        sequence, target = clip["sequence"], clip["target"]
        indices = list(clip_indices(clip))
        with Image.open(ROOT / frame_path(sequence, indices[0], False)) as image:
            width, height = image.size
        truths = [np.packbits(labeled_mask(sequence, i) == target) for i in indices]
        gone, back = indices.index(clip["gone"]), indices.index(clip["back"])
        if not clip.get("partial"):
            assert all(not v.any() for v in truths[gone:back])
        assert len(truths[back:back+10]) == 10 and all(v.any() for v in truths[back:back+10])
        assert width * height <= truths[0].size * 8

        methods = ("original", "cosine") if number % 2 == 0 else ("cosine", "original")
        if sam2_source is not None:
            methods = ("sam2",)
        for method in methods:
            if method_filter is not None and method != method_filter:
                continue
            result_path = (profile_dir or OUTPUT) / f"{sequence}-{target}-{method}.json"
            if result_path.is_file():
                previous = json.loads(result_path.read_text())
                source = sam2_source.name if sam2_source is not None else None
                if (previous["clip"] == clip and previous.get("source") == source
                        and previous.get("frame_batch_size") == frame_batch_size
                        and previous.get("legacy_async_frames", False) == legacy_async_frames
                        and previous.get("cpu_threads", 4) == cpu_threads
                        and previous.get("native_cpu_attention", False) == native_cpu_attention
                        and previous.get("recovery", False) == enable_recovery):
                    continue
            with torch.inference_mode():
                predictor = build()
                if frame_batch_size:
                    predictor.fieldtrack_frame_loader = partial(load_frame_batches,
                                                               batch_size=frame_batch_size)
                policy = SpatialMemoryFilter() if method == "cosine" else None
                original_reads = 0

                def select(entries):
                    nonlocal original_reads
                    selected = policy(entries) if policy else entries
                    for position, entry in selected:
                        if entry is not None:
                            if position:
                                original_reads += 1
                            entry["maskmem_features"] = entry["maskmem_features"].float()
                    return selected

                predictor.fieldtrack_memory_filter = select
                # Separate folders keep the clip length fixed even if other frames were downloaded.
                clip_key = f"{sequence}-{indices[0]}" if "start" in clip else sequence
                frames = OUTPUT / f"{clip_key}-{clip['frames']}-frames"
                frames.mkdir(exist_ok=True)
                import shutil
                for i in indices:
                    source = ROOT / frame_path(sequence, i, False)
                    if not (frames / source.name).is_file():
                        shutil.copyfile(source, frames / source.name)
                setup_start = time.perf_counter()
                state = predictor.init_state(str(frames), offload_video_to_cpu=True,
                                             offload_state_to_cpu=True,
                                             async_loading_frames=legacy_async_frames)
                frame_cache = state["images"]
                assert state["num_frames"] == len(indices)
                if frame_batch_size and not hasattr(state["images"], "peak_cached_frames"):
                    raise RuntimeError("The predictor did not use the batch loader.")
                y, x = np.where(labeled_mask(sequence, indices[0]) == target)
                initial_box = np.array([x.min(), y.min(), x.max()+1, y.max()+1], dtype=np.float32)
                predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=initial_box)
                print(f"Running {method} on {sequence}, object {target}, {len(indices)} frames", flush=True)
                predictions = []
                start = time.perf_counter()
                events = []
                if enable_recovery:
                    import cv2
                    from target_recovery import propagate_with_recovery

                    def read_frame(index):
                        path = frames / frame_path(sequence, indices[index], False).name
                        image = cv2.imread(str(path))
                        if image is None:
                            raise OSError(f"Cannot read frame {path}")
                        return image

                    masks = propagate_with_recovery(predictor, state, initial_box, read_frame, events)
                else:
                    masks = ((i, objects, logits[0, 0].gt(0).numpy())
                             for i, objects, logits in predictor.propagate_in_video(state))
                for index, _, mask in masks:
                    assert index == len(predictions)
                    predictions.append(np.packbits(mask))
                elapsed = time.perf_counter() - start
                peak_ram = peak_working_set_mib() if profile_dir else None
                if frame_batch_size:
                    peak_cached_frames = frame_cache.peak_cached_frames
                del state, predictor, frame_cache
            assert len(predictions) == len(indices)
            scores = []
            for predicted, actual in zip(predictions, truths):
                union = np.unpackbits(predicted | actual).sum()
                scores.append(float(np.unpackbits(predicted & actual).sum() / union) if union else 1.)
            post = scores[back:back+10]
            recovery = next((i for i in range(8) if min(post[i:i+3]) >= .5), None)
            summary = dict(clip=clip, method=method, return_frame_iou=post[0],
                           post_return_mean_iou=float(np.mean(post)), recovery_delay=recovery,
                           absent_nonempty=None if clip.get("partial") else
                           sum(bool(p.any()) for p in predictions[gone:back]),
                           fps=len(indices)/elapsed,
                           candidates=policy.candidates if policy else original_reads,
                           attended=policy.retained if policy else original_reads,
                           frame_indices=indices, frame_iou=scores)
            if profile_dir:
                summary.update(peak_working_set_mib=peak_ram, propagation_seconds=elapsed,
                               setup_and_propagation_seconds=start - setup_start + elapsed)
            if frame_batch_size:
                summary.update(frame_batch_size=frame_batch_size, peak_cached_frames=peak_cached_frames)
            if legacy_async_frames:
                summary["legacy_async_frames"] = True
            summary.update(cpu_threads=cpu_threads, native_cpu_attention=native_cpu_attention)
            if enable_recovery:
                summary.update(recovery=True, reinitializations=events)
            if sam2_source is not None:
                summary["source"] = sam2_source.name
            result_path.write_text(json.dumps(summary, indent=2))
            print({k:v for k,v in summary.items() if k not in ("frame_indices", "frame_iou")}, flush=True)


def preview(clips, manifest):
    from PIL import ImageDraw

    def points(clip):
        gone, back = clip["gone"], clip["back"]
        return (clip.get("start", 1), gone-5, gone, gone+5*((back-gone)//10), back-5, back, back+10)

    paths = {frame_path(clip["sequence"], i, False) for clip in clips for i in points(clip)}
    archive_download(sorted(paths))
    sheet = Image.new("RGB", (7*230, len(clips)*170), "#18202a")
    titles = ImageDraw.Draw(sheet)
    for row, clip in enumerate(clips):
        sequence, target = clip["sequence"], clip["target"]
        for col, i in enumerate(points(clip)):
            frame = ROOT / frame_path(sequence, i, False)
            with Image.open(frame) as image:
                thumbnail = image.convert("RGB")
            y, x = np.where(labeled_mask(sequence, i) == target)
            if x.size:
                ImageDraw.Draw(thumbnail).rectangle(
                    (int(x.min()), int(y.min()), int(x.max()), int(y.max())), outline="yellow", width=8)
            thumbnail.thumbnail((226, 139))
            left, top = 230*col, 170*row
            sheet.paste(thumbnail, (left, top))
            titles.text((left+3, top+142), f"{sequence} | object {target} | {i}", fill="white")
    sheet.save(OUTPUT / f"{manifest.stem}-preview.jpg")


def summarize(clips, include_sam2=False):
    for clip in clips:
        sequence, target = clip["sequence"], clip["target"]
        rows = []
        methods = ("original", "cosine", "sam2") if include_sam2 else ("original", "cosine")
        for method in methods:
            path = OUTPUT / f"{sequence}-{target}-{method}.json"
            row = json.loads(path.read_text())
            assert row["clip"] == clip
            assert len(row["frame_iou"]) == len(row["frame_indices"]) == clip["frames"]
            gone = row["frame_indices"].index(clip["gone"])
            back = row["frame_indices"].index(clip["back"])
            assert back - gone == clip["gap"]
            rows.append(row)
        assert all(row["frame_indices"] == rows[0]["frame_indices"] for row in rows)
        indices = rows[0]["frame_indices"]
        visible = [(labeled_mask(sequence, i) == target).any() for i in indices]
        for row in rows:
            scores = row["frame_iou"]
            pre = [scores[p] for p in range(gone - 5, gone) if visible[p]]
            end = next((p for p in range(back, len(indices)) if not visible[p]), len(indices))
            post = scores[back:end]
            recovery = next((i for i in range(len(post)-2) if min(post[i:i+3]) >= .5), None)
            visible_iou = np.mean([scores[p] for p in range(1, len(indices)) if visible[p]])
            print(dict(sequence=sequence, method=row["method"], pre5_iou=round(float(np.mean(pre)), 4),
                       return_iou=round(post[0], 4), post10_iou=round(float(np.mean(post[:10])), 4),
                       visible_iou=round(float(visible_iou), 4),
                       visible_return_frames=len(post), recovery_delay=recovery,
                       absent_nonempty=row["absent_nonempty"], fps=round(row["fps"], 3),
                       attended=row["attended"], candidates=row["candidates"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("scan", "fetch", "run", "preview", "summary"))
    parser.add_argument("--credentials", type=Path)
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--manifest", type=Path, default=OUTPUT/"clips.json")
    parser.add_argument("--sequence", help="Use only this sequence from the manifest.")
    parser.add_argument("--include-sam2", action="store_true",
                        help="Include saved official SAM 2.1 results in the summary.")
    parser.add_argument("--sam2-source", type=Path,
                        help="Run only SAM 2.1 from this official source checkout.")
    parser.add_argument("--method", choices=("original", "cosine", "sam2"))
    parser.add_argument("--profile-dir", type=Path,
                        help="Record Windows peak RAM in this directory using one clip and method per process.")
    parser.add_argument("--frame-batch-size", type=int, help="Cache only this many JPEG frames at once.")
    parser.add_argument("--legacy-async-frames", action="store_true",
                        help="Use the prior local worker's asynchronous JPEG loading path.")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--native-cpu-attention", action="store_true",
                        help="Let PyTorch select a fused CPU attention kernel when available.")
    parser.add_argument("--optimized-cpu", action="store_true",
                        help="Use full SAMURAI with bounded frame loading and the tuned CPU thread count.")
    parser.add_argument("--recover-target", action="store_true",
                        help="Search for the saved target appearance after unreliable tracking.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action == "scan":
        scan(args.credentials, args.frames, args.limit, args.offset)
    else:
        clips = json.loads(args.manifest.read_text())
        if args.sequence:
            clips = [clip for clip in clips if clip["sequence"] == args.sequence]
            if not clips:
                parser.error("No matching sequence in the manifest.")
        if args.action == "fetch":
            paths = [frame_path(clip["sequence"], i, False)
                     for clip in clips for i in clip_indices(clip)]
            download(paths, args.credentials)
        elif args.action == "run":
            if args.optimized_cpu:
                if (args.method not in (None, "original") or args.sam2_source or args.legacy_async_frames
                        or args.native_cpu_attention or args.frame_batch_size is not None):
                    parser.error("The optimized CPU profile uses full SAMURAI with its own frame loader.")
                from cpu_pilot import DEFAULT_CPU_THREADS
                from frame_batches import QUALITY_BATCH_SIZE, RECOVERY_BATCH_SIZE
                args.method = "original"
                args.cpu_threads = DEFAULT_CPU_THREADS
                args.frame_batch_size = RECOVERY_BATCH_SIZE if args.recover_target else QUALITY_BATCH_SIZE
            if args.profile_dir:
                if len(clips) != 1 or not args.method:
                    parser.error("Peak RAM profiling requires exactly one clip and one method.")
                args.profile_dir.mkdir(parents=True, exist_ok=True)
            if args.method and (args.method == "sam2") != bool(args.sam2_source):
                parser.error("The sam2 method requires the official SAM 2 source.")
            if args.frame_batch_size is not None and (args.frame_batch_size < 1 or args.sam2_source):
                parser.error("A positive frame batch size is supported for the SAMURAI worker only.")
            if args.legacy_async_frames and args.frame_batch_size:
                parser.error("Choose either legacy async loading or a frame batch size.")
            if args.cpu_threads < 1 or (args.sam2_source and
                    (args.cpu_threads != 4 or args.native_cpu_attention)):
                parser.error("Custom CPU tuning requires the SAMURAI worker and positive thread count.")
            if args.recover_target and (args.sam2_source or args.method != "original"):
                parser.error("Target recovery requires full SAMURAI.")
            run(clips, args.sam2_source, args.method, args.profile_dir,
                args.frame_batch_size, args.legacy_async_frames, args.cpu_threads,
                args.native_cpu_attention, args.recover_target)
        elif args.action == "summary":
            summarize(clips, args.include_sam2)
        elif clips:
            preview(clips, args.manifest)


if __name__ == "__main__":
    main()
