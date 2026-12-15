"""Build a private three-way Kaggle script using an existing FieldTrack dataset."""
import json
from pathlib import Path


def benchmark():
    # This function is appended to the standalone worker by submit().
    import numpy as np
    import torch

    inputs, = [p.parent for p in Path("/kaggle/input").rglob("source.mp4")
               if (p.parent / "settings.json").is_file()]
    settings = json.loads((inputs / "settings.json").read_text())
    assert settings["mode"] == "box"
    reports = {}
    with TemporaryDirectory(dir="/tmp") as tmp:
        work = Path(tmp)
        repository = install(work, False)
        add_memory_filter(repository)
        checkpoint = work / "tiny.pt"
        run("curl", "-fsSL", "--retry", "3", "-o", checkpoint, CHECKPOINT_URL)
        for method in ("original", "cosine", "adaptive"):
            print("Starting", method, flush=True)
            model = load_predictor(checkpoint)
            masks = []
            def collect(mask):
                masks.append(np.packbits(mask))
            report = process(work, inputs, dict(settings, method=method, prune=method!="original"),
                             predictor=model, output=WORKING / (method + ".mp4"), observe_mask=collect)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            masks = np.stack(masks)
            np.savez_compressed(WORKING / (method + ".npz"), masks=masks)
            if method == "original":
                reference = masks
            assert masks.shape == reference.shape
            intersections = np.unpackbits(masks & reference, axis=1).sum(axis=1)
            unions = np.unpackbits(masks | reference, axis=1).sum(axis=1)
            agreement = np.divide(intersections, unions, out=np.ones(len(masks)), where=unions>0)
            report.update(mean_iou_vs_original=float(agreement.mean()),
                          min_iou_vs_original=float(agreement.min()),
                          worst_frame=int(agreement.argmin()),
                          empty_frames=int((~masks.any(axis=1)).sum()))
            reports[method] = report
            print(report, flush=True)
            (WORKING / "comparison.json").write_text(json.dumps(reports, indent=2))


def submit():
    import argparse
    import inspect
    from app import kaggle, load_legacy_credentials
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("action", choices=["push", "status", "output", "build", "run"])
    args = parser.parse_args()
    meta = json.loads((args.job / "kernel/kernel-metadata.json").read_text())
    slug = meta["id"] + "-compare"
    folder = args.job / "comparison"
    script = folder / "kernel"
    if args.action != "build":
        load_legacy_credentials(args.credentials)
    if args.action == "status":
        print(kaggle("kernels", "status", slug))
    elif args.action == "output":
        print(kaggle("kernels", "output", slug, "-p", str(folder), timeout=600))
    else:
        script.mkdir(parents=True, exist_ok=True)
        meta.update(id=slug, title=meta["title"] + " Compare", is_private=True)
        source = Path("kaggle_worker.py").read_text().split('if __name__ == "__main__":')[0]
        source += inspect.getsource(benchmark) + "\nbenchmark()\n"
        compile(source, "track.py", "exec")
        (script / "track.py").write_text(source, encoding="utf-8")
        (script / "kernel-metadata.json").write_text(json.dumps(meta))
        if args.action in ("push", "run"):
            import time
            deadline = time.monotonic() + 3600
            while True:
                response = kaggle("kernels", "push", "-p", str(script), "--accelerator",
                                  "NvidiaTeslaT4", "--timeout", "3600")
                print(response, flush=True)
                if "push error" not in response.lower():
                    break
                if (args.action != "run" or "Maximum batch GPU session count" not in response
                        or time.monotonic() >= deadline):
                    raise RuntimeError(response)
                time.sleep(90)
            if args.action == "run":
                previous = None
                while True:
                    status = kaggle("kernels", "status", slug)
                    if status != previous:
                        print(status, flush=True)
                        previous = status
                    if "COMPLETE" in status.upper():
                        break
                    if any(value in status.upper() for value in ("ERROR", "FAILED", "CANCEL")):
                        raise RuntimeError(status)
                    time.sleep(30)
                print(kaggle("kernels", "output", slug, "-p", str(folder), timeout=600))
                print((folder / "comparison.json").read_text())


if __name__ == "__main__":
    submit()
