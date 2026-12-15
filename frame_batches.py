"""Bound how many decoded JPEG inputs the local SAMURAI worker caches."""
from pathlib import Path


DEFAULT_BATCH_SIZE = 8
QUALITY_BATCH_SIZE = 64
RECOVERY_BATCH_SIZE = 32
_ORIGINAL_LOADER = "        images, video_height, video_width = load_video_frames(\n"
_CUSTOM_LOADER = (
    '        frame_loader = getattr(self, "fieldtrack_frame_loader", load_video_frames)\n'
    "        images, video_height, video_width = frame_loader(\n"
)


def add_frame_loader_hook(repository):
    path = Path(repository) / "sam2/sam2/sam2_video_predictor.py"
    source = path.read_text(encoding="utf-8")
    if _CUSTOM_LOADER in source:
        return
    if source.count(_ORIGINAL_LOADER) != 1:
        raise RuntimeError("The SAMURAI revision has an unexpected frame loader.")
    path.write_text(source.replace(_ORIGINAL_LOADER, _CUSTOM_LOADER, 1), encoding="utf-8")


class BatchedJpegFrames:
    def __init__(self, video_path, image_size, device, batch_size):
        import torch
        from PIL import Image

        if batch_size < 1:
            raise ValueError("Frame batch size must be positive.")
        self.paths = sorted(
            (path for path in Path(video_path).iterdir()
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}),
            key=lambda path: int(path.stem),
        )
        if not self.paths:
            raise RuntimeError(f"No JPEG frames found in {video_path}")
        with Image.open(self.paths[0]) as image:
            self.width, self.height = image.size
        self.image_size = image_size
        self.device = device
        self.batch_size = batch_size
        values = (torch.arange(256, dtype=torch.float64) / 255.0).float()
        mean = torch.tensor((.485, .456, .406), dtype=torch.float32)[:, None]
        std = torch.tensor((.229, .224, .225), dtype=torch.float32)[:, None]
        # Use the eager loader's exact normalization for each possible JPEG pixel.
        self.pixel_values = ((values - mean) / std).numpy()
        self.start = 0
        self.frames = []
        self.peak_cached_frames = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        import numpy as np
        from PIL import Image

        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if not self.start <= index < self.start + len(self.frames):
            self.frames.clear()
            self.start = index // self.batch_size * self.batch_size
            for path in self.paths[self.start:self.start + self.batch_size]:
                with Image.open(path) as source:
                    rgb = np.asarray(source.convert("RGB").resize((self.image_size, self.image_size)))
                normalized = np.empty((3, self.image_size, self.image_size), dtype=np.float32)
                for channel, values in enumerate(self.pixel_values):
                    normalized[channel] = values[rgb[:, :, channel]]
                self.frames.append(torch.from_numpy(normalized).to(self.device))
            self.peak_cached_frames = max(self.peak_cached_frames, len(self.frames))
        return self.frames[index - self.start]


def load_frame_batches(video_path, image_size, offload_video_to_cpu, compute_device,
                       async_loading_frames=False, *, batch_size=DEFAULT_BATCH_SIZE):
    device = "cpu" if offload_video_to_cpu else compute_device
    frames = BatchedJpegFrames(video_path, image_size, device, batch_size)
    return frames, frames.height, frames.width
