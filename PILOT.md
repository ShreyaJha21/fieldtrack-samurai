# Local SAMURAI memory experiment

The question is whether the adaptive policy improves segmentation or reduces attention work relative to original SAMURAI and FieldTrack's existing cosine filter. A second comparison holds policy fixed and swaps only the decoder weights.

## Measured results

| Decoder | Policy | DAVIS J&F | LVOS J&F | Mean J | Mean F | Mean J&F | CPU FPS | Spatial reads skipped |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | Original | 50.33 | 71.60 | 61.14 | 60.79 | 60.97 | 0.961 | 0% |
| Stock | Cosine | 49.95 | 72.17 | 61.13 | 60.99 | 61.06 | 0.885 | 61.36% |
| Stock | Adaptive | 50.30 | 71.11 | 60.68 | 60.73 | 60.70 | 0.894 | 40.34% |
| Tuned | Original | 40.09 | 70.53 | 57.17 | 53.44 | 55.31 | 0.890 | 0% |
| Tuned | Cosine | 40.12 | 71.31 | 57.39 | 54.04 | 55.71 | 1.005 | 61.36% |
| Tuned | Adaptive | 39.90 | 70.43 | 57.35 | 52.98 | 55.16 | 0.832 | 38.64% |

The stock cosine policy retained 68 of 176 eligible entries. Stock adaptive retained 105, using three entries on 24 of 36 steps with candidates. The extra reads did not improve the two-sequence mean. The 0.09-point gap between stock cosine and original is too small to establish a winner. Keeping stock cosine as the default is reasonable given its lower read count. The tuned decoder lost over ten points on DAVIS for each method, mostly in contour quality. Lower training loss did not translate into better validation results. Keep the tuned weights experimental.

The 12 saved mask arrays each contain 20 frames. Run `python cpu_pilot.py summary` to verify the averages from results.json. Throughput is total frames divided by total propagation time. Before changing defaults, test longer prefixes and full sequences with multiple targets and repeated timings, and measure peak resident memory directly.

## Prior work and its implications

| Study | Relevant design | What this experiment tests |
|---|---|---|
| [DAVIS 2017](https://arxiv.org/abs/1704.00675) | Multi-object segmentation with region and boundary evaluation | Score one object on held-out annotations. Box prompts and a short prefix differ from the full challenge. |
| [LVOS](https://arxiv.org/abs/2211.10181) | Long videos with disappearances and reappearance | Check a validation prefix. This cannot establish long-range recovery. |
| [XMem](https://arxiv.org/abs/2207.07115) | Consolidates information across memory stores | Counting selected entries cannot demonstrate a reduction in stored history or RAM. |
| [Cutie](https://arxiv.org/abs/2310.12982) | Object-level retrieval addresses distractors | Spatial pooling preserves regional differences but does not learn object queries. |
| [SAM 2](https://arxiv.org/abs/2408.00714) | Promptable segmentation with streaming memory | Preserve the conditioning frame, vary only the spatial entries read for later frames. |
| [SAMURAI](https://arxiv.org/abs/2411.11922) | Motion-aware mask and memory selection | Preserve its native candidate screening in all three arms. The baseline is SAMURAI with no additional filtering. |
| [SAM2Long](https://arxiv.org/abs/2410.16268) | Maintains alternative segmentation paths for uncertain predictions | Our filter expands its budget under uncertainty but follows one path. |
| [Efficient-SAM2](https://arxiv.org/abs/2602.08224) | Addresses image encoding and memory retrieval costs | Measure actual CPU propagation FPS separately from entry counts. |

This is a targeted review. The published methods above were not all run. The local comparison only changes FieldTrack's memory policy and decoder checkpoint.

## Data and training

The [DAVIS mirror](https://www.kaggle.com/datasets/namisanajahraisa/davis-2017-trainval-480p) has 60 training and 30 validation names. The [LongTerm-VOS mirror](https://www.kaggle.com/datasets/lingyihong/longterm-vos) has 120 training and 50 validation names. The pilot uses eight sequences per training split, frames 0, 5, 10 for DAVIS and 1, 31, 61 for LVOS. See .jobs/cpu-pilot/training.json for sequence names. These deterministic, early samples are not representative of the full datasets.

The [pinned SAMURAI revision](https://github.com/yangchris11/samurai/tree/76ba195984892b0d1e3db5d9c9f90bb62175680a) runs SAM 2.1 Hiera Tiny at 384×384 with four CPU threads. The mask decoder contains 4,215,109 of 38,962,498 parameters. Only paths contributing to single-mask loss receive gradients. The image encoder, cached feature projections, prompt encoder and temporal memory are fixed. Training uses a ground-truth bounding box around the lowest visible object ID in each frame, AdamW at 0.00001, binary cross-entropy plus soft Dice loss, gradient clipping at 1, seed 42 and two epochs of 48 individual updates. Loss fell from 0.22463 to 0.19334. The decoder-only checkpoint requires the original base weights.

## Evaluation protocol

Each run starts a fresh predictor. The first annotation supplies a box for object 1. Only the following 19 annotated frames contribute to metrics. DAVIS bike-packing uses frames 0–19 at 910×480. LVOS 0tCWPOrc uses frames 1–96 at increments of five at 1280×720. Both sequences have two initial foreground labels. The second object is not prompted. No other video is used.

J is mask IoU. F is an approximate contour F-score using an inner morphological boundary and an elliptical tolerance of 0.8% of the image diagonal, rounded up. J&F averages both. This is not the official benchmark evaluator. FPS covers one timed propagation pass over 20 frames, excluding initialization, image loading and metric computation. CPU float32 conversion is shared across methods. The optional compiled hole-filling extension was unavailable. Timing changes in small single runs are noisy.

## Memory parameters

SAMURAI has seven slots including conditioning. The Tiny configuration uses mask affinity above 0.5, object logit above 0 and Kalman overlap above 0 when available, plus the preceding frame. Kalman weight is 0.25. Cosine pruning uses a 0.95 cutoff with a minimum of two when available. Adaptive pruning combines 1×1, 2×2 and 4×4 features. It assigns diversity 30%, mask confidence 25%, Kalman overlap 20%, object presence 15% and slot recency 10%. These are hand-picked settings, independent of decoder training.

The newest candidate determines a cap of six when confidence or presence is below 0.5, four when motion is below 0.5 or confidence below 0.75, three when motion is below 0.8 or confidence below 0.9, and two otherwise. Missing motion defaults to 0.5. Reliable candidates take priority. The history and object pointers remain in place. Entry reduction measures spatial reads only.

## Reproduction

With the downloaded training pairs, validation frames, pinned source and Tiny weights in place, use the project environment to run `python cpu_pilot.py train evaluate`. Use `python cpu_pilot.py evaluate` to reuse decoder.pt. Artifacts are under .jobs/cpu-pilot. The two fetch scripts take a local Kaggle credential path to download the selected data. No cloud compute is needed.
