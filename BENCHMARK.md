# Local LongTerm-VOS reappearance test

This report records local CPU experiments. Raw run logs, videos, datasets, and model checkpoints are kept outside this public repository.

The paired runs use the pretrained SAM 2.1 Hiera Tiny checkpoint, the same 384×384 input size, and four CPU threads. Each method gets the same ground-truth box on clip frame 1 and no further prompts. The original arm uses SAMURAI's usual candidate selection. The cosine arm additionally applies FieldTrack's existing 0.95 similarity threshold and minimum of two eligible spatial memory entries when available. The CPU compatibility conversion and optional hole-filling fallback apply to both arms.

The clips use consecutive 6 FPS annotated samples from the [official LVOS V1 validation split](https://lingyihongfd.github.io/lvos.github.io/dataset.html) with native frame IDs spaced five apart. Sequences were selected using label gaps and inspected visually before comparing outputs. Clips are prefixes of the original sequences. Each covers a disappearance and at least ten consecutive annotated visible samples after return.

| Sequence and object | Frames tested | Annotated absence | Return frame ID | Event |
|---|---:|---:|---:|---|
| 7K7WVzGG, object 2 | 149 | 113 frames | 641 | Road target leaves the camera view and returns |
| EWCZAcdt, object 2 | 157 | 3 frames | 686 | Target passes behind a pillar in a parking garage |
| cjD5WPSv, object 1 | 174 | 3 frames | 801 | Giraffe passes behind vegetation |

IoU is mask intersection divided by union. First-return IoU scores the first annotated visible frame. Post-return mean uses the next ten visible frames including the return frame. Sustained recovery is the first of three consecutive frames with IoU ≥ 0.50 during the uninterrupted return segment. A delay of zero means the streak started immediately. A nonempty prediction during an annotated absence is a false positive for the target. Historical reads count spatial entries that reached attention, excluding conditioning and object pointers. Timings are single-pass CPU propagation with output mask packing and exclude loading and evaluation.

The manifest is clips.json. Each sequence and method has a JSON file with per-frame IoU, read counts, and timing. Recompute the report metrics with `python lvos_recovery.py summary` from the project folder. The two short in-scene occlusions and one longer exit support a case-by-case comparison.

## Results

| Event | Method | Pre-gap IoU¹ | First return IoU | First 10 return frames mean IoU | Sustained recovery | Nonempty masks during absence | Spatial reads |
|---|---|---:|---:|---:|---|---:|---:|
| Road exit | Original | 0.817 | 0.000 | 0.000 | None in 21 frames | 72/113 | 862 |
| Road exit | Cosine | 0.814 | 0.000 | 0.000 | None in 21 frames | 82/113 | 292 |
| Pillar | Original | 0.620 | 0.525 | 0.599 | Immediate | 0/3 | 910 |
| Pillar | Cosine | 0.635 | 0.120 | 0.314 | None in 16 frames | 0/3 | 308 |
| Vegetation | Original | 0.000 | 0.000 | 0.284 | None in 14 frames | 0/3 | 1012 |
| Vegetation | Cosine | 0.000 | 0.048 | 0.335 | None in 14 frames | 0/3 | 342 |

¹ Average over annotated visible samples among the five frames immediately before the gap.

Cosine pruning read 942 spatial entries versus 2,784 for original SAMURAI, a 66.2% reduction. It lost sustained recovery on the pillar clip despite similar pre-gap IoU. On the giraffe clip both methods had already lost localization before the complete occlusion, although both found parts of the target afterward. Both missed the road target throughout the scored return segment. This small comparison shows a recovery regression worth testing on more clips before drawing conclusions about the overall validation set.

## Official SAM 2.1 comparison

The third arm uses the [official Meta predictor and SAM 2.1 Hiera Tiny config](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4). It uses the same checkpoint, first-frame boxes, input size, CPU thread count and clip lengths as the other two arms. The local hook counts memory reads and converts stored features for CPU attention without dropping any entries. Recompute all three columns with `python lvos_recovery.py summary --include-sam2`. Visible mean IoU excludes absent frames and the prompt frame. The three-clip mean weights the clips equally.

| Metric | SAM 2.1 Tiny | SAMURAI Tiny | FieldTrack cosine |
|---|---:|---:|---:|
| Mean visible-frame IoU | 48.92% | 53.42% | 52.39% |
| Mean IoU over the first 10 return frames | 8.84% | 29.42% | 21.61% |
| Road return IoU | 0.00% | 0.00% | 0.00% |
| Pillar return IoU | 0.00% | 59.86% | 31.35% |
| Vegetation return IoU | 26.53% | 28.40% | 33.48% |
| Sustained recoveries | 0/3 | 1/3 | 0/3 |
| False-positive masks during road absence | 57/113 | 72/113 | 82/113 |
| Spatial memory reads | 2,799 | 2,784 | 942 |

The per-event return IoUs in this table use the first ten annotated visible frames. On the pillar clip, SAM 2.1 was already tracking incorrectly in the five frames leading up to the gap. SAMURAI and FieldTrack scored 62.0% and 63.5% respectively over those pre-gap frames, making their divergence after return a clearer test of the pruning effect. Read counts measure attention inputs. They do not measure peak RAM or guarantee a speedup.

## CPU latency and peak process RAM

| Metric | SAM 2.1 Tiny | SAMURAI Tiny | FieldTrack cosine |
|---|---:|---:|---:|
| Average propagation time per frame, all 480 frames | 1.515 s | 1.182 s | 1.009 s |
| Throughput across those frames | 0.660 FPS | 0.846 FPS | 0.991 FPS |
| Fresh pillar-clip rerun, 157 frames | 253.5 s | 227.4 s | 182.7 s |
| Peak process RAM on fresh pillar-clip rerun | 826.5 MiB | 858.9 MiB | 875.0 MiB |

The aggregate latency divides total measured propagation time by total frames. It includes mask packing and excludes model startup, JPEG loading and scoring. The RAM measurements use the Windows peak working set from three separate, sequential Python processes and include the model, interpreter, frames and tracking state. Each RAM value is one run on the same clip. The profiling JSON files are in ram-profile. Attention reads fell with cosine pruning while peak process RAM stayed close to the original tracker.

## Eight-frame loader

| Cosine pruning on the same 157-frame pillar clip | Peak RAM | Mean mask IoU after the prompt | Mean IoU in the first 10 return frames |
|---|---:|---:|---:|
| Load every frame, earlier benchmark | 875.0 MiB | 60.47% | 31.35% |
| Previous local worker's async loader | 617.4 MiB | 60.47% | 31.35% |
| Eight-frame loader | 604.3 MiB | 60.47% | 31.35% |

The new loader saved 270.7 MiB (30.9%) against the load-all benchmark and 13.1 MiB (2.1%) against the prior app loader on this CPU. The previous app loader already avoided retaining a full in-memory frame tensor. The new loader holds at most eight items in its decoded-frame cache and eliminates the separate read-ahead thread. The predictor still keeps tracking history. All 157 frame scores matched the load-all benchmark exactly. Four scores differed from the old async loader, by at most 0.016 percentage points. The target recovery result was unchanged.

These are single-run Windows process peaks, measured separately on the same laptop CPU. The local GPU worker uses the same frame loader, but its GPU RAM and runtime were not measured. See batch-profile and legacy-async-profile for the raw results.

## Quality-first default

| Same pillar clip, fresh CPU run | Overall outline match | Match after return | Time including frame loading | Peak RAM |
|---|---:|---:|---:|---:|
| Previous default, cosine and eight-frame batches | 60.47% | 31.35% | 117.4 s | 615.4 MiB |
| New default, full SAMURAI and 64-frame batches | 63.11% | 59.86% | 103.6 s | 716.2 MiB |
| Full SAMURAI, load all frames | 63.11% | 59.86% | 124.2 s | 866.5 MiB |

The default uses SAMURAI's standard memory selection with no extra pruning. It retains a bounded cache of up to 64 decoded input frames. On this clip it matched all 157 per-frame scores from full SAMURAI with all frames loaded and recovered immediately after the pillar. It used 150.2 MiB less peak process RAM than that baseline. Time covers the first frame load and prompt through the last predicted mask, excluding model startup. Each measurement comes from one process on the laptop CPU. Runtime can vary with load. Raw files are under quality-profile and quality-control.

## Three additional occlusion clips

The [additional-occlusions manifest](benchmarks/additional-occlusions.json) records 92 outdoor basketball frames (Gy1gwYZD, object 1), 88 indoor court frames (cUD1dwuP, object 1), and 100 frames of a person passing behind a roof (raql9H7f, object 2). The first two selected events partially obscure the target. The third fully obscures it for nine annotated frames. Each clip is a held-out LVOS V1 validation excerpt and uses the same starting box across methods.

| Model | Visible outline match | First 10 frames after return | Recovered events | Speed | Highest peak RAM |
|---|---:|---:|---:|---:|---:|
| SAM 2.1 Tiny | 54.04% | 58.30% | 2/3 | 0.66 FPS | 723.6 MiB |
| SAMURAI Tiny | 50.06% | 59.58% | 2/3 | 0.89 FPS | 740.9 MiB |
| Improved FieldTrack | 50.06% | 59.58% | 2/3 | 0.72 FPS | 688.2 MiB |

The improved setting uses full SAMURAI memory selection with a 64-frame cache and matched SAMURAI's IoU scores on all 280 frames. The two reference arms loaded all frames at once. The visible match average gives each clip equal weight, excludes the prompt frame, and scores frames where the target is annotated. Speed includes loading and initial prompting and divides the 280 frames by the sum of timed intervals for each method. Each run used a fresh local CPU process. The interrupted roof timing was discarded and rerun. These are single measurements and the laptop's timing varied between runs.

All models recovered immediately on both partial occlusions. None recovered after the full roof occlusion within the scored return window. The JSON files under additional contain the individual times, RAM measurements, and frame scores.

## CPU speed tuning on the same three clips

The tuned profile uses eight PyTorch CPU threads, the original SAMURAI attention calculation, and a 64-frame cache. A pixel lookup table speeds up JPEG preparation while preserving the original float32 input values. The control uses stock SAMURAI with four threads and all frames loaded at once. Every run used the same CPU, checkpoint, 384×384 input and prompt boxes. Runs started in separate processes and alternated order by clip.

| Setting | Visible outline match | Match after return | Recoveries | Speed | Total tracking time | Highest peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| SAMURAI control | 50.064% | 59.581% | 2/3 | 0.87 FPS | 321.4 s | 740.6 MiB |
| Tuned FieldTrack CPU | 50.061% | 59.562% | 2/3 | 1.28 FPS | 218.8 s | 680.0 MiB |

The tuned setting processed about 47% more frames per second and used 60.6 MiB less peak RAM. It ran faster and used less peak RAM on each clip. The average visible score decreased by 0.003 percentage points and the mean post-return score by 0.019 points. Recovery was identical. These are small measured differences from changing CPU execution and exact mask equality is not claimed. Neither model recovered after the roof occlusion.

The timing includes frame loading and prompting and excludes model startup. The timings are single paired CPU runs rather than repeated latency estimates. Raw profiles are in speed-comparison. To reproduce the tuned run, use `python lvos_recovery.py run --manifest .jobs/lvos-recovery/additional-occlusions.json --sequence SEQUENCE_ID --optimized-cpu --profile-dir PROFILE_DIR`. The four-thread control uses `--method original` in place of `--optimized-cpu`.

## Automatic recovery after a complete disappearance

| Same three clips, 280 frames per setting | Visible outline match | First 10 frames after return | Recovered events | Speed | Peak RAM |
|---|---:|---:|---:|---:|---:|
| Previous tuned model, fresh rerun | 50.06% | 59.56% | 2/3 | 1.28 FPS | 682.4 MiB |
| With automatic recovery | 67.20% | 75.93% | 3/3 | 1.19 FPS | 654.9 MiB |

The recovery mode saves the first prompted appearance. It searches near the last reliable position during sustained uncertainty and occasionally looks farther away. Two consistent matches, including a stronger confirmation, can start a new track. A quick check for confident, steady masks reduces the search workload. The 32-frame cache makes room for the search without raising peak process RAM.

The two partial-occlusion clips retained exactly the same per-frame scores. After the roof occlusion, the first sustained recovery started three annotated frames after the target reappeared, and the mean overlap over the first ten return frames rose from 0.00% to 49.11%. Both settings still drew a false mask while the target was hidden on this clip. Recovery was tuned and evaluated on these same clips, so results do not establish performance on unseen footage.

The new setting was 6.6% slower than the prior tuned model but still 37.1% faster than the earlier stock SAMURAI comparison, while using 27.4 MiB less peak RAM than the preceding model. Each setting ran in a fresh laptop CPU process per clip. Timing includes loading and the first prompt. Raw profiles are in recovery-comparison/before-fresh and recovery-comparison/after-fast. Use `--optimized-cpu --recover-target` to reproduce the new setting. Local GPU measurements are not available from this CPU test.
