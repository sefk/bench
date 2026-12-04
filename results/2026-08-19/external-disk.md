# Storing models on external USB SSD: measured impact

Measured 2026-08-19, Mac Studio M1 Max, 64 GB. Model under test:
`qwen/qwen3.8-27b` MLX 4-bit, 14.98 GiB of weights.

> **Correction (2026-12-04).** The disk read speeds first reported here
> (internal 6.60 GB/s, `ext1` 3.46 GB/s) were inflated by the page cache. They
> are struck out below; see [Correction](#correction-2026-12-04) at the end.
> The load-time and inference measurements are unaffected (they flushed the
> cache properly), but the explanation of the cold-load gap is revised.

## Disks

| | Device | Sequential read (cache bypassed) |
|---|---|---|
| Internal | Apple SSD AP1024R (NVMe) | ~~6.60 GB/s~~ (not re-measured) |
| `ext1` | Crucial X9 (CT2000X9SSD9), USB 10 Gb/s, APFS, 1.8 TB | ~~3.46 GB/s~~ **0.30–0.44 GB/s** (2026-12-04, M5 Ultra) |

The original method read one file three times with `F_NOCACHE` (`fcntl` 48)
and took the median. That does not keep the cache out of the path: `F_NOCACHE`
only stops a read from adding pages to the unified buffer cache, and pages
already there are still served from memory. 3.46 GB/s is not even possible on
`ext1`'s 10 Gb/s link, which tops out near 1.1 GB/s.

## Cold model load

Page cache flushed before each measurement by streaming 77 GB through it
(more than the machine's RAM), since `purge` needs root.

| Location | Cold load | Warm load |
|---|---|---|
| Internal | **18.4 s** | 18.1 s |
| `ext1` | **24 s** | – |

## Inference, once loaded

Three timed runs per size, 128 tokens generated, via `lmstudio-bench`.

| Location | Prompt | decode tok/s | ttft | prefill tok/s |
|---|---|---|---|---|
| Internal | short | 18.5 | 1.26 s | – |
| `ext1` | short | 19.0 | 1.24 s | – |
| Internal | 3,200 | 18.4 | 29.68 s | 88 |
| `ext1` | 3,200 | 18.5 | 29.10 s | 89 |

## Conclusion

**Inference is unaffected.** Decode, prefill, and TTFT are identical between
the two disks — every difference is inside the 2–6% run-to-run spread, and the
external disk is nominally *ahead* on three of four rows, which is noise, not a
speedup. Weights live in unified memory once loaded; the disk they came from
stops mattering the moment the load finishes.

**Only cold load pays.** 18.4 s → 24 s, +5.6 s, 1.3×. Loading from the
internal SSD is not disk-bound: internal cold load (18.4 s) and internal *warm*
load (18.1 s) are within 0.3 s of each other. Most of the 18 s is MLX weight
setup and GPU upload, which no storage change touches.

~~At 6.6 GB/s the 15 GB streams in 2.3 s; at 3.46 GB/s it takes 4.3 s.~~ Those
rates were cache-inflated (see the correction). At `ext1`'s real ceiling of
about 1.1 GB/s, reading 15 GB takes at least 14 s, yet the cold load cost only
5.6 s more than internal. So either loading overlaps the read with setup, or
the flush left part of the file cached. One cold load per disk can't tell
which.

Moving the model library to `ext1` costs about six seconds per cold load, once
per model per session (LM Studio's TTL keeps models resident for an hour), and
nothing at all thereafter.

## Incidental finding: the MLX build of 3.8-27b is much faster than the GGUF

The 2026-08-14 addendum in REPORT.md benchmarked `qwen3.8-27b` as a llama.cpp
GGUF Q4_K_M and measured ~10 tok/s decode. The MLX 4-bit build of the same
model, measured here, does **18.4–19.0 tok/s** — 1.8×, on the same machine.

That isolates what the addendum could not: the gap it reported against
`qwen3.6-27b` MLX 4-bit (~18.5 tok/s) was the *runtime*, not the model
generation. Qwen3.8-27B in MLX matches Qwen3.6-27B in MLX on decode. Prefill is
88–89 tok/s here against the GGUF's ~120, so the GGUF's prefill advantage is
real and survives; it buys that with roughly half the decode rate.

## Caveats

- Another workload was using the same LM Studio server during these runs
  (chat completions against `qwen/qwen3.6-27b`, plus `nomic-embed` embedding
  requests). Timed runs were taken with only the model under test resident,
  but GPU contention cannot be fully excluded.
- Single cold-load measurement per location, not a median.
- ~~`ext1` is USB-attached but fast (3.46 GB/s, so an NVMe enclosure on a
  high-speed port).~~ `ext1` is a 10 Gb/s USB drive, and on the M5 Ultra it
  reads at 0.30–0.44 GB/s. At that rate the read alone for 15 GB is 35–50 s,
  so a cold load from `ext1` today costs far more than the six seconds measured
  on the M1 Max. Inference is still unaffected.

## Correction (2026-12-04)

Re-measured on the Mac Studio M5 Ultra (256 GB) with the fixed
[`diskread.py`](diskread.py). It now writes a fresh 8 GiB file per trial with
`F_NOCACHE` set (so none of it enters the cache), reads it once, and deletes
it. When given existing files, it refuses to read any of them twice.

| Disk | Link | Trials (GB/s) | Median |
|---|---|---|---|
| Internal (M5 Ultra) | NVMe | 9.47, 9.56, 9.52 | **9.52 GB/s** |
| `ext1`, Crucial X9 CT2000X9SSD9 | USB 10 Gb/s | 0.38, 0.30, 0.44 | **0.38 GB/s** |

Single cold reads of existing model files agreed: internal 9.88 GB/s, `ext1`
0.40 and 0.59 GB/s.

Re-reading the same file with the old method showed the bug directly: `ext1`
went 0.50 → 1.88 → 4.84 GB/s over three trials, and the internal disk reached
15.8 GB/s. The old median of three was mostly cache.

`ext1` measures below its ~1 GB/s rating on this machine. That may be the port
or the drive's own controller; it hasn't been looked into.
