# Qwen, gpt-oss and Apple on-device inference on an M1 Max and an M5 Max: quality, latency, cost

Mac Studio, Apple M1 Max — 32 GPU cores, 64 GB unified memory (~400 GB/s
theoretical). LM Studio + MLX unless noted; Apple's on-device Foundation Model
via `fm serve` on macOS 27; OpenAI's `gpt-oss-20b` from 2026-10-14. Quality is measured on this machine against a fixed
750-item set, not taken from published scores. See the [Log](#log) for what was
measured when and where the raw data lives. From 2026-11-04 the same matrix
runs on a MacBook Pro M5 Max (40 GPU cores, 128 GB, ~614 GB/s); see
[The M5 Max](#the-m5-max-128-gb).

## Findings

### The whole picture

Quality against decode speed, at a 4,000-token prompt. Up and to the right is
better; bars are 95% confidence intervals.

![Quality vs decode speed](results/2026-10-14/quality-vs-speed.svg)

| Variant | Quality | GSM8K | MMLU | Decode | TTFT | Answer¹ |
|---|---|---|---|---|---|---|
| `gpt-oss-20b@mxfp4` (MoE)² | 86.9% | 93.2% | 83.8% | **78.0** | 7.2 s | 13.6 s |
| `35b-a3b@4bit` (MoE) | 88.1% | 96.8% | 83.8% | 67.3 | **5.7 s** | **13.1 s** |
| `35b-a3b@8bit` (MoE) | 88.5% | 96.0% | 84.8% | 53.4 | 5.7 s | 15.1 s |
| Apple on-device | 68.4% | 80.8% | 62.2% | 27.5 | 5.8 s | 24.0 s |
| `3.6-27b@4bit` | **89.6%** | 96.4% | **86.2%** | 18.5 | 36.6 s | 63.7 s |
| `3.8-27b@4bit` | 84.5% | 96.0% | 78.8% | 18.5 | 37.1 s | 64.1 s |
| `3.6-27b@8bit` | 89.5% | 96.8% | 85.8% | 9.9 | 36.6 s | 87.1 s |
| `3.8-27b@8bit` | 86.3% | 96.0% | 81.4% | 10.0 | 36.6 s | 86.6 s |

¹ Time to a finished 500-token answer: `ttft + 500/decode`. Normalised rather
than measured directly, because the models do not agree on when to stop — see
[Caveats](#caveats).

² Measured at low reasoning effort, not with reasoning off: gpt-oss cannot stop
reasoning. Its nearest equivalent to the other rows, not the same measurement —
see [gpt-oss-20b](#gpt-oss-20b-the-concise-one).

**Among the Qwen builds, `35b-a3b@4bit` wins on every axis that matters.** It is
within 1.5 points of the best quality score on the board while being 3.6×
faster to decode and 6.4× faster to first token. `gpt-oss-20b` decodes faster
still and ties it on the composite, but it is behind on GSM8K and on prefill. The only variant that beats it on quality, `3.6-27b@4bit`,
takes **63.7 s to produce an answer where the MoE takes 13.1 s** — and buys 1.5
points of composite for that, which is inside the confidence interval.

### 8-bit buys nothing

Three models, each built at both precisions, 500 MMLU items apiece:

| Model | 4-bit MMLU | 8-bit MMLU | Δ |
|---|---|---|---|
| `3.6-27b` | 86.2% | 85.8% | −0.4 |
| `3.6-35b-a3b` | 83.8% | 84.8% | +1.0 |
| `3.8-27b` | 78.8% | 81.4% | +2.6 |

Pooled across all three — 1,500 items per precision — 8-bit scores **+1.07
points, against a standard error of 1.36.** That is 0.79σ: not distinguishable
from zero. No individual pair reaches significance either, and one goes the
wrong way.

What 8-bit reliably costs is speed: **1.26× slower decode on the MoE, 1.87× on
the dense builds**, with prefill and time-to-first-token unchanged to within a
percent. It also doubles the disk and memory footprint.

An earlier version of this report said the 4-bit/8-bit choice "cannot be settled
on these numbers alone" because the two cost nearly the same energy. It can now
be settled on quality, and the answer is that **there is no measurable quality
reason to prefer 8-bit on this machine.**

### GSM8K is saturated; MMLU is the only axis that discriminates

Every Qwen build scores **96.0–96.8%** on GSM8K — a 0.8-point spread across six
variants spanning two model generations, two architectures and two precisions.
The task cannot tell them apart.

MMLU spreads them over 7.4 points, and every conclusion about relative quality
in this report rests on it. A benchmark that reported only GSM8K would conclude
all six builds are identical.

This was nearly missed. At a 512-token generation cap the same six builds
appeared to range 91.2–94.4%, and the differences tracked **how often a model
ran past the cap** rather than whether it got the answer right: truncated items
graded 0–22% correct, untruncated ones 98%. Raising the cap to 1,536 and
re-grading only the truncated items moved `3.8-27b@4bit` by 4.8 points and
collapsed the apparent spread. The metric had been ranking verbosity.

### Coding: the token budget is the finding, and the dense build wins

175 LiveCodeBench problems (AtCoder and LeetCode, Jan–Apr 2025), graded by
running the generated program against ~40 hidden tests each; a problem scores
only if every test passes. Reasoning mode off, as everywhere else here.

| Variant | 4k budget | 16k budget | Median answer @16k | Median wait |
|---|---|---|---|---|
| `3.6-27b@4bit` (dense) | 41.7% | **60.6%** | 5,172 tok | 281 s |
| `35b-a3b@8bit` (MoE) | 38.9% | 54.9% | 4,837 tok | 98 s |
| `3.8-27b@4bit` (dense) | 38.3% | 53.1% | 3,515 tok | 191 s |
| `35b-a3b@4bit` (MoE) | 36.0% | 50.9% | 4,106 tok | 63 s |
| `gpt-oss-20b@mxfp4` (MoE, low reasoning) | **49.7%** | 49.7%³ | **709 tok** | **13 s** |
| Apple on-device | 16.6% | — | — | — |

³ No gpt-oss answer reached the 4k cap, so a 16k run would return the same
answers; this is the 4k score carried across, not a separate run.

**At 4,096 tokens the benchmark mostly measures answer length.** Half of every
Qwen build's answers hit the cap before a line of code appeared, and at that
budget no two Qwen variants can be told apart. The cut-offs are not degenerate
loops: 1 of 358 repeats itself. The model works the problem through in prose
and runs out of room.

Re-running only the cut-off items under a 16k cap — equivalent to a full 16k
run at temperature 0 — is worth **+14.9 to +18.9 points** to every build. A
budget change is worth three times the spread between the variants, and it is
the single largest effect measured anywhere in this report.

**16k is still not enough for the hard problems.** Every build still loses
26–38 of the 80 hard problems to truncation, and the retried MoE answers came
back at a median of 15,892 tokens against a 16,384 cap. Whatever ceiling these
builds are given on a hard problem, they fill it. That is a real cost, not an
artefact: a cut-off 16k answer took a median of 4.4 minutes on the *fastest*
build here and returned nothing usable.

**`3.6-27b@4bit` is meaningfully better at code — the first architecture
difference in this report that survives a significance test.** On the same 175
problems at 16k it wins 27 problems the MoE 4-bit loses and loses only 10 the
MoE wins (exact paired p=0.0076). The margin is on the hard end: 29 of 80 hard
problems against the MoE's 19. It also leads `3.8-27b@4bit` 27–14 (p=0.060),
which agrees in direction with the MMLU regression.

Against the *8-bit* MoE the dense lead is 23–13 and not significant (p=0.13),
so the honest ranking is `3.6-27b@4bit` ahead of the 4-bit MoE, with the 8-bit
MoE in between.

**Quantization still buys nothing, now on an unsaturated task.** At 16k the
8-bit MoE wins 20 problems the 4-bit loses and loses 13 (p=0.30). MMLU said
the same thing at 88% and this says it at 51–55%, where there is plenty of room
to be wrong in.

**What it costs to have the better coder.** The dense build's 10-point lead is
paid for at 281 s per problem against the MoE's 63 s — and grading all 175
problems took **19.3 GPU-hours on the dense build against 5.4 on the MoE**.
Per problem solved, the MoE is still roughly 3× cheaper.

**Apple's model is not a coding tool.** 16.6%, almost entirely easy problems
(24 of 43 easy, 5 of 132 medium-and-hard). It never truncates because it does
not attempt the long reasoning the Qwen builds do.

Contamination caveat: LiveCodeBench stopped publishing after these problems,
all of which predate every model measured here, so these numbers are not
comparable with published LiveCodeBench scores. Between the builds on this
machine the comparison is fair — they all faced the same 175 problems.

### gpt-oss-20b: the concise one

OpenAI's `gpt-oss-20b` is a MoE (21B total, 3.6B active) shipped with its
expert weights in MXFP4, a 4-bit format; this is LM Studio's MLX build. It
cannot switch reasoning off, so it ran at `reasoning_effort: low`, the least
it does. Qwen ran with reasoning off. The comparison is the nearest available,
not like for like.

**On knowledge it is a tie; on arithmetic it is measurably behind.** MMLU
83.8%, identical to the 4-bit MoE and 37–37 on paired items. GSM8K 93.2%
against Qwen's 96.0–96.8%: on paired items the 4-bit MoE wins 11 to 2
(p=0.022) and the dense `3.6-27b@4bit` 9 to 1 (p=0.021). None of its 17 misses
were truncated or misparsed — they are wrong sums, plus one answer given in
cents where dollars were asked for. So GSM8K, saturated across every Qwen
build, does separate a different model family.

**On code it is the best answer per token on the board.** 49.7% with a median
answer of 709 tokens — about 420 of them reasoning — where the Qwen builds
write 3,500–5,200. Not one of its 175 answers reached the 4k cap, so the budget
finding above does not apply to it:

- **At 4k it beats every Qwen build**, by 23–9 paired problems against the
  dense `3.6-27b@4bit` (p=0.020) and 28–4 against the 4-bit MoE (p<0.001).
  That is the budget, not ability: Qwen at 4k is mostly cut off.
- **At 16k it ties the MoE and trails the dense build.** 18–20 against the
  4-bit MoE (p=0.87), and 8–27 against `3.6-27b@4bit` (p=0.002). Its hard-problem
  count, 17 of 80, is the MoE's (19), not the dense build's (29).
- **It is by far the cheapest.** Median wait 13 s a problem against 63 s for
  the MoE and 281 s for the dense build. Grading all 175 took **0.82 GPU-hours,
  against 5.4 for the MoE and 19.3 for the dense build** — about 34 s per
  problem solved, against ~3.6 min and ~11 min.

**Speed:** 78.0 tok/s decode at a 4k prompt, 16% faster than the 4-bit MoE,
and 85.6 on a short prompt. Prefill is about 20% slower throughout (432 against
572 tok/s at 4k), so its first token comes later, and by a 16k prompt its
decode (53.1) falls behind the MoE's (59.0).

### Qwen3.8-27B is a quality regression on this machine

At matched parameter count, precision, runtime and prompt:

| | `3.6-27b` | `3.8-27b` | Δ |
|---|---|---|---|
| MMLU @ 4-bit | 86.2% | 78.8% | **−7.4** |
| MMLU @ 8-bit | 85.8% | 81.4% | **−4.4** |
| Composite @ 4-bit | 89.6% | 84.5% | −5.1 |
| GSM8K (either) | 96.4–96.8% | 96.0% | ~0 |

The 4-bit gap is ~3.1 standard errors (p≈0.002). It holds at both precisions and
survives the truncation fix, and MMLU answers are two tokens long so no
generation-length artefact can explain it. Decode and prefill are identical
between the two generations to within 1%.

**This does not contradict the earlier "3.8 matches 3.6" finding — it qualifies
it.** That was a statement about decode speed, and it still holds exactly. It
was never a statement about quality, and read as a general endorsement it would
be wrong: on knowledge recall the newer generation is meaningfully behind here.

### Apple's on-device model is a different point on the curve, not a worse Qwen

`fm` scores **68.4%** composite against 84.5–89.6% for the Qwen builds — roughly
20 points back, and the gap is wider on knowledge (62.2% MMLU) than on reasoning
(80.8% GSM8K). Its weakest subjects are what you would expect of a small model:
`global_facts` 12.5%, `abstract_algebra` 22.2%, `college_physics` 25.0%.

But it is not slow, and it is not big:

- **27.5 tok/s decode at a 4k prompt**, 50 tok/s on a short one — between the
  dense 27B builds and the MoE, and it reaches first token in 5.8 s where the
  dense builds need 36.6 s.
- **No model to download, load or hold resident.** The dense builds occupy
  16–37 GB of unified memory; `fm` is already there.
- **A 4,096-token context**, which rules it out for long-document work entirely.

For short prompts where the answer does not hinge on recall, it is the cheapest
thing on the machine by a wide margin. For anything needing breadth of knowledge
or more than ~3k tokens of context, it is not a candidate.

### Architecture beats every other lever

At a 4,000-token prompt, MoE 4-bit against the best dense build:

| | Dense `3.6-27b@4bit` | MoE `35b-a3b@4bit` | ratio |
|---|---|---|---|
| Decode | 18.5 tok/s | 67.3 tok/s | **3.6×** |
| Prefill | 89 tok/s | 572 tok/s | **6.4×** |
| TTFT | 36.6 s | 5.7 s | **6.4×** |
| Answer (500 tok) | 63.7 s | 13.1 s | **4.9×** |
| Quality | 89.6% | 88.1% | 0.98× |

Activating ~3B of 35B parameters means less work per token, not merely less
waiting on memory, so the gain shows up in prefill (compute-bound) as strongly
as in decode (memory-bound). Quantization, by contrast, only ever moves decode.

The 1.5-point quality difference is inside the interval. The 4.9× latency
difference is not.

**This holds for knowledge work and fails for code.** The quality row above is
the GSM8K+MMLU composite, where the two are indistinguishable. On
LiveCodeBench the same dense build beats this MoE by 9.7 points, 27 problems
to 10 on paired items (p=0.008) — the one place in this report where an
architecture difference in *quality* survives a significance test. Read this
table as "architecture beats every other lever on latency, and on quality
everywhere except code".

### Power, briefly

Measured 2026-08-03 with `powermetrics`, and unchanged by this round's work.
Two results, both still standing:

- **Quantization is energy-neutral.** Going to 4-bit makes decode substantially
  faster, but power rises almost in proportion, so watt-hours per token barely
  move (0.99× dense, 1.07× MoE). Choosing a precision costs latency, not
  electricity.
- **Architecture is where the efficiency is.** MoE 4-bit against dense 4-bit:
  2920 vs 418 tokens/Wh, a **7×** gap — double the throughput gain, because the
  MoE is faster *and* draws less (37.0 W vs 46.4 W).

Power draw also scales with prompt length (MoE 4-bit: 23.7 W → 44.3 W from the
shortest prompt to the longest); idle baseline was 1.9–3.2 W.

None of this changes a decision. The energy differences either vanish
(quantization) or point the same way as the latency differences (architecture),
so the practical advice is identical whether or not you care about watts.

### Disk location is a non-issue

Measured 2026-08-19, `qwen3.8-27b` MLX 4-bit (14.98 GiB), internal NVMe vs a
USB SSD (`ext1`). The disk speeds first reported here, 6.60 and 3.46 GB/s, were
cache-inflated. Re-measured 2026-12-04 on the M5 Ultra: internal 9.5 GB/s,
`ext1` ~0.92 GB/s, the ceiling of its 10 Gb/s USB link (0.6–0.7 GB/s for one sequential reader). See `results/2026-08-19/external-disk.md`.

| Location | Cold load | Decode | Prefill | TTFT |
|---|---|---|---|---|
| Internal | 18.4 s | 18.4 tok/s | 88 | 29.68 s |
| `ext1` | 24 s | 18.5 tok/s | 89 | 29.10 s |

Once loaded the disk is irrelevant — weights live in unified memory and every
inference metric is identical within noise. Cold load is 1.3× slower, far less
than the raw disk gap, because loading is mostly MLX setup and GPU
upload rather than I/O: internal cold (18.4 s) and internal *warm* (18.1 s)
differ by 0.3 s, so the read is ~2% of the total. Practical cost on the M1 Max:
**~6 s per cold load, once per model per session.** At `ext1`'s real
0.6–0.7 GB/s on the M5 Ultra, the read alone for 15 GB is 20–25 s, so that
figure is a lower bound there.

## Practical takeaways

- **`35b-a3b@4bit` is the default for everything except code.** It is the
  fastest and most energy-efficient, and on GSM8K+MMLU it is within 1.5 points
  of the best score measured, inside the noise.
- **Reach for `3.6-27b@4bit` when the task is code.** It solves 60.6% of
  LiveCodeBench against the MoE's 50.9% — 27 problems to 10 head-to-head,
  p=0.008 — and that gap is real in a way the composite's 1.5 points never
  was. It costs 4.5× the wait per problem (281 s against 63 s), so the MoE
  remains roughly 3× cheaper per problem *solved*; pick the dense build when
  getting the answer matters more than getting it soon.
- **Reach for `gpt-oss-20b` when answers should be short and cheap.** It ties
  the MoE on MMLU and on LiveCodeBench at 16k, decodes 16% faster, and solves a
  coding problem in a fifth of the MoE's time because it does not ramble. It
  is measurably weaker at arithmetic (GSM8K −3.6 points, p=0.02), slower to
  first token, and falls behind on decode at very long prompts. It cannot turn
  reasoning off, so every answer carries a few hundred tokens of it.
- **Do not use 8-bit.** It buys +1.07 MMLU points at 0.79σ — indistinguishable
  from zero — and costs 1.26–1.87× decode speed plus double the footprint. The
  earlier "8-bit is nearly free in energy terms" is true and no longer relevant:
  it is free in energy and expensive in time, for nothing.
- **Prefer 3.6 over 3.8 at 27B.** Same speed, 4.4–7.4 points worse on MMLU.
- **Give code a big budget, and expect to pay for it.** Going from a 4k to a
  16k cap is worth +14.9 to +18.9 points on LiveCodeBench — three times the
  spread between variants, and the largest single effect in this report. Even
  at 16k these builds fill whatever ceiling they are given on hard problems, so
  budget for long answers or accept that hard problems return nothing.
- **Outside code, the dense builds are still hard to justify.** On
  GSM8K+MMLU `3.6-27b@4bit` leads by 1.5 points, inside the interval, paid for
  with 6.4× the time to first token.
- **Apple's `fm` is worth reaching for on short prompts.** Nothing to load,
  nothing resident, first token in under a second on a short prompt. Not for
  knowledge-heavy work, and useless past ~3k tokens of context.
- **Keep models on whatever disk is convenient.** Costs ~6 s per cold load and
  nothing thereafter.
- **For the hard-model slot, DeepSeek V4.1 at low reasoning effort beats Flash-Next
  Q8** (MMLU 89.4 against 83.0, code 85.7 against 68.6), and is faster, but needs
  about 200 GB and scales poorly under concurrency. With reasoning off the two
  are tied on GSM8K and MMLU and Flash-Next leads on code. See 2026-12-14.

## The M5 Max, 128 GB

Everything above was measured on the M1 Max. On 2026-11-04 the same matrix ran
on a MacBook Pro M5 Max (40-core GPU, 128 GB, ~614 GB/s), plus Qwen3.8
Flash-Next (125B-A6B MoE), which the M1 could not hold, under two engines.
Every result row now records `machine`, `engine` and `temp`; the dashboard
splits on all three.

### Decode tracks bandwidth; prefill is the win

4,000-token prompt, 16,000 in parentheses, M5 against M1:

| Variant | Decode | × | Prefill | × |
|---|---|---|---|---|
| `gpt-oss-20b@mxfp4` | 151 (135) | 1.9 (2.5) | 3,669 (5,080) | 8.5 (10.7) |
| `35b-a3b@4bit` | 137 (129) | 2.0 (2.2) | 5,045 (5,047) | 8.8 (8.7) |
| `3.6-27b@4bit` | 32.6 (31.1) | 1.8 | 969 (975) | 10.9 (11.2) |
| `3.8-27b@4bit` | 32.4 (30.9) | 1.8 | 980 (981) | 11.1 (11.2) |
| `3.6-27b@8bit` | 18.2 (17.6) | 1.8 | 871 (915) | 9.8 (10.5) |
| `3.8-27b@8bit` | 18.1 (17.7) | 1.8 | 899 (921) | 10.1 (10.6) |
| Apple on-device | 33.2 | 1.2 | 1,166 | 2.5 |

Decode rose 1.8–2.2× on every GPU build, which is the bandwidth ratio (614
against ~400 GB/s) and a little more at long context. Prefill rose 9–11×, the
M5's per-core Neural Accelerators doing exactly what the reviews said. For an
agent that is the number that matters: a 16k prompt on 27B dense went from
148 s to 13 s. Apple's model, which does not run on the GPU, gained 1.2× and
2.5×, confirming where the speedup lives. Dense 27B at 8-bit is 18 tok/s and
still not worth it; 4-bit at 32 is the practical dense build, as on the M1.

### Flash-Next: an MTPLX model, not an LM Studio one

Qwen3.8 Flash-Next is the best-scoring open coding model that fits 128 GB
(62.5% SWE-bench Pro at full precision). Same machine, flat 4-bit weights,
temperature 0:

| Prompt | LM Studio decode | MTPLX decode | × | LM Studio prefill | MTPLX prefill |
|---|---|---|---|---|---|
| short | 26 | 86 | 3.3 | — | — |
| 1,000 | 25 | 83 | 3.3 | 629 | 1,408 |
| 4,000 | 23 | 70 | 3.0 | 818 | 1,911 |
| 16,000 | failed | 64 | — | — | 1,980 |

[MTPLX][mtplx] drafts with the model's own multi-token-prediction head and is
3× faster on decode and 2.2× on prefill. That is more than its own "2–3×"
claim, which says part of the gap is LM Studio's side: its Flash-Next support
is tagged `qwen4_exp`, it loads the whole 111 GB pack including the 32 GB
n-gram table (104 GiB resident, 1 GB free), decodes slower than 27B dense,
and its 16k row returned no tokens at all. On this machine today, Flash-Next
runs under MTPLX or not usefully at all.

Within MTPLX, the published numbers are short-prompt numbers. Decode is
100–135 tok/s with no context and 65–80 with 1k–16k of it, on both builds, at
both temperatures (0 and 0.6, within noise of each other — consistent with the
engine's "exact at any temperature" design). Bare Speed (flat 4-bit, 78 GiB
peak, built for 96 GB Macs) and Optimized Speed (4-bit experts, 8-bit
attention, 87 GiB) are a wash on speed; Optimized is the higher-quality build
and the one to run. Plan on ~70 tok/s with a loaded context, which is still
2–2.5× the 27B dense's 32 on a model that scores higher.

### Memory is the ceiling

Flash-Next on either engine leaves 1–6 GB free of 128. That is the pack plus
the n-gram table in page cache; it is why the LM Studio 16k row died, and it
rules out keeping 27B resident alongside. A 96 GB Mac would not run this model
at all. The Max over the Ultra was argued on capacity, and this is the model
that proves it.

### DwarfStar: 2-bit Flash-Next loses nothing measurable

[DwarfStar (ds4)][ds4], antirez's C inference engine, ships its own GGUF
packs of Flash-Next: Q2 (imatrix IQ2_XXS/Q2_K experts, 41.7 GiB resident) and
Q4 (Q4_K/MXFP4 experts, 69.7 GiB). Both keep the 95 GiB n-gram table on SSD
and read rows on demand. The question was whether 2-bit experts cost enough
quality to matter, because 42 GiB resident is the difference between
Flash-Next alone and Flash-Next with room to spare.

Quality on the fixed 750-item set, no-think, and LiveCodeBench at a 4k budget:

| Build | Resident | GSM8K | MMLU | Composite | LiveCodeBench 4k |
|---|---|---|---|---|---|
| ds4 Q4_K | 70 GiB | 97.6% | 84.8% | **89.1%** [86.6–91.1] | — |
| ds4 IQ2_XXS | 42 GiB | 98.0% | 82.4% | 87.6% [85.0–89.8] | **54.3%** (71 truncated) |
| MTPLX 4-bit dyn | 87 GiB | 96.8% | 81.2% | 86.4% [83.8–88.7] | 45.7% (93 truncated) |

The three composites sit inside each other's intervals. Q4 over Q2 is +1.5,
in the expected direction and inside the noise; the 2-bit pack is not
measurably worse than either 4-bit on knowledge or arithmetic. On code the
headline gap runs the other way, and it is entirely truncation: MTPLX's
answers hit the 4k ceiling on 93 problems against ds4's 71 (median
completion 4,096 tokens against 2,475), and on the 75 problems both finished
within budget they score 72 and 71. That is a difference in how long the
two routes talk, not in what the weights know; the 16k re-run of the
truncated answers would settle it, and is the next run.

Speed on ds4, temperature 0 (decode; prefill in parentheses):

| Prompt | Q2 | Q2 `--mtp` | Q4 | Q4 `--mtp` |
|---|---|---|---|---|
| short | 60 | 79 | 57 | 75 |
| 1,000 | 59 (1,050) | 73 (1,060) | 57 (1,112) | 68 (1,118) |
| 4,000 | 57 (1,313) | 71 (1,323) | 56 (1,306) | 67 (1,262) |
| 16,000 | 57 (1,492) | 72 (1,516) | 55 (1,483) | 68 (1,483) |

Flat across context, unlike MTPLX, and Q2 is only 4% faster than Q4: on ds4
the 2-bit pack buys memory, not speed. With `--mtp` (its speculative decoding
off the model's own MTP head) it reaches 71 tok/s at a 4k prompt, level with
MTPLX's 4-bit at the same prompt, with half the memory resident.

So, on this machine, the Flash-Next ranking is: ds4 Q2 with `--mtp` for
headroom at no measured quality cost; ds4 Q4 when the 28 GiB is spare, for
the best measured quality (it matches Qwen3.6-27B's 89.6% on this set at
twice the decode speed); MTPLX when its client integrations matter more than
the memory. LM Studio is not in the running for this model.

DwarfStar's own [hardware guide][ds4-hw] ranks this machine differently.
For the 128 GB tier it says: "DeepSeek V4 Flash Q2 is the baseline. At
128 GB, GLM 5.3 Flash Q2 (with a modest context) and Qwen3.8 Q4 also fit;
DeepSeek V4.1 Q2 streams its experts from the SSD." Qwen3.8 Q2 is its pick
for the 64 GB tier, not this one. Its DeepSeek number for an M5 Max with
128 GB is 34.4 tok/s decode and 557 tok/s prefill at 32K context, with
81 GiB resident. So ds4 would spend the memory on a bigger model at half the
speed; this writeup spends it on headroom. The difference is that DeepSeek
V4 Flash's 2-bit quality is unmeasured here (Unsloth's KL figures for that
pack are in [m5-ultra-models.md][m5-models]), while Qwen3.8 Q2's is now
measured and clean. Running the same 750 items and LiveCodeBench against ds4's
DeepSeek V4 Flash Q2 is the run that would settle whose ranking is right.

Caveats specific to this comparison: the no-think route differs by engine
(ds4's `-no-think` model alias, MTPLX's `--reasoning off` plus an empty
think prefill), ds4 is beta, and the 1–2 point composite differences are
below what 750 items resolve.

[ds4]: https://github.com/antirez/ds4
[ds4-hw]: https://dwarfstar.sh/hardware
[m5-models]: m5-ultra-models.md

### Takeaways

- **Flash-Next on ds4 Q2 with `--mtp` is the daily driver.** ~71 tok/s with
  context, 42 GiB resident, no measured quality loss against 4-bit, and 80 GB
  left for context or a second model. ds4 Q4 when the memory is spare; MTPLX
  (~70 tok/s, 87 GiB) when its integrations matter.
- **Everything measured on the M1 is simply ~2× decode and ~10× prefill here**,
  with the same quality ordering, so the M1 takeaways above still hold for
  the LM Studio builds.
- **Not measured yet:** the 16k re-run of the truncated code answers (the
  fair ds4-vs-MTPLX code score), whether MTPLX's output matches a plain run
  of the same weights, what raising `iogpu.wired_limit_mb` buys at long
  context, DeepSeek V4 Flash Q2 on ds4, and, above all of those, what any
  engine does with two or more requests in flight: nothing here has
  measured concurrency, and it is the problem the current setup has. The
  queue, with cost and commands for each, is the `experiments` list in
  [options.json][options], shown on the dashboard's Configurations tab.

[mtplx]: https://github.com/youssofal/MTPLX
[options]: options.json

## Methodology notes

- **Quality is measured here, not cited.** 250 GSM8K items (numeric answer) and
  500 MMLU items (4-way multiple choice, sampled evenly across all 57 subjects),
  drawn once with a fixed seed into `quality/items.jsonl`. Published scores
  describe a model at full precision on someone else's hardware; these are the
  4- and 8-bit MLX builds actually serving localhost.
- **Reasoning mode is off.** Qwen3.x thinks by default, which costs 300+ tokens
  on a multiple-choice item, makes the run ~10× longer, and makes comparison
  against Apple's non-reasoning model meaningless. LM Studio honours neither
  `/no_think` nor `chat_template_kwargs`, but does honour an assistant prefill
  of an empty `<think></think>` block. Scores in this report are no-think and
  are not comparable to reasoning-mode scores — except gpt-oss, which cannot
  stop reasoning and ran at `reasoning_effort: low` (mode `effort-low`). Its
  MMLU budget is 1,024 tokens rather than 8, because it reasons before giving
  the letter; GSM8K and code keep the same budgets as everyone else.
- **Percentages carry Wilson intervals**, which behave at the boundaries where
  the normal approximation does not. At 750 items that is roughly ±3 points, so
  differences smaller than that are not differences.
- **Latency is measured at the socket** as well as read from the server's
  counters, because `fm serve` reports no token usage at all and only a
  client-side clock means the same thing for both backends.
- **KV cache is defeated per run.** LM Studio reuses cached prefixes across
  requests — an identical repeated prompt prefills 11.6× faster — so every
  prompt body is seeded from a per-run nonce.
- **Warm-up runs until the rate stops climbing**, against a token budget rather
  than a request count. See the caveat below.
- Energy is attributed from a `powermetrics` log with a 10 s guard band, using
  the 25th percentile of out-of-window samples as the idle floor rather than the
  mean, because model loading falls in those gaps.

### Five ways this benchmark quietly lied

Every one of these produced a plausible wrong number rather than an error, and
each is now guarded:

1. **LM Studio serves a different model than you asked for.** Request a variant
   that is not on disk — `qwen3.8-27b@q4_k_m`, since that GGUF build was
   deleted — and it answers with whichever model happens to be resident,
   reporting that model's id and nothing else to mark the substitution. Both
   tools now check the served id against the requested one.
2. **Streamed responses carry no token counts** unless `stream_options:
   {include_usage: true}` is passed, and reasoning models stream their output as
   `reasoning_content` rather than `content`. Together these produced a
   throughput matrix in which every Qwen row was silently empty.
3. **A generation cap measures verbosity.** At 512 tokens, GSM8K scores tracked
   truncation rate rather than correctness (see above).
4. **One warm-up run is not enough for a large model.** Warm-up was counting
   requests, but the ramp is measured in generated tokens: the 37.75 GB MoE
   reported 7.7 tok/s after three stable-looking runs and 52 tok/s once actually
   warm. It now warms against a 24,000-token budget and reports when the budget
   ran out while the rate was still climbing.
5. **A prompt that lets one model stop early.** "Reply with a single short
   sentence" produced 255 tokens from Qwen (which ignored it) and 15 from Apple's
   model (which obeyed), so decode rate was being compared over a 24-second
   window against a 0.17-second one. The prompt now demands a long answer.

`fm serve` adds two of its own: it **overflows its 4,096-token context
silently** (HTTP 200, well-formed, entirely empty — measured boundary 3,765
tokens fine, 4,376 nothing), and it **ignores `max_tokens`**.

## Caveats

- **Quality here is two tasks, not a general claim.** GSM8K and MMLU say nothing
  about code, long-context work, instruction-following, or writing quality. A
  model that is 7 points better on MMLU is better at MMLU.
- **GSM8K no longer discriminates** between the Qwen builds at all, so among
  them the composite score is mostly MMLU wearing a disguise. Read the MMLU
  column. It does separate gpt-oss, by 3.6 points.
- **gpt-oss's scores are low-effort reasoning, not no-think.** It does a few
  hundred tokens more work per item than the Qwen builds, which may flatter its
  quality relative to theirs. There is no way to measure it with reasoning off.
- **"Time to a finished answer" is normalised, not measured.** The models do not
  agree on when to stop — Qwen runs to the 256-token cap, `fm` ignores the cap
  and wrote 1,026–1,492 tokens — so raw totals are not comparable. The figure is
  `ttft + 500/decode`, which is honest about the rate but assumes a fixed answer
  length.
- **Prompts of the same nominal size are not the same size in tokens across
  backends**, because the builder sizes by characters and the tokenizers differ:
  the "4000tok" row is 3,241 tokens for Qwen and 2,705 for `fm`. Rate metrics
  are unaffected; raw TTFT across backends carries this caveat.
- **An unexplained 5× slowdown was observed and not root-caused.** Between
  benchmark runs, the 37.75 GB MoE measured 8–12 tok/s on repeated clean loads,
  against 41.9 tok/s earlier the same day and 53.4 tok/s in the final controlled
  matrix. Free memory was near zero and compressed memory had grown from 2.7 GB
  to 11.8 GB over the session, but swap and compressor deltas were flat during
  the slow runs, so memory pressure is suspected and unproven. Every throughput
  row now records free memory either side of its timing; on healthy runs that
  figure is also near zero, so it does not discriminate. The matrix numbers were
  taken under controlled conditions and match historical measurements, but this
  is a known unexplained instability on this machine.
- **The 8-bit dense builds were never graded on code**, at either budget. They
  are the slowest variants here, ~7 h per pass at 4k and more at 16k, and
  quantization has now shown no quality effect three times — MMLU (0.79σ),
  code at 4k (p=0.45) and code at 16k (p=0.30). The coding ranking is
  therefore over four builds, not six.
- **Power is SoC package only** (CPU + GPU + ANE) — excludes DRAM, PSU losses,
  and the rest of the machine. Treat it as a floor on wall draw.
- `qwen3.8-27b@q4_k_m` (llama.cpp GGUF) is **no longer on disk** and could not
  be re-measured. Its 2026-08-14 numbers survive in the Log only.
- The disk experiment's cold-load figures are a single measurement per location,
  and it ran with another workload sharing the LM Studio server.

## What this cost

Energy was measured only for the 2026-08-03 matrix: **21.2 Wh above idle**, or
about **$0.007** at $0.32/kWh — two-thirds of a cent, 87% of it the two dense
variants. The larger cost of this round was time, not electricity: roughly 20
machine-hours of grading and timing.

An earlier version of this report estimated energy from assumed wall draw (85 W)
and put a comparable workload near 60 Wh. The measurement came in **2.7× lower**.
The assumption was wrong twice over: sustained draw is far below peak, and on a
machine left powered on all day the relevant quantity is the increment over
idle, not total draw.

## Log

### 2026-08-03 — Qwen3.6 MoE vs dense, full matrix

Compared `qwen3.6-35b-a3b` (MoE, ~3B active) against `qwen3.6-27b` (dense) at
4-bit and 8-bit, across four prompt lengths (30 to 12,853 tokens), measuring
decode/prefill throughput and power via `powermetrics`. Raw data in
`results/2026-08-03/`.

Learned: architecture (MoE vs dense) drives a 7× energy-per-token difference,
while quantization (4-bit vs 8-bit) is roughly energy-neutral and only trades
latency. Power draw scales with prompt length in every variant. MoE 4-bit is
the clear default.

### 2026-08-14 — Addendum: Qwen3.8-27B (GGUF Q4_K_M), throughput only

Benchmarked `qwen/qwen3.8-27b` as a llama.cpp GGUF build, same machine and
settings as above, but no power sampler running. Raw data in
`results/2026-08-14/`.

Learned: decode looked ~45% slower and prefill ~35% faster than the MLX 4-bit
dense 3.6 build. At the time this read as a model-generation regression on
decode. It was later shown (2026-08-19) to be a runtime artifact — GGUF vs
MLX — not a property of Qwen3.8 itself.

### 2026-08-19 — Internal vs external (USB) disk for model storage

Measured cold/warm load time and inference throughput for `qwen/qwen3.8-27b`
MLX 4-bit from internal NVMe vs a USB-attached SSD (`ext1`; the 3.46 GB/s
first reported was cache-inflated, see the 2026-12-04 correction). Raw data and full write-up in `results/2026-08-19/external-disk.md`.

Learned two things: (1) disk location is irrelevant to inference once a model
is loaded, and costs only ~6 s extra on cold load with this disk on the M1 Max
(loading there is mostly MLX setup/GPU upload, not I/O); (2) as a side effect of using an MLX build of 3.8-27b for
this test, resolved the 2026-08-14 addendum's apparent decode regression —
it was the GGUF runtime, not the model.

### 2026-09-14 — Quality, latency, and Apple's on-device model

The first round with a quality axis. Built `quality-bench` (250 GSM8K + 500
MMLU, fixed seed, auto-graded, Wilson intervals) and graded all six Qwen
variants — three models × two precisions — plus Apple's on-device Foundation
Model via `fm serve` on macOS 27. Re-ran the throughput matrix with client-side
latency so the two backends could be compared on one clock. Raw data in
`results/2026-09-14/`.

Learned: 8-bit buys no measurable quality (+1.07 MMLU points pooled over 1,500
items per precision, 0.79σ) while costing 1.26–1.87× decode — so the
4-bit/8-bit question the 2026-08-03 round left open is now closed. GSM8K is
saturated across all six builds and only MMLU discriminates. Qwen3.8-27B is
4.4–7.4 MMLU points behind Qwen3.6-27B at matched size and precision, which
qualifies the 2026-08-19 "3.8 matches 3.6" result as a statement about speed
only. Apple's model is ~20 points behind on quality but decode-competitive with
a 4,096-token context and no memory footprint.

Also learned how many ways a benchmark can report a confident wrong number —
five distinct silent failures, listed under Methodology. The most expensive was
a 512-token generation cap that made the scores rank verbosity instead of
correctness.

### 2026-09-17 — Coding quality: LiveCodeBench

Added a third `quality-bench` task: 175 LiveCodeBench v6 problems, graded by
running the program against every hidden test under `sandbox-exec` (no
network, writes confined to a scratch dir, 6 s per test). All five variants at
a 4,096-token budget, then every Qwen build's truncated answers re-run at
16,384 — the dense pair over nine nightly midnight-06:00 windows, finishing
2026-09-26. Raw data in `results/2026-09-17/`.

Learned that the token budget dominates everything: at 4k half the answers are
cut off before any code appears and no two Qwen builds separate, and moving to
16k is worth +14.9 to +18.9 points to every build — three times the spread
between the builds themselves. Even at 16k the hard problems fill the cap.

With that confound removed, `3.6-27b@4bit` is a genuinely better coder than the
4-bit MoE: 60.6% against 50.9%, 27 paired wins to 10, p=0.008. That is the only
architecture difference in *quality* here that reaches significance, and it
qualifies "architecture beats every other lever" and the blanket MoE
recommendation — both of which were drawn from knowledge tasks. Quantization
again shows nothing (p=0.30), this time on a task at 51–55% rather than 88%.
Apple's model manages 16.6%, almost all easy problems.

A Codex review caught three grader defects mid-run: functional answers compared
with strict equality (a binary search returning 0.9999999999999999 for 1.0
scored wrong — 3 verdicts flipped on regrade), a flat 1e-6 tolerance where one
AtCoder problem demands 1e-8, and an RLIMIT_CPU that covered a whole 40-test
suite rather than one test. Stored answers are kept whole precisely so
`--regrade` can re-judge without regenerating; it took 12 minutes.

The dashboard grew three tabs (quality vs speed, speed by dimension, the
table), with every selection kept in the URL, and marks a score whose
raised-budget run is still in flight as partial rather than final.

### 2026-10-14 — gpt-oss-20b

Added OpenAI's `gpt-oss-20b@mxfp4` (MLX build) to all three benchmarks:
throughput at four prompt sizes, GSM8K+MMLU, and LiveCodeBench at 4k. About
1.5 hours of machine time in all. Raw data in `results/2026-10-14/`.

It cannot turn reasoning off, and the empty-think prefill that silences Qwen
means nothing to its chat format, so `quality-bench` gained an `effort-low`
mode (`reasoning_effort: low`, which LM Studio honours) that is recorded,
joined and labelled separately from `no-think`. The dashboard had been guessing
model attributes from the id and would have filed it as a dense 20B of unknown
precision; `model-facts.json` now records what an id cannot say (MoE, 21B
total, 3.6B active), and MXFP4 counts as 4-bit. `plot-quality-speed` now takes
several results directories, so the chart above spans both dates.

Learned: it ties the 4-bit Qwen MoE on MMLU (83.8%) and on LiveCodeBench at
16k (18–20 paired), trails it on GSM8K (p=0.02), and decodes 16% faster. Its
distinguishing trait is concision: 709-token median code answers, none
truncated at 4k, and a full code pass in 0.82 GPU-hours against 5.4.

### 2026-11-04 — The M5 Max, Flash-Next, and a second engine

First day on the MacBook Pro M5 Max (128 GB). The full matrix (seven LM Studio
variants and Apple's model) at the M1's sizes and runs, ~45 minutes; then
Qwen3.8 Flash-Next under LM Studio (`mlx-community` 4-bit, 111 GB with its
n-gram table) and under MTPLX 2.12.2 (Bare Speed and Optimized Speed, each at
temperature 0 and 0.6). Raw data in `results/2026-11-04/`.

Tooling: every row now records `machine` (chip and RAM from `sysctl`),
`engine`, `temperature` and `gpu_wired_limit_mb`; older rows read as the M1
Max under LM Studio at temperature 0. `lmstudio-bench` and `quality-bench`
accept `<engine>:<model>` for any OpenAI-compatible server (`MTPLX_URL`,
`SPLASH_URL`, ...) and `--label` to file the build under its LM Studio id, so
the two engines line up as one variant. Two bugs surfaced: a variant not on
disk made the warm-up retry for its whole 12-minute budget (now five
retries), and the prompt nonce was identical across invocations, so a server
that stays up between runs (MTPLX) answered the second out of its KV cache —
a 12,918-token prompt "prefilled" in 0.14 s. Nonces are salted per invocation
now and the affected rows were re-run. LM Studio's loading guardrail refused
the 111 GB Flash-Next pack and is off in its settings.

Learned: decode 1.8–2.2× the M1, prefill 9–11×; Flash-Next under MTPLX is 3×
LM Studio on the same weights and ~70 tok/s with a loaded context; the machine
has 1–6 GB free with it resident.

### 2026-11-05 — DwarfStar's 2-bit and 4-bit Flash-Next, overnight

ds4 built from `b3f5018` at `~/src/ds4`, its Q2 (137 GiB) and Q4 (165 GiB)
packs on the internal SSD. Overnight pipeline: GSM8K+MMLU on MTPLX Optimized
(reasoning off), ds4 Q2 and ds4 Q4; speed on both ds4 packs with and without
`--mtp`; LiveCodeBench at 4k on MTPLX and ds4 Q2. About five hours. Raw data
in `results/2026-11-05/`.

Two harness bugs, both now failing loudly: `quality-bench`'s empty-think
assistant prefill is a finished turn to ds4, which then generated
`<|im_start|>user` for all 750 items (the prefill is now per engine, and an
answer of chat-template tokens is an error, not a zero); and the pipeline
killed a subshell instead of the ds4 server, so the `--mtp` run was answered
by the plain one (`exec`). Both runs were redone.

Learned: 2-bit experts cost nothing this set can measure (87.6% against 89.1%
for Q4 and 86.4% for MTPLX's 4-bit, all inside each other's intervals); on
code the 8.6-point gap over MTPLX is answer length and truncation, not
weights (72 against 71 on the problems both finished). ds4 decodes flat
across context, Q2 only 4% faster than Q4, and `--mtp` adds 1.25–1.3×.

Noted from DwarfStar's hardware guide: it recommends DeepSeek V4 Flash Q2
(81 GiB, 34.4 tok/s at 32K on an M5 Max 128 GB) as the baseline for this
tier, with Qwen3.8 Q4 and GLM 5.3 Flash Q2 as the other resident options and
V4.1 Q2 streaming from SSD; Qwen3.8 Q2 is its 64 GB pick. Its DeepSeek quality
at 2-bit is unmeasured here.

### 2026-12-06 to 12-10 — The M5 Ultra's two models, and Splash

Everything moved to LM Studio on the M5 Ultra (256 GB) and to a Thunderbolt SSD
(about 5.9 GB/s against the USB disk's 0.96); ds4 was dropped and its packs
deleted. The two models are Qwen3.8 Flash-Next Q8_0 (Unsloth GGUF, 186 GB, the
hard model) and Qwen4-35B-A3B (the utility model that stays resident). Raw data
in `results/2026-12-06/`, `2026-12-09/` and `2026-12-10/`.

| Model, engine | Decode tok/s at 60 / 900 / 3.3k / 13k tokens | Composite (GSM8K + MMLU) |
|---|---|---|
| Flash-Next Q8_0, llama.cpp | 56 / 54 / 55 / 54 | 87.5% [84.9-89.6] |
| Qwen4-35B-A3B community Q4_K_M, llama.cpp + MTP | 152 / 125 / 120 / 127 | 90.1% [87.8-92.1] |
| Qwen4-35B-A3B Unsloth UD-Q4_K_M, llama.cpp | 96 / 95 / 95 / 93 | 88.0% [85.5-90.1] |
| the same file, Splash 1.8.0 in LM Studio | 476 / 378 / 345 / 330 | 88.7% [86.2-90.7] |
| the same file, standalone `splash serve` | 460 / 346 / 298 / 236 | 89.5% [87.1-91.5] |

LiveCodeBench at 16k, all 175 problems: Flash-Next Q8 68.6% (120 right, 12
truncated, mean 127 s a problem); Qwen4 Unsloth UD on Splash 53.1% (93 right,
62 truncated, 23 s); Qwen4 community Q4_K_M on llama.cpp 50.3% (88 right, 57
truncated, 62 s). The Q8 run first lost 21 problems to dropped connections (19
`RemoteDisconnected`, 2 HTTP 400) and an interim write-up scored those as
wrong; they were retried on resume with the model loaded explicitly and not
JIT, and the final figure has no errors.

Learned:

- **Disk speed changed nothing.** gpt-oss-120b and a Qwen3.6-27B MLX repeat their
  2026-12-04 rows to within 1%; models that load fully into memory do not care.
  Only load time moved (the 186 GB Q8 loads in about 20 s).
- **Splash is 3.5-5x faster than llama.cpp on the same file** for Qwen4-35B-A3B,
  and a 13k-token prompt reaches its first token in 1.6 s against 4.8 s, with no
  accuracy cost (88.7% against 88.0%). Inco lists Flash-Next only as a Q2_0 GGUF
  or 4-bit MLX, so the Q8 stays on llama.cpp. LM Studio needs the DFlash2 draft
  (`incoai/Qwen4-35B-A3B-DFlash2`, 754 MB) in its model library before it will
  offer Splash for a model; the runtime is 1.8.0, and 1.7.4 has no Qwen4.
- **The Unsloth UD file reasons about 75% longer in LM Studio** at
  `reasoning_effort=low` (146-147 tokens against 81-84 for the community file or
  standalone Splash), so 27-32 MMLU answers hit the 1,024-token cap instead of
  10-11, which is most of the three-point gap to 90.1%. It is the file or LM
  Studio's effort handling, not the engine; open.
- **The hard model needs the whole machine.** The 186 GB Q8 fits beside the
  utility model and little else under the loading guardrail (`high`). wrgpt-buddy
  now unloads everything but the utility model before it loads Flash-Next and
  unloads it again after its answer.

Harness bugs: `quality-bench` ran `lms unload --all` before every target. That
discarded a deliberate 32k load of Q8 at 22:00 on 2026-12-09, JIT-reloaded it at
its 262,144-token default (250-270 s a problem against 138 s earlier; cause not
confirmed) and evicted the utility model. It now leaves LM Studio alone when its
target is already resident. A second bug: both engines' quality rows used one
label, so the resume key skipped the second run; give each engine its own output
file. The Qwen4 template rejects the no-think prefill, so it runs at effort low.

### 2026-12-11 — Coverage, long context, and the workhorse move

Finished the code runs and added long-context speed (prompts of 26k, 51k and
102k tokens, two runs each), with Qwen4 resident under Splash and Flash-Next Q8
reloaded at 200k context. Raw data in `results/2026-12-11/`.

| Prompt | Qwen4 UD, Splash: decode, first token | Flash-Next Q8, llama.cpp: decode, first token |
|---|---|---|
| 26k tokens | 214 tok/s, 3.2 s | 52 tok/s, 25 s |
| 51k tokens | 226 tok/s, 6.7 s | 51 tok/s, 51 s |
| 102k tokens | 231 tok/s, 14 s | 48 tok/s, 105 s |

Learned: a full 128k-token Hermes prompt waits about two minutes for its first
token on Flash-Next and about 18 s on Qwen4, which is most of what makes
Samwise feel faster on Qwen4. Splash prefills at about 7,300-7,900 tok/s at these
sizes; llama.cpp on Flash-Next at about 1,000. Loading Q8 explicitly at 32k
context made it no faster than the 262k default (mean 127 s a problem over the
whole set; the slow stretch was long problems, not the setting), so that
hypothesis is dead. The workhorse moved to `unsloth/qwen4-35b-a3b` on Splash on
this date, and `lms-pin-embed` now keeps it loaded.

### 2026-12-13 — Concurrency on the workhorse

`lmstudio-bench --concurrency 1,2,4,8` fires N streams at once (each with its own
prompt) and records the aggregate tok/s over the round's wall time, each stream's
decode speed, first-token p50 and p95, and failures. Qwen4 UD on Splash in LM
Studio, with the model reloaded at 1, 4 (the default) and 8 slots, three rounds of
512 tokens per cell. Raw data in `results/2026-12-13/concurrency-*`. Nothing
failed at any level; run-to-run noise at n=3 is about 10%.

Aggregate tok/s, as a multiple of one stream, with each stream's decode speed:

| Prompt | Slots | 1 stream | 2 | 4 | 8 | per-stream at 4 |
|---|---|---|---|---|---|---|
| short | 1 | 546 | 1.00x | 1.01x | 0.97x | 559 |
| short | 4 | 531 | 1.71x | 2.58x | 2.55x | 368 |
| short | 8 | 552 | 1.58x | 2.49x | 3.52x | 374 |
| 4k | 4 | 269 | 1.39x | 1.86x | 1.95x | 193 |
| 4k | 8 | 248 | 1.59x | 2.17x | 2.46x | 190 |
| 16k | 4 | 160 | 1.36x | 1.45x | 1.46x | 123 |
| 16k | 8 | 182 | 1.09x | 1.33x | 1.42x | 111 |

Learned:

- **Slots are the mechanism.** At 1 slot the aggregate does not move (1.00x); extra
  streams only queue, and the eighth waits 6.8 s for its first token. At 4 slots
  the aggregate stops growing at 4 streams, so 8 streams on 4 slots add waiting,
  not throughput (16k first-token p95 16 s against 6 s). At 8 slots short prompts
  keep scaling, to 3.5x at 8 streams (1,943 tok/s), each stream slowing from 568
  to 263 tok/s.
- **The cap depends on the work.** Short prompts are decode-bound and scale with
  slots, sub-linearly (a mixture of experts shares less per step: four streams
  touch up to four times the experts). Long prompts are prefill-bound: one 16k
  prompt already saturates the GPU, so aggregate throughput stays at 1.4-1.5x
  whatever the slot count. That is GPU compute, not memory or slots.
- **Four is a reasonable default** for a model shared by always-on jobs that send
  short requests; raising it helps only a burst of short ones and costs each
  stream speed. llama.cpp and Flash-Next are not measured yet.

### 2026-12-14 to 12-16 — DeepSeek V4.1 Flash on mlx-serve, and what reasoning does to the comparison

`DeepSeek-V4.1-Flash-1214` (botdevhq's 2/3-bit MLX build, about 200 GB resident) on
stock `mlx-serve` with DSpark, which looks like its speculative-decoding (MTP)
path, on the M5 Ultra 256 GB. It needs the whole machine: LM Studio is stopped
and everything unloaded for the run. Raw data in `results/2026-12-14/` and
`results/2026-12-15/`. The first launch on 12-14 at 22:00 failed on every DSpark
job (exit 1) and only the plain-decode speed run survived; the 22:16 rerun
completed.

Speed, single stream, decode tok/s (prefill in parentheses):

| Prompt | DSpark | plain decode | Flash-Next Q8 | Qwen4 UD, Splash |
|---|---|---|---|---|
| short | 79.6 | 62.4 | 55.8 | 476 |
| 4k | 71.0 (2,342) | 61.6 | 54.5 (982) | 345 (8,319) |
| 16k | 64.7 (2,995) | 61.1 | 54.4 (1,016) | 330 (8,204) |
| 128k | 68.7 (3,893), 26 s first token | not run | 47.8 (974), 105 s | 231 (7,291), 14 s |

DSpark is worth 27% at short context and 6% at 16k. Concurrency at 4 slots, short
prompts: aggregate 89, 117 and 143 tok/s at 1, 2 and 4 streams (1.6x at 4), each
stream falling from 92 to 44 tok/s. At 4k prompts it is only 1.3x. Qwen4 on
Splash reaches 2.6x on the same test.

Quality has two modes, and they must not be mixed. DeepSeek's chat template takes
`reasoning_effort: "none"` as its non-thinking mode (the same switch ds4's
`deepseek-chat` alias used on 12-04), so a true no-think run needed a small change:
`quality-bench` sends `<ENGINE>_NOTHINK_EFFORT` in no-think mode, with
`<ENGINE>_PREFILL=0`. The overnight run on 12-14 used `reasoning_effort=low`, which
DeepSeek honours by reasoning about 60 tokens per answer.

| Model, mode | GSM8K | MMLU | Code, 16k | Truncated on code |
|---|---|---|---|---|
| DeepSeek V4.1, effort-low | 95.6 | **89.4** | **85.7** [79.8-90.1] | 19 |
| DeepSeek V4.1, no-think | 97.2 | 81.8 | 59.4 [52.0-66.4] | 23 |
| DeepSeek V4 Flash Q4_K, ds4, no-think (12-04) | 96.8 | 79.0 | not run | |
| Flash-Next Q8, no-think | 96.4 | 83.0 | 68.6 | 12 |
| Flash-Next Q8, thinking on | 96.4 | 83.4 | 49.1 [41.8-56.5] | 87 |

Learned:

- **The 12-14 headline was the mode, not only the model.** Ten points of MMLU and
  26 of code separate DeepSeek's two modes. Compared at no-think, DeepSeek V4.1
  and Flash-Next Q8 tie on GSM8K and MMLU, and Flash-Next leads code by 9 points
  (its 68.6 sits just above DeepSeek's 66.4 upper bound). V4.1 is 2.8 MMLU points above the 12-04 V4 Q4_K run,
  about the edge of the intervals.
- **DeepSeek gets a lot from a short burst of reasoning; Flash-Next cannot give a
  short one.** On Flash-Next's template `reasoning_effort` is only on or off:
  `none` gave 0 reasoning tokens, and `low` and `high` were identical (95 tokens
  on a trivial question). Its thinking is long. With a 1,024-token MMLU budget
  65 of 750 answers truncated, and MMLU did not move (83.4 against 83.0).
- **Thinking on Flash-Next costs more than it returns at 16k.** Half the code
  problems (87 of 175) hit the limit and none of them passed; the 88 it finished
  it solved 86 of (97.7%). Median 302 s a problem, 9.4 hours for the set,
  against 31 s and about 3 hours for DeepSeek at effort-low. Its 49.1% is a floor
  on what thinking can do, since a bigger budget would raise it at a cost not
  measured here.
- **Speed and fit.** DeepSeek decodes 20-45% faster than Flash-Next, prefills about
  3x faster and returns a 128k prompt's first token in a quarter of the time, but
  its footprint (about 200 GB) is slightly larger than Q8's 186 GB and its
  concurrency scaling is weak. It is not a workhorse candidate: Qwen4 is 4-6x
  faster in decode and the gap under concurrency is wider.

Caveats: DeepSeek is a different quantization (2/3-bit MLX) from the 12-04 Q4_K
run, and the code score at effort-low (85.7%) is a large jump that has not been
spot-checked against the outputs. The effort-low GSM8K and MMLU rows share
effort-low settings with the Qwen4 and gpt-oss rows (1,024-token MMLU budget);
the no-think rows use the 8-token budget. gpt-oss-120b has a speed row but no
quality row.
