# Local LLM benchmarks

Throughput and quality benchmarks of models running locally on Apple Silicon
under [LM Studio][lms], [MTPLX][mtplx], [DwarfStar (ds4)][ds4] and other
engines, plus the config and tooling for the models this machine serves day
to day.

The repo is also the record of the option space: which engine, model and
harness combinations exist, which have been tried, measured or ruled out,
what each use case needs, and which experiments would settle the open
questions. That catalog is [`options.json`][options], hand-maintained, and
the dashboard's Configurations tab is its view, with the measured rows
joined onto its model x engine matrix. When something is learned, it goes
there (and in [REPORT.md][report] if it is a finding); when a run is
planned, it is an entry in its `experiments` list.

## Hardware

MacBook Pro, Apple M5 Max — 40 GPU cores, 128 GB unified memory, ~614 GB/s,
since 2026-11-04. Before that a Mac Studio, Apple M1 Max — 32 GPU cores,
64 GB, ~400 GB/s; its rows stay in `results/` under machine `M1 Max 64 GB`.

## Tooling

### Speed: `lmstudio-bench`

Measures generation throughput, time-to-first-token, time to a complete answer,
and prefill rate per target and prompt size:

```sh
./lmstudio-bench                                   # every chat model on disk
./lmstudio-bench qwen/qwen3.6-27b -s 0,1000,4000 -n 3
./lmstudio-bench qwen/qwen3.6-35b-a3b --json > results/moe.json
./lmstudio-bench fm:system                         # Apple's on-device model
```

Every request is streamed, so each row carries two clocks:

| | from | use it for |
|---|---|---|
| `ttft`, `gen_tps` | the server's own counters | comparing builds under one server |
| `ttft_client`, `total_s`, `decode_tps` | measured at the socket | comparing *across* servers |

The server figures exclude HTTP and queueing overhead and keep rows comparable
with runs recorded before this tool streamed. The client figures are slightly
pessimistic but mean the same thing for every backend, which is the only way an
Apple-vs-Qwen latency number is worth printing. `total_s` — request in, last
token out — is what a person actually waits.

#### Apple's on-device model

macOS 27 ships `/usr/bin/fm`. `fm serve` exposes the on-device Foundation Model
over a chat-completions endpoint, and `fm:system` benchmarks it alongside the
LM Studio builds. Two things differ from LM Studio: it always streams, and it
reports no token usage at all, so prompt and completion lengths come from
`fm count-tokens` (Apple's own tokenizer) rather than from the response.

Its context window is **4096 tokens**, far smaller than the Qwen builds, and it
**overflows silently**: a prompt that does not fit returns HTTP 200 with a
well-formed but empty stream, no error of any kind. Measured boundary — 3,765
prompt tokens answer normally, 4,376 return nothing. `lmstudio-bench` detects
the empty response and names the cause, so the larger prompt sizes are reported
as skipped rather than silently filled in.

#### Variants

Quantization variants are addressed with `model@quant`. Note that `lms load`
cannot do this — it matches only base model keys and silently loads whichever
variant happens to be selected — but the REST API resolves them, so JIT
loading picks the right build:

```sh
./lmstudio-bench qwen/qwen3.6-27b@4bit qwen/qwen3.6-27b@8bit
```

#### The prompt demands a long answer

Decode rate is only meaningful measured over enough tokens. The earlier
instruction — "reply with a single short sentence" — produced **255 tokens from
Qwen** (which ignored it and ran to the cap) and **15 from Apple's model**
(which obeyed it), so the two were being compared over a 24-second decode
window and a 0.17-second one. The short-prompt case had the same problem.

Both prompts now ask for output long enough to saturate any sane `max_tokens`.
Models that already hit the cap are unaffected by the wording, so this does not
disturb comparability with earlier runs.

Note that `fm serve` **ignores `max_tokens`** and writes until it is done
(1,026–1,492 tokens in practice), so `total_s` is not comparable across
backends. Compare decode *rate*, or normalise to a fixed answer length.

#### Warm-up

Large models ramp. Measured on the 37.75 GB 8-bit MoE, decode ran **9.7 tok/s
over the first 25 requests, 33.2 over the next 60, and 41.9 once warm** — so
discarding a single warm-up run and timing the next banks a number from
partway up that ramp, and understates the largest models most.

`lmstudio-bench` therefore warms up until the rate stops climbing (three
consecutive runs within 8%, up to 12 attempts) before timing anything, once
per model rather than once per prompt size. A model that never settles is
reported with a warning instead of a quiet number.

`run-matrix.sh` sweeps every variant, one invocation each so a late failure
does not cost earlier results. It loads each one with a 32,768-token context
first (`CONTEXT_LENGTH`; empty keeps the on-demand load): a model LM Studio
loads on demand gets 8,192 tokens, and the 16k row's prompt is then rejected
rather than truncated. `lmstudio-bench --context-length N` does the same for a
single model. It loads through the `lmstudio` Python SDK (run with `uv`),
because neither `lms load` nor the REST load endpoint can address a variant
such as `@8bit`.

**LM Studio does not error on a variant it cannot resolve.** Ask for
`qwen/qwen3.8-27b@q4_k_m` after that GGUF build has been deleted and it answers
with whichever model is currently resident, reporting that model's id in the
response and nothing else to mark the substitution. `lmstudio-bench` and
`quality-bench` both check the served `model` against the one requested and
fail loudly, because the alternative is filing one model's numbers under
another model's name.

#### Concurrency

`lmstudio-bench --concurrency 1,2,4,8` measures what simultaneous requests cost.
Each round fires N streams at the same moment, every one with its own prompt (so
none can reuse another's KV cache), and the row records the aggregate tok/s (all
generated tokens over the round's wall time, prefill included), each stream's
median decode speed, first-token p50 and p95, and the failure count. The slot
count is read from `lms ps` (`--slots N` for an engine that does not report it).
Slots are fixed when a model is loaded, so sweeping them means reloading:

```sh
lms load unsloth/qwen4-35b-a3b --identifier unsloth/qwen4-35b-a3b --parallel 8 -y
./lmstudio-bench unsloth/qwen4-35b-a3b --no-unload --concurrency 1,2,4,8 \
    -s 0,4000,16000 -n 3 -m 512 --json > results/DATE/concurrency-...-slots8.json
```

Concurrency rows stay out of the dashboard's single-stream charts; mind the prompt
size, since N long prompts at once is N times the prefill.

#### Mail index quality

The dashboard's Mail index quality tab compares models on a real workload:
westmarch's mail jobs, thread summaries (`maildigest`) and attachment OCR. The
runs happen in westmarch (`manage.py maildigest --model X --thread …` and
`--compare A B`; every OCR model's reading is kept in `AttachmentOcr`). Only the
aggregates come here, as `results/DATE/mailindex-quality.json`: speeds, counts,
topic agreement and generic notes on what differed. No mail text, because this
repo is public. The newest such file is the one shown.

#### Engines

`runtime` says what the weights are (MLX or GGUF); `engine` says which server
ran them. Both tools accept a target of `<engine>:<model>` for any server that
speaks the OpenAI chat-completions dialect, reached at `<ENGINE>_URL`
(`MTPLX_URL` defaults to MTPLX's port 8000; others must be set):

```sh
./lmstudio-bench mtplx:mtplx-flash-next-optimized-speed --label qwen/qwen3.8-flash-next@4bit
./lmstudio-bench mtplx:mtplx-flash-next-optimized-speed --temperature 0.6 ...
SPLASH_URL=http://localhost:9000/v1/chat/completions ./lmstudio-bench splash:qwen3.8-27b
./quality-bench mtplx:mtplx-flash-next-optimized-speed --label qwen/qwen3.8-flash-next@4bit -o ...
```

Such servers report no perf counters this tool knows how to read, so their
rows carry the client-side clocks only: `gen_tps` is `decode_tps`, measured at
the socket. Compare engines on those clocks. `--label` records the build under
the id its LM Studio run uses, so the two engines line up as one variant in
the dashboard (`engine` is a filter, a column and a series-by choice there);
`--temperature` is recorded on every row, since a speculative decoder's rate
depends on it, and the dashboard offers it as the `temp` dimension (rows
that predate it were sampled at 0). MTPLX's "Optimized Speed" packs keep
the attention projections at 8-bit; they are labelled `@4bit-dyn` so they
do not pass as the flat 4-bit build. Rows without an `engine` field predate it and are read as
`lmstudio`, or `fm` for Apple's model. LM Studio is drained before another
engine is benchmarked, but that engine's own model is yours to load first and
to stop afterwards -- and on one machine, stop it before benchmarking LM
Studio, or the loser's numbers are about swap.

#### Machines

Results now come from more than one Mac, so every row records the hardware
it was measured on as `machine` (`M5 Max 128 GB`, from `sysctl`). Rows and
quality summaries written before 2026-11-04 have no such field; the dashboard
reads them as `M1 Max 64 GB`, which is where all of them were run. Quality
scores join onto throughput rows per machine, so a build scored on both Macs
shows each machine's own score, and `quality-bench` resumes per machine: a
result file carried over from the old Mac is not a head start on the new one.

The dashboard offers `machine` as a filter, a table column and a series-by
choice on the speed tab, which is the M1-vs-M5 view for any variant run on
both.

### Quality: `quality-bench`

Published benchmark scores describe a model at full precision on someone else's
hardware. What runs here is a 4- or 8-bit build under MLX, and the point is to
measure *that* — what you actually get by sending a question to localhost.

```sh
./quality-bench lmstudio:qwen/qwen3.6-35b-a3b@4bit -o results/2026-09-14/quality.jsonl
./quality-bench fm:system -o results/2026-09-14/quality.jsonl
./quality-bench --score results/2026-09-14/quality.jsonl          # table
./quality-bench --score results/2026-09-14/quality.jsonl --json    # for the dashboard
```

Two auto-gradable tasks, 750 items, sampled once with a fixed seed into
`quality/items.jsonl` so every variant faces the same questions and a re-run
months later is comparable:

- **GSM8K** (250 items) — grade-school math, graded on the final number.
  Reasoning.
- **MMLU** (500 items) — 4-way multiple choice, graded on the letter, sampled
  evenly across all 57 subjects. Knowledge. Even sampling matters: MMLU's
  subjects are wildly uneven, and `professional_law` alone is ~1500 of the 14k
  items, so a flat sample is mostly a law exam.

`quality/make-items.py` rebuilds the item file from the upstream sources and
exists for provenance; the benchmark loop does not use it.

#### Coding: LiveCodeBench

A third task, run only when asked for, and scored separately from the
GSM8K+MMLU composite so that composite stays comparable with earlier runs:

```sh
./quality/make-code-items.py test6.jsonl        # once: builds quality/code-tests/
./run-code-quality.sh                           # the default queue, resumable
./quality-bench --task code lmstudio:qwen/qwen3.6-27b@8bit -o results/2026-09-17/quality-code.jsonl
./quality-bench --regrade results/2026-09-17/quality-code.jsonl   # re-judge stored answers
```

All 175 problems of [LiveCodeBench][lcb] release v6 (AtCoder and LeetCode,
2025-01-04 to 2025-04-06), with LiveCodeBench's own prompt. The last fenced
code block in the answer is run against every hidden test (about 40 per
problem), 6 s per test, and scores only if it passes them all. It runs under
`sandbox-exec` with the network denied and writes confined to a scratch
directory; there is no memory cap, because macOS does not enforce one.

- **Contamination.** LiveCodeBench's point is dated problems, so a model can be
  scored on ones published after its training cutoff. It stopped publishing
  after v6, and every model here is from 2026, so that protection does not
  apply. What is left is difficulty (it does not saturate like MMLU) and a
  fixed set, so builds of one model compare fairly with each other; compare
  against published LiveCodeBench numbers with care.
- **Budget.** 4096 tokens by default, and it is not enough. Even with
  reasoning off, Qwen reasons in prose before writing code — 1,300 tokens on an
  easy problem — and at 4k about half the medium and hard problems are cut off
  before any code appears (none of those cut-offs were loops). The 4k score is
  therefore "coding within a 4k budget". `BUDGET=16384 ./run-code-quality.sh
  <variants>` re-runs only the truncated answers under a 16k cap into
  `quality-code-16k.jsonl`, which is equivalent to a full 16k run at
  temperature 0; the dashboard shows it as a separate measure beside the 4k
  one.
- **Cost.** About 1,500 tokens a problem: ~1.5 h per MoE build, ~5 h per 4-bit
  dense build, ~7 h per 8-bit dense build. `run-code-quality.sh` queues the
  informative variants first and leaves the 8-bit dense builds to be named.
- **Interval.** 175 items gives about ±7 points, so only large differences
  are real.

The hidden tests (~100 MB) are gitignored; `quality/make-code-items.py`
rebuilds them from the pinned dataset revision.

#### Reasoning mode is off by default

Qwen3.x thinks by default, and a single multiple-choice item then costs 300+
tokens of reasoning — which on the slowest variant turns this into a ~10 hour
run, and makes the comparison against Apple's non-reasoning model meaningless.
LM Studio honours neither `/no_think` nor `chat_template_kwargs`, but it does
honour an assistant prefill of an empty `<think></think>` block, which is what
the default `--no-think` sends. `--think` leaves reasoning on.

**Scores from the two modes are not comparable**, so the mode is recorded on
every row and the dashboard does not join `think` runs.

gpt-oss cannot switch reasoning off, and the empty think block means nothing
to its chat format (harmony). The least it does is `reasoning_effort: low`,
which LM Studio honours — 4 reasoning tokens on a trivial item, against 78 at
high. Models listed in `ALWAYS_REASONS` in `quality-bench` run that way by
default, recorded as mode `effort-low`; `--reasoning-effort` picks another
level. Even at low effort it spends ~15 tokens before an MMLU letter, so
MMLU's budget is 1024 in that mode; GSM8K and code keep their no-think
budgets. The dashboard and `plot-quality-speed` show `effort-low` scores
labelled "(low reasoning)": it is that model's nearest equivalent to
`no-think`, not the same measurement.

#### Token budgets

MMLU gets 8 tokens (it wants one letter); GSM8K gets 1536.

GSM8K's budget started at 512, and that was too tight to measure what it
claimed to. At 512 all three Qwen builds scored **98% on the answers they
finished**, and their apparent differences — 94.4%, 94.4%, 91.1% — came
entirely from how often they ran past the cap (4.0%, 3.2%, 9.4% of items).
The metric was ranking verbosity and calling it reasoning.

Re-running *only* the truncated items under a larger ceiling is equivalent to
having used it all along, since an answer that stopped on its own would not
have changed. Resuming does exactly that: rows truncated under a smaller
budget than the current one are retried, rows truncated at the current budget
are not (so repeated resumes do not loop). Truncation rate stays in the
output, because a model that cannot finish inside a sane budget is a real
cost — it just should not masquerade as getting the sums wrong.

#### What the scores do and don't support

Percentages come with a 95% Wilson interval. At 750 items that is roughly ±3
points, so two variants whose intervals overlap have not been shown to differ —
the intervals are drawn on the scatter plot for exactly this reason.

Items that error are dropped, not scored as wrong: an error means the server
went away, not that the model answered badly. Re-running against the same
output file retries precisely those items, and a target that lost some shows up
as a smaller `n` rather than a quietly depressed score.

### Plotting quality against speed

```sh
./plot-quality-speed results/2026-09-14 -o results/2026-09-14/quality-vs-speed.svg
./plot-quality-speed results/2026-09-14 results/2026-10-14 -o results/2026-10-14/quality-vs-speed.svg
```

Several results directories can be given; as in the dashboard, a later date
supersedes an earlier one model by model, so a model benchmarked on its own
day joins the chart beside the rest.

Decode tok/s on Y, composite quality on X, 95% intervals as horizontal bars.
Writes a standalone SVG — no plotting library, no build step, and the output
diffs when the numbers change.

### Measuring power

`powermetrics` needs root, and these tools never invoke `sudo`. Start the
sampler yourself, run the benchmark against its log, then stop it:

```sh
sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -o /tmp/power.log &

POWER_LOG=/tmp/power.log ./run-matrix.sh          # or:
./lmstudio-bench <model> --power-log /tmp/power.log

sudo pkill -INT powermetrics
```

Start the sampler **before** the benchmark and stop it **after**. The samples
that fall outside the benchmark windows are what establish the idle baseline;
without them there is no increment to report.

Output gains `watts`, `over idle`, and `tok/Wh` columns plus a total. Because
this machine is left powered on regardless, the figure that matters is energy
**above idle**, so `tok/Wh` is computed against incremental energy, not total
draw.

Without `--power-log` the tool says plainly that it is not measuring power. Any
energy number derived from a run without it is an assumption, not a
measurement.

Baseline handling: samples within 10 s of a benchmark window are excluded (the
GPU neither drops to idle instantly nor ramps instantly), and the baseline is
the median rather than the mean, so a leaked busy sample cannot inflate it — an
inflated baseline would silently understate the increment.

What is measured is **SoC package power** (CPU + GPU + ANE). It excludes DRAM,
PSU losses, and the rest of the machine, so treat it as a floor on wall draw,
not a substitute for a plug meter.

### Watching LM Studio live: `lmsmon`

```sh
./lmsmon
```

A terminal UI (Textual, pulled in by `uv run --script`) showing what LM
Studio is doing right now: the loaded models with their phase (idle / prefill
/ decode), queue depth and TTL countdown, and requests grouped into
**sessions**, one row each with its turn count. Sessions start collapsed;
`space` expands the current one into a row per request (prompt/completion
tokens, TTFT, tok/s, stop reason) and `a` expands or collapses them all.
`j`/`k` or the arrows move, `g`/`G` jump to top/bottom, and at the bottom the
view follows new sessions -- the same keys as datatalk's `view_logs`. A
summary line keeps totals and a tok/s sparkline.

LM Studio has no session ids, so grouping is one rule, kept deliberately
simple: a request continues a session if its prompt starts with that
session's previous prompt, minus the closing assistant header the chat
template appends. That holds for chat turns and tool-call loops, since each
turn resends the conversation so far. Anything else (an edited or
truncated history, a different model) starts a new session. Each request's
row says which way it went (`new session`, `+N chars`, `same
prompt`), so a grouping can always be checked. A request that LM Studio never
finishes (errored or cancelled) is marked `no result` once its model goes
idle. As in mactop, the terminal's own background shows through
and `c` cycles the accent color (remembered in `~/.config/lmsmon/config.json`).
`x` clears the history, `q` quits.

It reads the same `lms ps --json` and `lms log stream` sources as
`lms-monitor/collector.py`, which stores them for Grafana instead. Neither
gives GPU load; run `macmon` alongside for that.

When `lms` finds no server it starts one, so `lmsmon` only calls it while an
LM Studio or llmster process is running. Otherwise the header reads "LM
Studio not running", and the log stream reattaches when LM Studio comes back.
That way quitting LM Studio, or macOS killing it, doesn't get undone every
second.

## Serving: the ds4 daemon

The day-to-day local model is Qwen3.8 Flash-Next on [DwarfStar (ds4)][ds4],
2-bit pack with speculative decoding (see [REPORT.md][report] for why). It runs
as a system LaunchDaemon, `com.sefk.ds4-server`, that starts at boot with
nobody logged in, restarts if it dies, and serves the OpenAI, Anthropic and
Responses APIs on **port 8765** on every interface. The port stays clear of
LM Studio (1234), ollama (11434), llama.cpp (8080) and the ds4/MTPLX default
(8000), so benchmark runs of those can share the machine. ds4 has no API key,
so anything on the LAN can use it.

ds4 publishes no binaries; it is built from source in `~/src/ds4` with
`make`. Its model packs live in `~/src/ds4/gguf/`, a symlink into the shared
model store `/Volumes/ext1/models/ds4/` that LM Studio also uses.

```sh
bin/deploy-ds4            # install or update the daemon (sudo), wait for the API
bin/deploy-ds4 --remove   # uninstall
bin/ds4ctl status         # daemon state and whether the API answers
bin/ds4ctl stop           # unload, e.g. to free ~55 GiB for a benchmark (sudo)
bin/ds4ctl start          # load again (sudo)
bin/ds4ctl restart        # after editing the config or rebuilding ds4 (sudo)
bin/ds4ctl log            # follow ~/Library/Logs/ds4-server.log
```

Settings live in `launchd/ds4-server.conf`: model, context (131,072 tokens,
55.6 GiB planned), host, port, the on-disk KV cache in `~/.ds4/server-kv`, and
extra flags. `bin/ds4-serve` reads it on every start, so a config change needs
only `bin/ds4ctl restart`. The same script runs the server in the foreground
for debugging.

To update ds4: `git pull && make` in `~/src/ds4`, then `bin/ds4ctl restart`.
The project is beta and moves fast, so rerun a quick speed check after an
update.

The log is not rotated. It grows about 2 bytes per generated token, roughly
20 MB per ten million tokens. Truncate it by hand if it ever matters; ds4mon
picks up a truncated log on its own.

### Watching ds4 live: `ds4mon`

```sh
./ds4mon                                   # the daemon's log and port
./ds4mon --log FILE --url http://127.0.0.1:8000
```

A terminal UI in the same style as `lmsmon`. ds4 has no metrics endpoint,
so ds4mon tails the server log. The top panel shows:

- whether the API answers, the model and its context
- the process's uptime, CPU, physical footprint, and the planned memory from
  the startup log (the footprint leaves out the mmapped weights)
- the current phase (idle, prefill with percent done, decode with live tok/s)
- a sparkline of decode speed, one bar per 50-token chunk
- GPU load and power, SoC and system power, RAM, swap and GPU temperature from
  `macmon`

Below it is a row per request: tokens reused from the KV cache, new prompt
tokens, prefill and decode speed, tokens generated, time taken, stop reason
and flags such as `thinking` or `tools`. The summary line totals them, with
the share of prompt tokens served from cache. Keys: `j`/`k`, `g`/`G` (the
bottom follows new requests), `c` color, `x` clear, `q` quit.

Requests are matched in order, which is right for the default single-slot
server. With `--batched-session` the log interleaves requests and the table
will mix them up.

## Serving: the LM Studio server

Samwise's `lmstudio` mode needs LM Studio's server on **port 1234**, and LM
Studio's own "run on login" waits for a login. So `com.sefk.lmstudio-server`, a
system LaunchDaemon that runs as me, starts it at boot instead: `bin/lmstudio-serve`
runs `lms daemon up` (the headless llmster daemon, or nothing if the app is
already open) and, only if nothing answers on the port, `lms server start --port
1234`, then exits. (`lms server start` restarts a running server and drops any
request in flight, so it must not run while the server is up.) launchd runs it
again every 5 minutes, so a stopped server, or one that came up before
`/Volumes/ext1` was mounted, gets put back. That also means quitting LM Studio
brings llmster back within 5 minutes; unload the daemon to keep it down.
Models load on first request (JIT), so nothing has to be preloaded.

```sh
bin/deploy-lmstudio            # install or update the daemon (sudo), wait for the server
bin/deploy-lmstudio --remove   # uninstall
tail -f ~/Library/Logs/lmstudio-server.log
```

## Tests

```sh
./tests.py                          # the benchmark scripts
cd dashboard && uv run manage.py test
```

`tests.py` covers the logic that fails quietly rather than loudly: answer
grading, score aggregation, resume-after-failure, warm-up convergence,
`lmsmon`'s event parsing (against event shapes captured from LM Studio), and
`ds4mon`'s log parsing (against lines from a real ds4 server log). It touches
neither the GPU, LM Studio, ds4, nor `fm`.

## Results layout

Results are kept per run date, since runs are infrequent and worth keeping
apart:

```
results/2026-08-02/qwen3.6-35b-a3b-4bit.json
```

`run-matrix.sh` writes to `results/$(date +%F)/` by default; override with
`OUTDIR=...`.

Two things it does that a naive benchmark gets wrong:

- **Defeats the KV cache.** LM Studio reuses cached prefixes across requests —
  a repeated prompt prefills 11.6× faster. Prompts whose bodies share a prefix
  produce badly inflated prefill numbers, so every run's body is seeded from a
  unique nonce.
- **Reads LM Studio's own perf counters** via the native `/api/v0` endpoint.
  The OpenAI-compatible `/v1` route returns an empty `stats` object.

The `ttft_spread` column flags rows whose runs disagree by more than 25% — the
signature of an accidental cache hit. Treat those rows as suspect.

## Gotchas on 64 GB

Only one large model fits at a time. JIT-loading a second one trips LM Studio's
resource guardrail with an HTTP 400 (`insufficient system resources`), which
surfaces as sporadic failed runs rather than an obvious error. Unload first:

```sh
lms unload --all
```

Watch for other clients — an interactive `pi` session will JIT-load its own
model mid-benchmark and cause exactly this. Check with `lms ps` and
`lsof -nP -iTCP:1234`.

## Results

See [REPORT.md][report]. Raw per-run JSON is under `results/<date>/`.
Candidate runs not yet made, with their cost and command shape, are the
`experiments` list in [`options.json`][options].

## Dashboard

`dashboard/` is a small localhost-only [Django][django] app for exploring
results interactively — filterable charts and a sortable table, no build
step. It reads every `results/<date>/*.json` file directly; nothing is
written back.

```sh
cd dashboard && uv sync && honcho start                 # 0.0.0.0:8101, reachable from the LAN
cd dashboard && DASHBOARD_PORT=8123 honcho start        # another port
cd dashboard && uv run manage.py runserver 127.0.0.1:8101   # this machine only
```

To keep it running, `bin/deploy-dashboard` installs a system LaunchDaemon (runs as you, needs sudo)
(`com.sefk.bench-dashboard`) that starts at boot, restarts on exit, and
listens on `0.0.0.0:8101` (`DASHBOARD_PORT` overrides). Rerun it to pick up
code changes; `bin/deploy-dashboard --remove` uninstalls. Logs go to
`~/Library/Logs/bench-dashboard.log`. The daemon runs gunicorn (2 workers, static files via WhiteNoise, `DASHBOARD_DEBUG=0`);
it has no auth, so anything on the network can reach it — fine on a home LAN.
`honcho start` still uses `runserver` with `DEBUG` on for development.

```sh
bin/deploy-dashboard
```

Then open <http://studio.local:8101/> from any machine on the LAN, or
<http://127.0.0.1:8101/> on this one. The port is set with `DASHBOARD_PORT`,
not `PORT`: `honcho start` always exports `PORT=5000` to its processes, which
silently overrides a `${PORT:-...}` default, and on macOS 5000 is the AirPlay
receiver, so the server exits with "port already in use". Port 8000 is left
alone because other local servers tend to sit there. Run
`uv run manage.py test` to run its test suite.

The page has five tabs, driven by the same filter sidebar:

0. **Configurations** — the landing view, from [`options.json`][options]:
   the current stack and its known problems, the use cases with their needs
   and picks, a model x engine matrix (cells with results show decode at a
   4k prompt and composite quality from the measured rows; cells without
   say untested, ruled out or not possible, with the reason), the engines
   by operability (concurrency, observability, daemon), the harnesses, and
   the experiment queue in priority order. `ds4mtp` rows land in the ds4
   column with the mode noted and borrow the plain run's quality score for
   the same build, since the join is per engine.
1. **Quality vs speed** — the interactive version of `plot-quality-speed`: one
   point per variant (its most recent run), a speed measure at one prompt size
   on X, a quality score (composite, GSM8K, MMLU or LiveCodeBench) with its 95%
   interval on Y. The axes are the other way round from the SVG so the chart
   runs tall, which fits a document column.
2. **Speed by dimension** — a speed measure across prompt sizes, with series
   by variant, precision, quant, arch, version, runtime or date, plus a bar
   comparison at one size.
3. **Detailed measures** — the sortable table of every row.
4. **Archive: the new Mac decision** — the three views built in October 2026
   to choose the machine (which models fit a 128 GB M5 Max against a 96 or
   256 GB Ultra, SWE-bench Pro against speed for today's models beside the
   candidates, the same against Claude). Old `?tab=candidates` links land
   here.

The archive is **speculative**: none of it was run here. It reads
`new-mac-evaluation.json`, never `results/`; every figure there carries its
source, and each speed is marked `measured` (someone's run on that machine) or
`estimate` (a third party's estimate, or derived from other figures). Estimates
are drawn hollow. SWE-bench Pro is the quality axis because it is the one
benchmark with published scores for the candidates, today's models and Claude.

Every selection — tab, controls, filters, table sort — is kept in the URL,
so a view can be bookmarked or linked, and Back/Forward step between views.
Only non-default choices are written, so a plain link opens the default view.

The loader (`dashboard/bench/loader.py`) derives extra dimensions from each
row's `model` field so results can be filtered and grouped:

- `family` / `base` — e.g. `qwen` / `qwen3.6-35b-a3b`, split on the first `/`
  and `@` in `model`.
- `version` — e.g. `3.6`, pulled from the base with a `qwen(\d+\.\d+)`-style
  regex; `unknown` if it doesn't match.
- `arch` — `moe` if the base has an active-params suffix (`-a3b`), else
  `dense`.
- `params` / `active` — total and active parameter counts, e.g. `35b` / `3b`
  (active equals params for dense models).
- `quant` — the part after `@` (`4bit`, `8bit`, `q4_k_m`), `unknown` if none.
- `precision` — nominal weight width (`4-bit`, `8-bit`), which deliberately
  spans runtimes.
- `runtime` — `gguf` for llama.cpp-style quant names (`q4_k_m`), `mlx`
  otherwise, `afm` for Apple's on-device model.
- `variant` — a short label combining base and quant, e.g.
  `qwen3.6-35b-a3b@4bit`.

`precision` and `runtime` are separate on purpose. `4bit` (MLX) and `q4_k_m`
(GGUF) are both 4-bit and are *not* interchangeable — measured on the same
model at the same precision, the two differ by ~1.8× on decode. Group by
`precision` to ask "what does 8-bit cost?", by `runtime` to ask "what does
llama.cpp cost?", and by `quant` for the raw build id. Collapsing the two into
one series would hide the largest confound in this dataset.

Some attributes cannot be read off a model id. gpt-oss-20b is MoE (21B total,
3.6B active, per its card) with no `-a3b` suffix, so name parsing alone would
call it a dense 20B. [`model-facts.json`][facts] holds those attributes per
base id, taken from the model card, and overrides the parsed values; both the
dashboard and `plot-quality-speed` read it. Add an entry when a new model's
name does not say what it is. `mxfp4` (gpt-oss's MoE weight format) counts as
4-bit precision.

Quality scores are loaded separately from `results/<date>/quality*.json` and
joined onto the throughput rows by model id, which is why `quality-bench`
records a `target` field matching `lmstudio-bench`'s `model`. `no-think` runs
are joined, and `effort-low` runs for models that cannot stop reasoning; each
row's `quality_mode` says which, and a model scored in both shows only its
`no-think` scores.

Results are cached in memory and re-read automatically when a result file's
mtime changes, so new runs show up on refresh without restarting the server.

[django]: https://www.djangoproject.com
[ds4]: https://github.com/antirez/ds4
[facts]: model-facts.json
[lcb]: https://livecodebench.github.io
[lms]: https://lmstudio.ai
[mtplx]: https://github.com/youssofal/MTPLX
[options]: options.json
[report]: REPORT.md
