# memtest: GPU memory stress test for an Apple silicon Mac

Looks for the failure another owner found on a 512 GB Studio that passed Apple
Diagnostics: single bits that read back wrong under GPU load, with no error
reported, sometimes followed by an ECC panic. One Swift file (the Metal kernel
is compiled at runtime), no installs: only Xcode's `swiftc`.

## How it works

- Fills ~78% of RAM with data that is a pure function of (seed, position), so
  no second copy exists. It is written once, by the CPU.
- A GPU kernel re-reads all of it in a loop (about 350 GB/s on an M1 Max, so a
  50 GiB sweep takes ~0.15 s), recomputes the expected value of every 32-bit
  word and compares. That is stronger than a checksum per MiB: it names the
  exact word and bit. Four CPU threads stay busy with their own scratch
  memory, which they also verify.
- A mismatch is re-read at once by the GPU (twice, 100 ms apart, over the whole
  16 KiB page) and by the CPU, then classed: `persistent` (every re-read
  wrong), `transient` (every re-read right), `mixed`, `gpu_only` or `cpu_only`
  (the two readers disagree). Persistent and transient are counted separately.
- Every line goes to `logs/run-*.jsonl` with `F_FULLFSYNC`. A run with no `end`
  record means the machine stopped: panic, power loss, or kill.
- Ruling out a test bug: `selftest` checks that the GPU and CPU implementations
  agree on clean data, then plants one wrong bit at five positions (first word,
  last word of a buffer, last word of the region, both 1->0 and 0->1) and
  requires the exact chunk, word, expected and actual values from both
  checkers. It also exercises the classifier with simulated transient and
  changing values. `run --plant-after S` does the same inside a real run.

## Procedure

```
./memtest build
./memtest info        # GPU limit check; prints a sudo line only if the limit is too low
./memtest selftest    # must end with SELFTEST PASSED
./memtest run --minutes 5 --plant-after 60   # live check of the log path; the plant shows as persistent
./memtest run --hours 4
./memtest report
```

Save work and quit other apps first (a run refuses to start if it would swap).
Turn off display/system sleep while it runs. With a second computer, add
`--mirror user@host:/path/` to copy `logs/` every 15 s (needs passwordless ssh).

## Plan

- Day 1: 4 h GPU phase (`./memtest run --hours 4`). Optionally 1 h CPU-only
  (`--hours 1 --phase cpu`) and a large file copy afterwards.
- Day 2 or later, after a full restart: another 4 h GPU phase, ideally longer
  (the original fault had a clean 5 h night). The seed differs every run.
- After any crash: log in, `./memtest report`, `./memtest evidence`.

## Reading results

- Persistent mismatch, or an ECC panic (`ECC on ppnum`, `vm_ecc.c`, `poison
  consumed`): hardware fault. Keep `evidence/memtest-evidence-*.tar.gz` (logs,
  panic files, system info) and the raw `.panic` files.
- Transient only, or `gpu_only`: suspect but not conclusive; look for the same
  offset recurring across passes and runs.
- Corrected-ECC counters are normal and update about once a day: never treat
  `vm.vm_ecc_corrected_count` as a fault or use it for timing. The run logs
  the `vm` ECC/retired sysctls at start and end (macOS 27.2+ exposes them;
  earlier builds did not). The retired-page and panic-page counters reset on
  restart, so go by panic files and the test log.
- Clean means "this many TiB were checked for this long", not "the memory is good".

GPU limit: `iogpu.wired_limit_mb` defaults to 0 (macOS allows ~81% of RAM on
this Mac). For a larger share: `sudo sysctl iogpu.wired_limit_mb=N`; restore
with `sudo sysctl iogpu.wired_limit_mb=0` or a restart.
