#!/usr/bin/env python3
"""Summarize memstress logs (JSONL) and look for panic files. Standard library only.

    ./report.py                 # every logs/*.jsonl, plus panic files newer than the first run
    ./report.py logs/run-*.jsonl
"""
import glob
import json
import os
import sys
from datetime import datetime

DIAG = "/Library/Logs/DiagnosticReports"
SIGNATURES = ["ECC on ppnum", "vm_ecc.c", "poison consumed"]


def load(path):
    events, bad = [], 0
    with open(path, errors="replace") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1  # a torn last line after a crash
    return events, bad


def parse_ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def tib(b):
    return b / 2**40


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s"


def summarize(path):
    ev, torn = load(path)
    if not ev:
        print(f"{path}: empty")
        return None
    start = next((e for e in ev if e["event"] == "start"), ev[0])
    end = next((e for e in reversed(ev) if e["event"] == "end"), None)
    beats = [e for e in ev if e["event"] == "heartbeat"]
    last = end or (beats[-1] if beats else None) or ev[-1]
    mism = [e for e in ev if e["event"] == "mismatch"]
    scratch = [e for e in ev if e["event"] == "cpu_scratch_mismatch"]
    planted = [e for e in ev if e["event"] == "planted"]
    classes = {}
    for m in mism:
        classes[m["class"]] = classes.get(m["class"], 0) + 1
    checked = last.get("bytes_checked", 0)
    elapsed = last.get("elapsed_s", 0)
    print(f"== {os.path.basename(path)}  [{start.get('phase')}] {start.get('label', '')}")
    print(f"   started {start['ts']}   {start.get('chip')} {start.get('ram_bytes', 0) / 2**30:.0f} GiB, macOS {start.get('macos')}")
    print(f"   tested {start.get('region_bytes', 0) / 2**30:.1f} GiB (+{start.get('cpu_threads')} CPU threads), seed {start.get('seed')}")
    if end:
        print(f"   ended: {end['reason']} after {hms(elapsed)}")
    else:
        print(f"   ended: NO END RECORD. Last log line {last['ts']} ({hms(elapsed)} into the checking phase).")
        print("          The run stopped without finishing: kernel panic, power loss, or the process was killed.")
    print(f"   checked: {checked / 2**40:.1f} TiB over {last.get('passes', 0)} passes in {hms(elapsed)}")
    if torn:
        print(f"   ({torn} torn line(s) at the end of the file, expected after a crash)")
    if planted:
        p = planted[0]
        print(f"   TEST PLANT at byte offset {p['byte_offset_hex']} (bit {p['bit']}); not a real fault")
    print(f"   mismatching locations: {len(mism)}   by class: {classes or 'none'}")
    if scratch:
        print(f"   CPU scratch mismatches: {len(scratch)}")
    for m in mism[:20]:
        print(f"     pass {m['pass']} at {m['elapsed_s']:.0f}s  offset {m['byte_offset_hex']}  expected {m['expected']} read {m['first_read']}  "
              f"{'; '.join(m['bits'])}  re-reads gpu {m['gpu_reread1']}/{m['gpu_reread2']} cpu {m['cpu_read1']}/{m['cpu_read2']}  -> {m['class']}"
              f"  (other bad words in that 16 KiB page: {m['other_bad_words_in_16k_page']})")
    if len(mism) > 20:
        print(f"     ... {len(mism) - 20} more in the log")
    print(f"   ECC sysctl at start: {start.get('ecc_sysctl') or 'none exposed'}")
    if end:
        print(f"   ECC sysctl at end:   {end.get('ecc_sysctl') or 'none exposed'}  (a corrected count is normal; not a fault)")
    return dict(start=start, end=end, checked=checked, elapsed=elapsed, classes=classes, mism=mism, scratch=scratch, planted=planted, path=path)


def panic_files(since):
    out = []
    for p in sorted(glob.glob(os.path.join(DIAG, "*"))):
        name = os.path.basename(p)
        if not (name.endswith(".panic") or name.lower().startswith("kernel") or "panic" in name.lower()):
            continue
        mtime = datetime.fromtimestamp(os.path.getmtime(p)).astimezone()
        try:
            text = open(p, errors="replace").read()
        except OSError as e:
            out.append((name, mtime, None, str(e)))
            continue
        out.append((name, mtime, [s for s in SIGNATURES if s in text], ""))
    return [x for x in out if since is None or x[1] >= since]


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "*.jsonl")))
    if not paths:
        print("no logs found")
        return
    runs = [r for r in (summarize(p) for p in paths) if r]
    print()
    real = [r for r in runs if not r["planted"]]
    tot = sum(r["checked"] for r in real)
    secs = sum(r["elapsed"] for r in real)
    days = sorted({parse_ts(r["start"]["ts"]).astimezone().date() for r in real})
    persistent = sum(r["classes"].get("persistent", 0) for r in real)
    transient = sum(r["classes"].get("transient", 0) for r in real)
    other = sum(sum(v for k, v in r["classes"].items() if k not in ("persistent", "transient")) for r in real)
    unfinished = [r for r in real if not r["end"]]
    print(f"TOTAL (excluding planted-bit test runs): {len(real)} runs on {len(days)} day(s) {[str(d) for d in days]}")
    print(f"   {tib(tot):.1f} TiB re-read and checked over {hms(secs)}")
    print(f"   persistent {persistent}   transient {transient}   other (gpu_only/cpu_only/mixed) {other}   unfinished runs {len(unfinished)}")

    first = min((parse_ts(r["start"]["ts"]) for r in runs), default=None)
    pf = panic_files(first)
    print(f"\nPanic files in {DIAG} since the first run: {len(pf) or 'none'}")
    for name, mtime, sigs, err in pf:
        print(f"   {name}  {mtime:%Y-%m-%d %H:%M}  " + (f"signatures: {sigs or 'none of ' + str(SIGNATURES)}" if sigs is not None else f"unreadable: {err}"))

    print("\nHow to read this:")
    if persistent or any(s for _, _, s, _ in pf if s):
        print("  * A persistent mismatch or an ECC panic signature points to a hardware fault. Run ./memtest evidence and keep the bundle for Apple.")
    elif unfinished:
        print("  * An unfinished run with no panic file: check the Mac did not just lose power or sleep; if it restarted, look for a panic file again after login.")
    elif transient or other:
        print("  * Only transient/other mismatches: the value read wrong once but right afterwards. Not conclusive; rerun and look for the same offset recurring.")
    else:
        print("  * Nothing found. That does not prove the memory is good; it means this much data was checked for this long and nothing went wrong.")
    print("  * gpu_only: GPU read wrong consistently but the CPU read right (the CPU may be reading a cached copy). Treat as suspect and repeat with --phase cpu.")


if __name__ == "__main__":
    main()
