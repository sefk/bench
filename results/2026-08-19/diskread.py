#!/usr/bin/env python3
"""Cold sequential read throughput of a disk, macOS.

    diskread.py DIR [GiB] [trials]     write a fresh file per trial in DIR, read it, delete it
    diskread.py FILE [FILE ...]        read each file once (they must not be in the page cache)

F_NOCACHE alone is not enough. It stops a read from *adding* pages to the
unified buffer cache, but pages already there are still served from memory. A
file read twice, or a model loaded earlier, comes back at memory speed. The
first version of this script read one file three times and reported the
median, which is how the 2026-08-19 write-up got 3.46 GB/s from a drive on a
10 Gb/s USB link. So every trial here reads bytes that are not in the cache:
either a file just written with F_NOCACHE (its pages never enter the cache),
or an existing file read exactly once.
"""
import fcntl, os, statistics, sys, time

F_NOCACHE = 48
BLOCK = 8 << 20  # 8 MiB, well above either disk's optimal transfer size


def _nocache_fd(path, flags, mode=0o600):
    fd = os.open(path, flags, mode)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def write_uncached(path, nbytes, block=BLOCK):
    """Write nbytes of random data without leaving any of it in the page cache."""
    buf = os.urandom(block)
    fd = _nocache_fd(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        written = 0
        while written < nbytes:
            written += os.write(fd, buf[: min(block, nbytes - written)])
        os.fsync(fd)
    finally:
        os.close(fd)


def read_throughput(path, limit_bytes=None, block=BLOCK):
    fd = _nocache_fd(path, os.O_RDONLY)
    try:
        total = 0
        t0 = time.monotonic()
        while limit_bytes is None or total < limit_bytes:
            want = block if limit_bytes is None else min(block, limit_bytes - total)
            chunk = os.read(fd, want)
            if not chunk:
                break
            total += len(chunk)
        dt = time.monotonic() - t0
    finally:
        os.close(fd)
    return total, dt, total / dt / 1e9  # GB/s (decimal)


def fresh_file_trials(directory, nbytes, trials):
    for i in range(trials):
        path = os.path.join(directory, f".diskread-{os.getpid()}-{i}.bin")
        try:
            write_uncached(path, nbytes)
            yield path, read_throughput(path)
        finally:
            if os.path.exists(path):
                os.remove(path)


def main(argv):
    if not argv:
        sys.exit(__doc__)
    if os.path.isdir(argv[0]):
        gib = float(argv[1]) if len(argv) > 1 else 8.0
        trials = int(argv[2]) if len(argv) > 2 else 3
        runs = fresh_file_trials(argv[0], int(gib * (1 << 30)), trials)
    else:
        if len(set(argv)) != len(argv):
            sys.exit("each file may be read only once: a second read comes from cache")
        runs = ((p, read_throughput(p)) for p in argv)
    rates = []
    for i, (path, (total, dt, rate)) in enumerate(runs, 1):
        rates.append(rate)
        print(f"  trial {i}: {total/1e9:.1f} GB in {dt:.1f}s = {rate:.2f} GB/s  ({path})", flush=True)
    print(f"median: {statistics.median(rates):.2f} GB/s")


if __name__ == "__main__":
    main(sys.argv[1:])
