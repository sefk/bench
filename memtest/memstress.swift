// memstress: GPU/CPU memory stress test with a self-checking, crash-safe log.
//
// Fills most of RAM with data that is a pure function of (seed, position), so no
// second copy is needed. Writes it once. Then re-reads it in a loop, either on the
// GPU (a Metal kernel regenerates the expected value for every 32-bit word and
// compares) or on the CPU, while a few CPU threads keep busy. Every result is
// appended to a JSONL log and forced to disk with F_FULLFSYNC.
//
// Build:  swiftc -O -Ounchecked -swift-version 5 -o build/memstress memstress.swift -framework Metal
// Usage:  memstress info | selftest | run [options]     (see usage() below)

import Foundation
import Metal

setvbuf(stdout, nil, _IOLBF, 0)

// MARK: - The data pattern (CPU implementation; the Metal source below must match)

@inline(__always) func fmix32(_ x: UInt32) -> UInt32 {
    var h = x
    h ^= h >> 16; h = h &* 0x85EB_CA6B
    h ^= h >> 13; h = h &* 0xC2B2_AE35
    h ^= h >> 16
    return h
}
let GOLD: UInt32 = 0x9E37_79B1
func chunkSeed(_ seed: UInt64, _ chunk: Int) -> UInt32 {
    let lo = UInt32(truncatingIfNeeded: seed), hi = UInt32(truncatingIfNeeded: seed >> 32)
    return fmix32(lo ^ fmix32(hi &+ UInt32(truncatingIfNeeded: chunk) &* GOLD &+ 1))
}
@inline(__always) func expectedWord(_ cs: UInt32, _ w: UInt32) -> UInt32 { fmix32(w &* GOLD &+ cs) }

let metalSource = """
#include <metal_stdlib>
using namespace metal;
inline uint4 fmix(uint4 h) {
    h ^= h >> 16; h *= 0x85EBCA6Bu;
    h ^= h >> 13; h *= 0xC2B2AE35u;
    h ^= h >> 16; return h;
}
struct Params { uint chunk_seed; uint chunk_index; uint cap; uint pad; };
kernel void check(device const uint4* data [[buffer(0)]],
                  constant Params& p [[buffer(1)]],
                  device atomic_uint* count [[buffer(2)]],
                  device uint* recs [[buffer(3)]],
                  uint gid [[thread_position_in_grid]]) {
    uint4 v = data[gid];
    uint base = gid << 2;
    uint4 idx = uint4(base, base + 1, base + 2, base + 3);
    uint4 e = fmix(idx * 0x9E3779B1u + p.chunk_seed);
    bool4 ne = (v != e);
    if (any(ne)) {
        for (uint k = 0; k < 4; k++) {
            if (ne[k]) {
                uint n = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
                if (n < p.cap) {
                    device uint* r = recs + n * 4;
                    r[0] = p.chunk_index; r[1] = base + k; r[2] = v[k]; r[3] = e[k];
                }
            }
        }
    }
}
kernel void probe(device const uint* data [[buffer(0)]],
                  device uint* out [[buffer(1)]],
                  constant uint& first [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    out[gid] = data[first + gid];
}
"""

// MARK: - Small system helpers

func sysctlInt(_ name: String) -> Int64? {
    var v: Int64 = 0; var sz = MemoryLayout<Int64>.size
    return sysctlbyname(name, &v, &sz, nil, 0) == 0 ? v : nil
}
func sysctlString(_ name: String) -> String? {
    var sz = 0
    guard sysctlbyname(name, nil, &sz, nil, 0) == 0, sz > 0 else { return nil }
    var buf = [CChar](repeating: 0, count: sz)
    guard sysctlbyname(name, &buf, &sz, nil, 0) == 0 else { return nil }
    return String(cString: buf)
}
func swapUsedBytes() -> Int64 {
    var x = xsw_usage(); var sz = MemoryLayout<xsw_usage>.size
    return sysctlbyname("vm.swapusage", &x, &sz, nil, 0) == 0 ? Int64(x.xsu_used) : -1
}
func vmAvailableBytes() -> Int64 {  // free + speculative + purgeable + inactive file-ish estimate
    var s = vm_statistics64(); var cnt = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
    let r = withUnsafeMutablePointer(to: &s) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(cnt)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &cnt) }
    }
    guard r == KERN_SUCCESS else { return -1 }
    let pages = Int64(s.free_count) + Int64(s.speculative_count) + Int64(s.purgeable_count) + Int64(s.external_page_count)
    return pages * Int64(vm_kernel_page_size)
}
func runTool(_ path: String, _ args: [String]) -> String {
    let p = Process(); p.executableURL = URL(fileURLWithPath: path); p.arguments = args
    let pipe = Pipe(); p.standardOutput = pipe; p.standardError = Pipe()
    do { try p.run() } catch { return "" }
    let d = pipe.fileHandleForReading.readDataToEndOfFile(); p.waitUntilExit()
    return String(data: d, encoding: .utf8) ?? ""
}
func eccSysctlLines() -> [String] {
    runTool("/usr/sbin/sysctl", ["vm"]).split(separator: "\n").map(String.init)
        .filter { $0.lowercased().contains("ecc") || $0.lowercased().contains("retired") }
}
func panicFiles() -> [String] {
    let dir = "/Library/Logs/DiagnosticReports"
    let names = (try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []
    return names.filter { $0.hasSuffix(".panic") || $0.lowercased().hasPrefix("kernel") || $0.lowercased().contains("panic") }.sorted()
}
func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func hex(_ v: UInt32) -> String { String(format: "0x%08x", v) }
func gib(_ b: Int) -> String { String(format: "%.2f GiB", Double(b) / 1073741824.0) }

var stopFlag = false
let stopLock = NSLock()
func requestStop() { stopLock.lock(); stopFlag = true; stopLock.unlock() }
func stopped() -> Bool { stopLock.lock(); defer { stopLock.unlock() }; return stopFlag }

// MARK: - Crash-safe log: one JSON object per line, F_FULLFSYNC after every line

final class Logger {
    let fd: Int32
    let path: String
    let lock = NSLock()
    let t0 = nowNs()
    let iso = ISO8601DateFormatter()
    var fullFsyncWorks = true
    init(path: String) {
        self.path = path
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        fd = open(path, O_WRONLY | O_APPEND | O_CREAT, 0o644)
        if fd < 0 { fputs("cannot open log \(path): \(String(cString: strerror(errno)))\n", stderr); exit(1) }
        let dfd = open((path as NSString).deletingLastPathComponent, O_RDONLY)  // make the new file's directory entry durable
        if dfd >= 0 { _ = fcntl(dfd, F_FULLFSYNC); close(dfd) }
    }
    func emit(_ event: String, _ fields: [String: Any] = [:], console: String? = nil) {
        var d = fields
        d["event"] = event
        d["ts"] = iso.string(from: Date())
        d["up_s"] = Double(nowNs() - t0) / 1e9
        guard var data = try? JSONSerialization.data(withJSONObject: d, options: [.sortedKeys]) else {
            fputs("log serialization failed for \(event)\n", stderr); return
        }
        data.append(10)
        lock.lock(); defer { lock.unlock() }
        data.withUnsafeBytes { raw in
            var off = 0
            while off < raw.count {
                let n = write(fd, raw.baseAddress! + off, raw.count - off)
                if n < 0 { if errno == EINTR { continue }; break }
                off += n
            }
        }
        if fcntl(fd, F_FULLFSYNC) == -1 {
            if fullFsyncWorks { fullFsyncWorks = false; fputs("WARNING: F_FULLFSYNC failed (\(String(cString: strerror(errno)))); falling back to fsync\n", stderr) }
            fsync(fd)
        }
        if let c = console { print(c) }
    }
}

// MARK: - The memory region under test

struct Mismatch { var chunk: Int; var word: Int; var actual: UInt32; var expected: UInt32 }
struct PassResult { var total: Int; var recs: [Mismatch]; var seconds: Double; var error: String? }

final class Region {
    let dev: MTLDevice
    let queue: MTLCommandQueue
    let checkPSO: MTLComputePipelineState
    let probePSO: MTLComputePipelineState
    var chunks: [MTLBuffer] = []
    var chunkWords: [Int] = []
    var seeds: [UInt32] = []
    let seed: UInt64
    let countBuf: MTLBuffer
    let recBuf: MTLBuffer
    let cap = 4096
    var residency: AnyObject?
    var totalBytes: Int { chunkWords.reduce(0, +) * 4 }

    init?(dev: MTLDevice, totalBytes: Int, chunkBytes: Int, seed: UInt64) {
        self.dev = dev; self.seed = seed
        guard let q = dev.makeCommandQueue() else { return nil }
        queue = q
        do {
            let lib = try dev.makeLibrary(source: metalSource, options: nil)
            checkPSO = try dev.makeComputePipelineState(function: lib.makeFunction(name: "check")!)
            probePSO = try dev.makeComputePipelineState(function: lib.makeFunction(name: "probe")!)
        } catch { fputs("Metal compile failed: \(error)\n", stderr); return nil }
        countBuf = dev.makeBuffer(length: 16, options: .storageModeShared)!
        recBuf = dev.makeBuffer(length: cap * 16, options: .storageModeShared)!
        var left = totalBytes, i = 0
        while left > 0 {
            let len = min(chunkBytes, left)
            guard let b = dev.makeBuffer(length: len, options: [.storageModeShared, .hazardTrackingModeUntracked]) else {
                fputs("makeBuffer failed for chunk \(i) (\(len) bytes) after \(gib(totalBytes - left))\n", stderr); return nil
            }
            chunks.append(b); chunkWords.append(len / 4); seeds.append(chunkSeed(seed, i))
            left -= len; i += 1
        }
        if #available(macOS 15.0, *) {
            let d = MTLResidencySetDescriptor(); d.initialCapacity = chunks.count + 4
            if let set = try? dev.makeResidencySet(descriptor: d) {
                for b in chunks { set.addAllocation(b) }
                set.addAllocation(countBuf); set.addAllocation(recBuf)
                set.commit(); set.requestResidency(); queue.addResidencySet(set)
                residency = set
            }
        }
    }

    func ptr(_ c: Int) -> UnsafeMutablePointer<UInt32> {
        chunks[c].contents().assumingMemoryBound(to: UInt32.self)
    }

    /// Write the whole region once, on all CPU cores.
    func fill(progress: ((Int) -> Void)? = nil) {
        let slice = 1 << 22  // 16 MiB
        for c in 0..<chunks.count {
            let p = ptr(c), words = chunkWords[c], cs = seeds[c]
            let n = (words + slice - 1) / slice
            DispatchQueue.concurrentPerform(iterations: n) { s in
                let lo = s * slice, hi = min(words, lo + slice)
                var i = lo
                while i < hi { p[i] = expectedWord(cs, UInt32(truncatingIfNeeded: i)); i += 1 }
            }
            progress?(c)
        }
    }

    /// One full read-and-compare pass on the GPU.
    func gpuPass() -> PassResult {
        countBuf.contents().storeBytes(of: 0, as: UInt32.self)
        let t0 = nowNs()
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            return PassResult(total: 0, recs: [], seconds: 0, error: "could not create command buffer")
        }
        enc.setComputePipelineState(checkPSO)
        let tg = MTLSize(width: min(256, checkPSO.maxTotalThreadsPerThreadgroup), height: 1, depth: 1)
        for c in 0..<chunks.count {
            var params: [UInt32] = [seeds[c], UInt32(c), UInt32(cap), 0]
            enc.setBuffer(chunks[c], offset: 0, index: 0)
            enc.setBytes(&params, length: 16, index: 1)
            enc.setBuffer(countBuf, offset: 0, index: 2)
            enc.setBuffer(recBuf, offset: 0, index: 3)
            enc.dispatchThreads(MTLSize(width: chunkWords[c] / 4, height: 1, depth: 1), threadsPerThreadgroup: tg)
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let secs = Double(nowNs() - t0) / 1e9
        if cb.status != .completed {
            return PassResult(total: 0, recs: [], seconds: secs, error: "command buffer status \(cb.status.rawValue): \(String(describing: cb.error))")
        }
        let total = Int(countBuf.contents().load(as: UInt32.self))
        let rp = recBuf.contents().assumingMemoryBound(to: UInt32.self)
        var recs: [Mismatch] = []
        for k in 0..<min(total, cap) {
            recs.append(Mismatch(chunk: Int(rp[k * 4]), word: Int(rp[k * 4 + 1]), actual: rp[k * 4 + 2], expected: rp[k * 4 + 3]))
        }
        recs.sort { ($0.chunk, $0.word) < ($1.chunk, $1.word) }
        return PassResult(total: total, recs: recs, seconds: secs, error: nil)
    }

    /// One full read-and-compare pass on the CPU (all cores).
    func cpuPass() -> PassResult {
        final class Box { var total = 0; var recs: [Mismatch] = []; let lock = NSLock() }
        let box = Box(), slice = 1 << 22, t0 = nowNs()
        var jobs: [(Int, Int)] = []
        for c in 0..<chunks.count { var lo = 0; while lo < chunkWords[c] { jobs.append((c, lo)); lo += slice } }
        DispatchQueue.concurrentPerform(iterations: jobs.count) { j in
            let (c, lo) = jobs[j]
            let hi = min(chunkWords[c], lo + slice), p = ptr(c), cs = seeds[c]
            var local: [Mismatch] = []
            var i = lo
            while i < hi {
                let e = expectedWord(cs, UInt32(truncatingIfNeeded: i)), a = p[i]
                if a != e { local.append(Mismatch(chunk: c, word: i, actual: a, expected: e)) }
                i += 1
            }
            if !local.isEmpty {
                box.lock.lock(); box.total += local.count
                for m in local where box.recs.count < cap { box.recs.append(m) }
                box.lock.unlock()
            }
        }
        box.recs.sort { ($0.chunk, $0.word) < ($1.chunk, $1.word) }
        return PassResult(total: box.total, recs: box.recs, seconds: Double(nowNs() - t0) / 1e9, error: nil)
    }

    /// Read `n` words starting at `first` through the GPU.
    func gpuProbe(chunk: Int, first: Int, n: Int) -> [UInt32] {
        let out = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
        let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(probePSO)
        var f = UInt32(first)
        enc.setBuffer(chunks[chunk], offset: 0, index: 0)
        enc.setBuffer(out, offset: 0, index: 1)
        enc.setBytes(&f, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(n, 256), height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let p = out.contents().assumingMemoryBound(to: UInt32.self)
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    func cpuRead(chunk: Int, word: Int) -> UInt32 { ptr(chunk).advanced(by: word).pointee }
    func globalByteOffset(chunk: Int, word: Int) -> Int {
        chunkWords[0..<chunk].reduce(0, +) * 4 + word * 4
    }
    func flipBit(chunk: Int, word: Int, bit: Int) { ptr(chunk)[word] ^= (UInt32(1) << UInt32(bit)) }

    /// Re-read one mismatching word several ways and classify it.
    func analyze(_ m: Mismatch, healBefore: (() -> Void)? = nil, healBetween: (() -> Void)? = nil) -> [String: Any] {
        let exp = expectedWord(seeds[m.chunk], UInt32(m.word))
        healBefore?()  // test hook: simulate a one-off bad read that is already gone
        let pageWords = 4096  // 16 KiB
        let first = m.word & ~(pageWords - 1)
        let n = min(pageWords, chunkWords[m.chunk] - first)
        let page1 = gpuProbe(chunk: m.chunk, first: first, n: n)
        let gpu1 = page1[m.word - first]
        let cpu1 = cpuRead(chunk: m.chunk, word: m.word)
        healBetween?()  // test hook: simulate a value that changes between re-reads
        usleep(100_000)
        let page2 = gpuProbe(chunk: m.chunk, first: first, n: n)
        let gpu2 = page2[m.word - first]
        let cpu2 = cpuRead(chunk: m.chunk, word: m.word)
        var otherBad = 0
        for k in 0..<n where first + k != m.word && (page1[k] != expectedWord(seeds[m.chunk], UInt32(first + k))) { otherBad += 1 }
        let gpuWrong = [gpu1, gpu2].map { $0 != exp }, cpuWrong = [cpu1, cpu2].map { $0 != exp }
        let kind: String
        if !gpuWrong.contains(true) && !cpuWrong.contains(true) { kind = "transient" }
        else if !gpuWrong.contains(false) && !cpuWrong.contains(false) { kind = "persistent" }
        else if !gpuWrong.contains(false) && !cpuWrong.contains(true) { kind = "gpu_only" }
        else if !cpuWrong.contains(false) && !gpuWrong.contains(true) { kind = "cpu_only" }
        else { kind = "mixed" }
        let x = m.actual ^ m.expected
        var bits: [String] = []
        for b in 0..<32 where (x >> UInt32(b)) & 1 == 1 {
            bits.append("bit \(b): expected \((m.expected >> UInt32(b)) & 1), first read \((m.actual >> UInt32(b)) & 1)")
        }
        return [
            "chunk": m.chunk, "word": m.word,
            "byte_offset": globalByteOffset(chunk: m.chunk, word: m.word),
            "byte_offset_hex": String(format: "0x%llx", globalByteOffset(chunk: m.chunk, word: m.word)),
            "expected": hex(m.expected), "first_read": hex(m.actual), "xor": hex(x), "bits": bits,
            "expected_matches_recompute": exp == m.expected,
            "gpu_reread1": hex(gpu1), "gpu_reread2": hex(gpu2), "cpu_read1": hex(cpu1), "cpu_read2": hex(cpu2),
            "other_bad_words_in_16k_page": otherBad, "class": kind,
        ]
    }
}

// MARK: - CPU load threads (also write/verify their own scratch memory)

final class BusyWorkers {
    var scratchErrors = 0, epochs = 0
    let lock = NSLock()
    func start(threads: Int, scratchBytes: Int, log: Logger) {
        for t in 0..<threads {
            Thread.detachNewThread { [self] in
                let words = scratchBytes / 4
                let p = UnsafeMutablePointer<UInt32>.allocate(capacity: words)
                var epoch: UInt32 = UInt32(t) &* 7919
                var x = 1.0
                while !stopped() {
                    epoch &+= 1
                    let key = epoch &* GOLD
                    for i in 0..<words { p[i] = fmix32(UInt32(truncatingIfNeeded: i) ^ key) }
                    for _ in 0..<200_000 { x = x * 1.0000001 + 0.5; if x > 1e6 { x = 1.0 } }  // ALU burn between memory sweeps
                    for i in 0..<words {
                        let e = fmix32(UInt32(truncatingIfNeeded: i) ^ key), a = p[i]
                        if a != e {
                            let again = p[i]
                            lock.lock(); scratchErrors += 1; lock.unlock()
                            log.emit("cpu_scratch_mismatch", ["thread": t, "word": i, "expected": hex(e), "first_read": hex(a), "reread": hex(again), "xor": hex(a ^ e)],
                                     console: "!! CPU scratch mismatch thread \(t) word \(i)")
                        }
                    }
                    lock.lock(); epochs += 1; lock.unlock()
                }
                p.deallocate()
                _ = x
            }
        }
    }
}

// MARK: - Commands

func usage() {
    print("""
    memstress info                      show this Mac, GPU memory limit, and the planned test size
    memstress selftest                  prove the checker: plant single bit flips and check they are found
    memstress run [options]
      --fraction F      share of RAM to fill (default 0.78)     --gib N   fixed size instead
      --hours H | --minutes M | --seconds S   run length (default 4 hours)
      --phase gpu|cpu   who re-reads the data (default gpu)
      --cpu-threads N   busy CPU threads, 128 MiB scratch each (default 4)
      --seed N          data seed (default: random, logged)
      --log-dir DIR     default ./logs         --label TEXT  note stored in the log
      --chunk-mib N     buffer size (default 1024)             --force   skip safety checks
      --plant-after S   test aid: flip one bit in memory after S seconds and expect it to be reported
    """)
}

struct Opts {
    var fraction = 0.78, gib: Double? = nil, seconds = 4.0 * 3600, phase = "gpu", cpuThreads = 4
    var seed = UInt64.random(in: 1...UInt64.max), logDir = "logs", label = "", chunkMiB = 1024, force = false, plantAfter: Double? = nil
}
func parseOpts(_ a: [String]) -> Opts {
    var o = Opts(), i = 0
    func val() -> String { i += 1; guard i < a.count else { usage(); exit(2) }; return a[i] }
    while i < a.count {
        switch a[i] {
        case "--fraction": o.fraction = Double(val()) ?? o.fraction
        case "--gib": o.gib = Double(val())
        case "--hours": o.seconds = (Double(val()) ?? 4) * 3600
        case "--minutes": o.seconds = (Double(val()) ?? 60) * 60
        case "--seconds": o.seconds = Double(val()) ?? 60
        case "--phase": o.phase = val()
        case "--cpu-threads": o.cpuThreads = Int(val()) ?? 4
        case "--seed": o.seed = UInt64(val()) ?? o.seed
        case "--log-dir": o.logDir = val()
        case "--label": o.label = val()
        case "--chunk-mib": o.chunkMiB = Int(val()) ?? 1024
        case "--force": o.force = true
        case "--plant-after": o.plantAfter = Double(val())
        default: print("unknown option \(a[i])"); usage(); exit(2)
        }
        i += 1
    }
    return o
}

func targetBytes(_ o: Opts) -> Int {
    let mib = 1 << 20
    let b = o.gib != nil ? Int(o.gib! * 1073741824.0) : Int(Double(sysctlInt("hw.memsize") ?? 0) * o.fraction)
    return b / mib * mib
}

func cmdInfo(_ o: Opts) {
    guard let dev = MTLCreateSystemDefaultDevice() else { print("no Metal device"); exit(1) }
    let mem = Int(sysctlInt("hw.memsize") ?? 0)
    let target = targetBytes(o)
    let rec = Int(dev.recommendedMaxWorkingSetSize)
    print("Model:            \(sysctlString("hw.model") ?? "?")  \(sysctlString("machdep.cpu.brand_string") ?? "")")
    print("RAM:              \(gib(mem))   macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
    print("GPU:              \(dev.name)   unified memory: \(dev.hasUnifiedMemory)")
    print("GPU working set:  \(gib(rec)) recommended max   (max single buffer \(gib(dev.maxBufferLength)))")
    print("iogpu.wired_limit_mb = \(sysctlInt("iogpu.wired_limit_mb").map(String.init) ?? "?")   (0 = macOS default)")
    print("Available now:    ~\(gib(Int(max(vmAvailableBytes(), 0)))) free/reclaimable    swap used: \(gib(Int(max(swapUsedBytes(), 0))))")
    let scratch = o.cpuThreads * (128 << 20)
    print("Planned test:     \(gib(target)) total = \(gib(target - scratch)) in GPU buffers + \(gib(scratch)) CPU scratch (\(String(format: "%.0f", Double(target) / Double(mem) * 100))% of RAM)")
    if target - scratch > rec {
        let needMiB = (target >> 20) + 3072
        print("""

        !! The GPU working-set limit (\(gib(rec))) is smaller than the planned test.
           Raise it (needs sudo; lasts until reboot):   sudo sysctl iogpu.wired_limit_mb=\(needMiB)
           Put it back (or just reboot):                sudo sysctl iogpu.wired_limit_mb=0
           Then run `memstress info` again and confirm the working set grew.
        """)
    } else { print("GPU limit OK for the planned size.") }
    print("ECC/retired sysctls: \(eccSysctlLines().isEmpty ? "none exposed on this Mac" : eccSysctlLines().joined(separator: "; "))")
    print("Panic files:      \(panicFiles().isEmpty ? "none" : panicFiles().joined(separator: ", "))")
}

func cmdSelfTest(_ o: Opts) {
    guard let dev = MTLCreateSystemDefaultDevice() else { print("no Metal device"); exit(1) }
    let chunk = 64 << 20, total = 4 * chunk + (24 << 20)  // 4 full chunks + a short last one: tests indexing and the tail
    guard let r = Region(dev: dev, totalBytes: total, chunkBytes: chunk, seed: 0xC0FFEE) else { exit(1) }
    var failures = 0
    func check(_ name: String, _ ok: Bool, _ detail: String = "") {
        print("  [\(ok ? "PASS" : "FAIL")] \(name) \(detail)"); if !ok { failures += 1 }
    }
    print("selftest region: \(gib(r.totalBytes)) in \(r.chunks.count) buffers (last one short)")
    r.fill()
    let g0 = r.gpuPass(), c0 = r.cpuPass()
    check("clean data: GPU pass finds nothing (GPU and CPU agree on the pattern)", g0.total == 0 && g0.error == nil, "found \(g0.total)")
    check("clean data: CPU pass finds nothing", c0.total == 0, "found \(c0.total)")

    struct Plant { var chunk: Int; var word: Int; var hint: Int; var oneToZero: Bool; var name: String }
    let last = r.chunks.count - 1
    let plants = [
        Plant(chunk: 0, word: 0, hint: 0, oneToZero: true, name: "very first word"),
        Plant(chunk: 1, word: 12_345_678, hint: 17, oneToZero: true, name: "middle of chunk 1, 1->0"),
        Plant(chunk: 3, word: 7_777_777, hint: 13, oneToZero: false, name: "middle of chunk 3, 0->1"),
        Plant(chunk: 2, word: r.chunkWords[2] - 1, hint: 31, oneToZero: false, name: "last word of chunk 2"),
        Plant(chunk: last, word: r.chunkWords[last] - 1, hint: 5, oneToZero: true, name: "very last word of the region"),
    ]
    func bitFor(_ p: Plant) -> Int {
        let e = expectedWord(r.seeds[p.chunk], UInt32(p.word))
        for k in 0..<32 { let b = (p.hint + k) % 32; if ((e >> UInt32(b)) & 1 == 1) == p.oneToZero { return b } }
        return p.hint
    }
    for p in plants {
        let bit = bitFor(p), e = expectedWord(r.seeds[p.chunk], UInt32(p.word))
        print("\nplant: \(p.name): chunk \(p.chunk) word \(p.word) (byte offset \(String(format: "0x%llx", r.globalByteOffset(chunk: p.chunk, word: p.word)))), flip bit \(bit) (\(p.oneToZero ? "1->0" : "0->1")), expected \(hex(e))")
        r.flipBit(chunk: p.chunk, word: p.word, bit: bit)
        let want = Mismatch(chunk: p.chunk, word: p.word, actual: e ^ (1 << UInt32(bit)), expected: e)
        for (who, res) in [("GPU", r.gpuPass()), ("CPU", r.cpuPass())] {
            let m = res.recs.first
            check("\(who) reports exactly one mismatch at the planted position",
                  res.total == 1 && m?.chunk == want.chunk && m?.word == want.word && m?.actual == want.actual && m?.expected == want.expected,
                  "-> \(res.total) found" + (m.map { ": chunk \($0.chunk) word \($0.word) expected \(hex($0.expected)) actual \(hex($0.actual)) xor \(hex($0.actual ^ $0.expected))" } ?? ""))
        }
        let a = r.analyze(want)
        check("a bit that stays wrong is classed persistent, with the right bit", a["class"] as? String == "persistent" && a["xor"] as? String == hex(1 << UInt32(bit)),
              "-> \(a["class"] ?? "?"), \((a["bits"] as? [String])?.joined(separator: ", ") ?? "")")
        let t = r.analyze(want, healBefore: { r.flipBit(chunk: p.chunk, word: p.word, bit: bit) })  // one-off bad read, correct on every re-read
        check("a one-off bad read that re-reads correctly is classed transient", t["class"] as? String == "transient", "-> \(t["class"] ?? "?")")
        r.flipBit(chunk: p.chunk, word: p.word, bit: bit)
        let x = r.analyze(want, healBetween: { r.flipBit(chunk: p.chunk, word: p.word, bit: bit) })  // wrong, then right
        check("wrong on the first re-read, right on the second is classed mixed (counted separately)", x["class"] as? String == "mixed", "-> \(x["class"] ?? "?")")
        let again = r.gpuPass()
        check("after healing, GPU pass is clean again", again.total == 0, "found \(again.total)")
    }
    print("\nplant all \(plants.count) at once:")
    var wants: [Mismatch] = []
    for p in plants {
        let bit = bitFor(p), e = expectedWord(r.seeds[p.chunk], UInt32(p.word))
        r.flipBit(chunk: p.chunk, word: p.word, bit: bit)
        wants.append(Mismatch(chunk: p.chunk, word: p.word, actual: e ^ (1 << UInt32(bit)), expected: e))
    }
    wants.sort { ($0.chunk, $0.word) < ($1.chunk, $1.word) }
    for (who, res) in [("GPU", r.gpuPass()), ("CPU", r.cpuPass())] {
        let same = res.recs.count == wants.count && zip(res.recs, wants).allSatisfy { $0.chunk == $1.chunk && $0.word == $1.word && $0.actual == $1.actual && $0.expected == $1.expected }
        check("\(who) finds all \(plants.count) and nothing else", same, "found \(res.total)")
    }
    print(failures == 0 ? "\nSELFTEST PASSED" : "\nSELFTEST FAILED (\(failures) checks)")
    exit(failures == 0 ? 0 : 1)
}

func cmdRun(_ o: Opts) {
    guard let dev = MTLCreateSystemDefaultDevice() else { print("no Metal device"); exit(1) }
    let mem = Int(sysctlInt("hw.memsize") ?? 0)
    let scratch = 128 << 20
    let target = targetBytes(o), regionBytes = target - o.cpuThreads * scratch
    if !o.force {
        if o.phase == "gpu" && regionBytes > Int(dev.recommendedMaxWorkingSetSize) {
            print("GPU working-set limit \(gib(Int(dev.recommendedMaxWorkingSetSize))) is below the planned \(gib(regionBytes)). Run `memstress info` for the sudo command, or use --gib / --force.")
            exit(1)
        }
        let avail = Int(max(vmAvailableBytes(), 0))
        if target > avail + (2 << 30) {
            print("Only ~\(gib(avail)) is free or reclaimable but the test wants \(gib(target)); it would swap. Quit apps, lower --fraction, or use --force.")
            exit(1)
        }
    }
    try? FileManager.default.createDirectory(atPath: o.logDir, withIntermediateDirectories: true)
    let df = DateFormatter(); df.dateFormat = "yyyyMMdd-HHmmss"
    let logPath = "\(o.logDir)/run-\(df.string(from: Date()))-\(o.phase).jsonl"
    let log = Logger(path: logPath)
    for s in [SIGINT, SIGTERM] { signal(s) { _ in requestStop() } }
    let activity = ProcessInfo.processInfo.beginActivity(options: [.idleSystemSleepDisabled, .userInitiated], reason: "memory stress test")
    _ = activity

    let swap0 = swapUsedBytes()
    log.emit("start", [
        "tool": "memstress", "phase": o.phase, "label": o.label, "seed": String(o.seed), "chunk_mib": o.chunkMiB,
        "target_bytes": target, "region_bytes": regionBytes, "cpu_threads": o.cpuThreads, "duration_s": o.seconds,
        "model": sysctlString("hw.model") ?? "", "chip": sysctlString("machdep.cpu.brand_string") ?? "", "ram_bytes": mem,
        "macos": ProcessInfo.processInfo.operatingSystemVersionString, "boottime": sysctlString("kern.boottime") ?? "",
        "wired_limit_mb": sysctlInt("iogpu.wired_limit_mb") ?? -1, "gpu_working_set": Int(dev.recommendedMaxWorkingSetSize),
        "swap_used_bytes": swap0, "ecc_sysctl": eccSysctlLines(), "panic_files_at_start": panicFiles(),
        "full_fsync": true, "log": logPath,
    ], console: "log: \(logPath)\nplan: \(gib(regionBytes)) region + \(o.cpuThreads) x 128 MiB CPU scratch, phase \(o.phase), \(Int(o.seconds)) s, seed \(o.seed)")

    guard let region = Region(dev: dev, totalBytes: regionBytes, chunkBytes: o.chunkMiB << 20, seed: o.seed) else {
        log.emit("end", ["reason": "allocation_failed"], console: "allocation failed"); exit(1)
    }
    let tFill = nowNs()
    region.fill { c in if c % 8 == 7 || c == region.chunks.count - 1 { print("  filled \(c + 1)/\(region.chunks.count) buffers") } }
    log.emit("fill_done", ["seconds": Double(nowNs() - tFill) / 1e9, "bytes": region.totalBytes, "swap_used_bytes": swapUsedBytes()],
             console: "wrote \(gib(region.totalBytes)) once in \(String(format: "%.1f", Double(nowNs() - tFill) / 1e9)) s; now re-reading")

    let workers = BusyWorkers()
    workers.start(threads: o.cpuThreads, scratchBytes: scratch, log: log)

    let tStart = nowNs(), deadline = tStart + UInt64(o.seconds * 1e9)
    var passes = 0, bytesChecked = 0, lastBeat = tStart, lastSummary: UInt64 = 0
    var wordsBad = 0
    var known = Set<Int>(), classCounts: [String: Int] = [:]
    var reason = "completed"
    var lastPassSecs = 0.0, firstBadAt: Double? = nil

    func heartbeat() {
        let el = Double(nowNs() - tStart) / 1e9
        let swapNow = swapUsedBytes()
        let rate = lastPassSecs > 0 ? Double(region.totalBytes) / lastPassSecs / 1e9 : 0
        log.emit("heartbeat", [
            "elapsed_s": el, "passes": passes, "bytes_checked": bytesChecked, "tib_checked": Double(bytesChecked) / 1099511627776.0,
            "last_pass_s": lastPassSecs, "read_gbps": rate, "bad_words_total": wordsBad, "distinct_bad_locations": known.count,
            "classes": classCounts, "cpu_scratch_errors": workers.scratchErrors, "cpu_scratch_epochs": workers.epochs,
            "swap_used_bytes": swapNow, "swap_growth_bytes": swapNow - swap0, "thermal_state": ProcessInfo.processInfo.thermalState.rawValue,
        ], console: String(format: "[%6.0f s] pass %d, %.2f TiB checked, %.0f GB/s, bad words %d (%@), cpu scratch errors %d, swap +%d MiB",
                           el, passes, Double(bytesChecked) / 1099511627776.0, rate, wordsBad, classCounts.description, workers.scratchErrors, (swapNow - swap0) >> 20))
    }

    var planted = false
    while nowNs() < deadline && !stopped() {
        if let pa = o.plantAfter, !planted, Double(nowNs() - tStart) / 1e9 >= pa {
            planted = true
            let c = region.chunks.count - 1, w = 12_345
            let e = expectedWord(region.seeds[c], UInt32(w)); let bit = (e & 0x400 != 0) ? 10 : 11  // prefer a 1->0 flip
            region.flipBit(chunk: c, word: w, bit: bit)
            log.emit("planted", ["chunk": c, "word": w, "bit": bit, "byte_offset": region.globalByteOffset(chunk: c, word: w), "byte_offset_hex": String(format: "0x%llx", region.globalByteOffset(chunk: c, word: w)), "expected": hex(e)],
                     console: "planted a test bit flip: chunk \(c) word \(w) bit \(bit) (byte offset \(String(format: "0x%llx", region.globalByteOffset(chunk: c, word: w))))")
        }
        let res = o.phase == "cpu" ? region.cpuPass() : region.gpuPass()
        if let e = res.error { log.emit("gpu_error", ["error": e, "pass": passes], console: "GPU error: \(e)"); reason = "gpu_error"; break }
        passes += 1; bytesChecked += region.totalBytes; lastPassSecs = res.seconds
        if res.total > 0 {
            wordsBad += res.total
            if firstBadAt == nil { firstBadAt = Double(nowNs() - tStart) / 1e9 }
            let fresh = res.recs.filter { !known.contains($0.chunk << 32 | $0.word) }
            var detailed = 0
            for m in fresh.prefix(64) {
                known.insert(m.chunk << 32 | m.word)
                var d = region.analyze(m)
                d["pass"] = passes; d["elapsed_s"] = Double(nowNs() - tStart) / 1e9
                let kind = d["class"] as! String
                classCounts[kind, default: 0] += 1; detailed += 1
                log.emit("mismatch", d, console: "!! MISMATCH \(kind): byte offset \(d["byte_offset_hex"]!) expected \(d["expected"]!) read \(d["first_read"]!) (\((d["bits"] as! [String]).joined(separator: "; "))) re-reads gpu \(d["gpu_reread1"]!)/\(d["gpu_reread2"]!) cpu \(d["cpu_read1"]!)/\(d["cpu_read2"]!)")
            }
            for m in fresh.dropFirst(64) { known.insert(m.chunk << 32 | m.word) }
            // Pass summary: always when something new appeared, else at most every 10 s (a persistent fault would repeat every pass).
            if !fresh.isEmpty || nowNs() - lastSummary > 10_000_000_000 {
                lastSummary = nowNs()
                log.emit("pass_mismatch", ["pass": passes, "bad_words_this_pass": res.total, "recorded": res.recs.count, "new_locations": fresh.count, "detailed": detailed,
                                           "known_locations_seen_again": res.recs.count - fresh.count], console: "pass \(passes): \(res.total) bad words (\(fresh.count) new locations)")
            }
        }
        if nowNs() - lastBeat >= 30_000_000_000 { heartbeat(); lastBeat = nowNs() }
    }
    if stopped() && reason == "completed" { reason = "interrupted_by_signal" }
    requestStop()
    heartbeat()
    let el = Double(nowNs() - tStart) / 1e9
    let persistent = classCounts["persistent", default: 0], transient = classCounts["transient", default: 0]
    log.emit("end", [
        "reason": reason, "elapsed_s": el, "passes": passes, "bytes_checked": bytesChecked, "tib_checked": Double(bytesChecked) / 1099511627776.0,
        "bad_words_total": wordsBad, "distinct_bad_locations": known.count, "classes": classCounts, "persistent": persistent, "transient": transient,
        "first_bad_at_s": firstBadAt as Any? ?? NSNull(), "cpu_scratch_errors": workers.scratchErrors,
        "ecc_sysctl": eccSysctlLines(), "panic_files_at_end": panicFiles(), "swap_growth_bytes": swapUsedBytes() - swap0,
    ], console: String(format: "done (%@): %d passes, %.2f TiB checked in %.0f s. persistent %d, transient %d, other %d, cpu scratch errors %d",
                       reason, passes, Double(bytesChecked) / 1099511627776.0, el, persistent, transient,
                       classCounts.values.reduce(0, +) - persistent - transient, workers.scratchErrors))
    exit(persistent > 0 ? 3 : (wordsBad > 0 || workers.scratchErrors > 0 ? 4 : 0))
}

let args = Array(CommandLine.arguments.dropFirst())
switch args.first {
case "info": cmdInfo(parseOpts(Array(args.dropFirst())))
case "selftest": cmdSelfTest(parseOpts(Array(args.dropFirst())))
case "run": cmdRun(parseOpts(Array(args.dropFirst())))
default: usage(); exit(2)
}
