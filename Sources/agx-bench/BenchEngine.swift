import Darwin
import Foundation
import Metal

#if !arch(arm64)
#error("agx-bench targets Apple Silicon (arm64)")
#endif

struct BenchError: LocalizedError {
    var message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct LaunchPlan {
    var logical: Int
    var grid: Int
    var threadgroup: Int
}

struct KernelReport {
    var name: String
    var source: String
    var deviceName: String
    var threadExecutionWidth: Int
    var logical: Int
    var workThreads: Int
    var dispatched: Int
    var rows: Int
    var cols: Int
    var bytes: Int
    var flops: Int
    var formula: String
    var samplesMs: [Double]
    var verified: String
}

enum BenchReport {
    static func render(reports: [KernelReport], warmup: Int, iterations: Int) -> String {
        var lines: [String] = []
        if let first = reports.first {
            lines.append("device: \(first.deviceName)")
            lines.append("threadExecutionWidth: \(first.threadExecutionWidth)")
        }
        lines.append("timer: MTLCommandBuffer.gpuStartTime / gpuEndTime")
        lines.append("warmup: \(warmup)")
        lines.append("iters: \(iterations)")
        lines.append("rates: median (p50) GPU interval")
        lines.append("")
        for report in reports {
            let dist = distribution(report.samplesMs)
            lines.append("kernel: \(report.name)")
            lines.append("source: \(report.source)")
            lines.append("problem_size: \(report.logical)")
            lines.append("work_threads: \(report.workThreads)")
            lines.append("dispatched_threads: \(report.dispatched)")
            if report.name.hasPrefix("gemv_") {
                lines.append("rows: \(report.rows)")
                lines.append("cols: \(report.cols)")
            }
            lines.append("bytes: \(report.bytes)")
            lines.append("flops: \(report.flops)")
            lines.append("formula: \(report.formula)")
            lines.append(String(
                format: "ms min/p50/p95/mean: %.4f / %.4f / %.4f / %.4f",
                dist.min, dist.p50, dist.p95, dist.mean
            ))
            lines.append("GB/s (p50): \(rate(report.bytes, dist.p50, scale: 1e9))")
            lines.append("GB/s (min): \(rate(report.bytes, dist.min, scale: 1e9))")
            lines.append("GFLOP/s (p50): \(rate(report.flops, dist.p50, scale: 1e9))")
            lines.append("TFLOP/s (p50): \(rate(report.flops, dist.p50, scale: 1e12))")
            lines.append("verify: \(report.verified)")
            lines.append("")
        }
        lines.append("| kernel | min ms | p50 ms | p95 ms | mean ms | GB/s | GFLOP/s | TFLOP/s | verify |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for report in reports {
            let dist = distribution(report.samplesMs)
            lines.append(String(
                format: "| %@ | %.4f | %.4f | %.4f | %.4f | %@ | %@ | %@ | %@ |",
                report.name,
                dist.min,
                dist.p50,
                dist.p95,
                dist.mean,
                rate(report.bytes, dist.p50, scale: 1e9),
                rate(report.flops, dist.p50, scale: 1e9),
                rate(report.flops, dist.p50, scale: 1e12),
                report.verified.replacingOccurrences(of: "|", with: "/")
            ))
        }
        lines.append("")
        return lines.joined(separator: "\n")
    }

    static func writeJSON(_ reports: [KernelReport], warmup: Int, iterations: Int, to url: URL) throws {
        let kernels: [[String: Any]] = reports.map { report in
            let dist = distribution(report.samplesMs)
            return [
                "name": report.name,
                "source": report.source,
                "device": report.deviceName,
                "threadExecutionWidth": report.threadExecutionWidth,
                "problemSize": report.logical,
                "workThreads": report.workThreads,
                "dispatchedThreads": report.dispatched,
                "rows": report.rows,
                "cols": report.cols,
                "bytes": report.bytes,
                "flops": report.flops,
                "formula": report.formula,
                "warmup": warmup,
                "iters": iterations,
                "ms": [
                    "min": dist.min,
                    "p50": dist.p50,
                    "p95": dist.p95,
                    "mean": dist.mean,
                ] as [String: Any],
                "gbps_p50": numericRate(report.bytes, dist.p50, scale: 1e9),
                "gbps_min": numericRate(report.bytes, dist.min, scale: 1e9),
                "gflops_p50": numericRate(report.flops, dist.p50, scale: 1e9),
                "tflops_p50": numericRate(report.flops, dist.p50, scale: 1e12),
                "verify": report.verified,
            ]
        }
        let object: [String: Any] = [
            "timer": "MTLCommandBuffer.gpuStartTime/gpuEndTime",
            "kernels": kernels,
        ]
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url)
    }

    static func rate(_ amount: Int, _ ms: Double, scale: Double) -> String {
        guard amount > 0, ms > 0 else { return "—" }
        return String(format: "%.3f", Double(amount) / (ms / 1000.0) / scale)
    }

    static func numericRate(_ amount: Int, _ ms: Double, scale: Double) -> Double {
        guard amount > 0, ms > 0 else { return 0 }
        return Double(amount) / (ms / 1000.0) / scale
    }
}

struct Distribution {
    var min: Double
    var p50: Double
    var p95: Double
    var mean: Double
}

func distribution(_ samples: [Double]) -> Distribution {
    let sorted = samples.sorted()
    let mean = samples.reduce(0, +) / Double(samples.count)
    return Distribution(
        min: sorted[0],
        p50: percentile(sorted, 0.50),
        p95: percentile(sorted, 0.95),
        mean: mean
    )
}

func percentile(_ sorted: [Double], _ p: Double) -> Double {
    if sorted.count == 1 { return sorted[0] }
    let position = p * Double(sorted.count - 1)
    let lower = Int(position)
    let upper = min(lower + 1, sorted.count - 1)
    let fraction = position - Double(lower)
    return sorted[lower] * (1 - fraction) + sorted[upper] * fraction
}

final class BenchEngine {
    static let suite = ["vec_add", "fma_throughput", "mem_copy", "gemv_fp16"]
    static let knownKernels = [
        "probe_noop", "probe_add_const", "vec_add", "fma_throughput", "mem_copy",
        "gemv_fp16", "gemv_fp16_simd", "gemv_fp16_multirow", "gemv_fp16_tuned",
    ]
    static let fmaIterations = 64
    static let fmaFlopsPerThread = 4 * fmaIterations * 2

    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let shaders: URL

    init(shaders explicit: String?) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw BenchError("MTLCreateSystemDefaultDevice returned nil")
        }
        guard let queue = device.makeCommandQueue() else {
            throw BenchError("makeCommandQueue failed")
        }
        self.device = device
        self.queue = queue
        self.shaders = try Self.locateShaders(explicit)
    }

    func dumpArchive(kernel: String, to url: URL) throws {
        guard Self.knownKernels.contains(kernel) else {
            throw BenchError("unknown kernel \(kernel)")
        }
        let function = try compile(kernel)
        let descriptor = MTLBinaryArchiveDescriptor()
        let archive = try device.makeBinaryArchive(descriptor: descriptor)
        let pipeline = makePipelineDescriptor(function: function, archives: [])
        try archive.addComputePipelineFunctions(descriptor: pipeline)
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue {
            throw BenchError("refusing to write an archive over the directory \(url.path)")
        }
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let temp = parent.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        do {
            try archive.serialize(to: temp)
            if FileManager.default.fileExists(atPath: url.path) {
                _ = try FileManager.default.replaceItemAt(url, withItemAt: temp)
            } else {
                try FileManager.default.moveItem(at: temp, to: url)
            }
        } catch {
            try? FileManager.default.removeItem(at: temp)
            throw error
        }
        let bytes = try Data(contentsOf: url).count
        let message = """
        wrote \(url.path) (\(bytes) bytes)
        kernel: \(kernel)
        device: \(device.name)
        next: python3 tools/agx_archive.py inspect \(url.path)

        """
        FileHandle.standardOutput.write(Data(message.utf8))
    }

    func measure(
        kernel: String,
        elements: Int,
        rows: Int,
        cols: Int,
        warmup: Int,
        iterations: Int,
        threadgroup: Int,
        scale: Float,
        expectedAdd: Float,
        archive archiveURL: URL?,
        verify: Bool
    ) throws -> KernelReport {
        let work = try spec(for: kernel, elements: elements, rows: rows, cols: cols)
        let function = try compile(kernel)
        let source: String
        let pipeline: any MTLComputePipelineState
        if let archiveURL {
            let descriptor = MTLBinaryArchiveDescriptor()
            descriptor.url = archiveURL
            let archive = try device.makeBinaryArchive(descriptor: descriptor)
            let pipelineDescriptor = makePipelineDescriptor(function: function, archives: [archive])
            pipeline = try device.makeComputePipelineState(
                descriptor: pipelineDescriptor,
                options: [.failOnBinaryArchiveMiss],
                reflection: nil
            )
            source = "binary-archive failOnBinaryArchiveMiss"
        } else {
            let pipelineDescriptor = makePipelineDescriptor(function: function, archives: [])
            pipeline = try device.makeComputePipelineState(
                descriptor: pipelineDescriptor,
                options: [],
                reflection: nil
            )
            source = "metal-compile"
        }
        let plan = try planLaunch(
            logical: work.logicalThreads,
            requested: threadgroup,
            width: max(pipeline.threadExecutionWidth, 1),
            maxThreads: max(pipeline.maxTotalThreadsPerThreadgroup, 1)
        )

        let buffers = try makeBuffers(work: work, scale: scale)
        for _ in 0..<warmup {
            _ = try launch(pipeline: pipeline, buffers: buffers, plan: plan, record: false)
        }
        var samples: [Double] = []
        samples.reserveCapacity(iterations)
        for _ in 0..<iterations {
            samples.append(try launch(pipeline: pipeline, buffers: buffers, plan: plan, record: true))
        }
        let verified = verify
            ? try check(work: work, buffers: buffers, scale: scale, expectedAdd: expectedAdd)
            : "skipped"
        return KernelReport(
            name: kernel,
            source: source,
            deviceName: device.name,
            threadExecutionWidth: pipeline.threadExecutionWidth,
            logical: work.elements,
            workThreads: work.logicalThreads,
            dispatched: plan.grid,
            rows: rows,
            cols: cols,
            bytes: work.bytes,
            flops: work.flops,
            formula: work.formula,
            samplesMs: samples,
            verified: verified
        )
    }

    // Dump and reload must share these fields. They are the lookup key the
    // archive is matched on. The AGX bytes are the payload, not the key.
    // mathMode is set at compile time for the same reason.
    private func makePipelineDescriptor(
        function: any MTLFunction,
        archives: [any MTLBinaryArchive]
    ) -> MTLComputePipelineDescriptor {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.label = function.name
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        descriptor.maxTotalThreadsPerThreadgroup = 1024
        if !archives.isEmpty {
            descriptor.binaryArchives = archives
        }
        return descriptor
    }

    private func compile(_ name: String) throws -> any MTLFunction {
        let source = try String(contentsOf: shaders, encoding: .utf8)
        let options = MTLCompileOptions()
        // .safe keeps the 1.0f add and the fma() calls intact for ISA diffs.
        options.mathMode = .safe
        let library: any MTLLibrary
        do {
            library = try device.makeLibrary(source: source, options: options)
        } catch {
            throw BenchError("metal compile failed: \(error.localizedDescription)")
        }
        guard let function = library.makeFunction(name: name) else {
            throw BenchError("kernel \(name) is not in \(shaders.path)")
        }
        return function
    }

    private func launch(
        pipeline: any MTLComputePipelineState,
        buffers: [any MTLBuffer],
        plan: LaunchPlan,
        record: Bool
    ) throws -> Double {
        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw BenchError("makeCommandBuffer failed")
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw BenchError("makeComputeCommandEncoder failed")
        }
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index)
        }
        encoder.dispatchThreads(
            MTLSize(width: plan.grid, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: plan.threadgroup, height: 1, depth: 1)
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if commandBuffer.status != .completed {
            let detail = commandBuffer.error.map { String(describing: $0) } ?? "no NSError"
            throw BenchError("command buffer status \(commandBuffer.status) \(detail)")
        }
        let seconds = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
        if record && seconds <= 0 {
            throw BenchError(
                "GPU timestamp was \(seconds) s (gpuStartTime=\(commandBuffer.gpuStartTime), gpuEndTime=\(commandBuffer.gpuEndTime))"
            )
        }
        return seconds * 1000.0
    }

    private func planLaunch(
        logical: Int, requested: Int, width: Int, maxThreads: Int
    ) throws -> LaunchPlan {
        let quantum = max(width, 1)
        if maxThreads < quantum {
            throw BenchError(
                "pipeline allows \(maxThreads) threads per threadgroup, below execution width \(quantum)"
            )
        }
        let capped = min(max(requested, quantum), maxThreads)
        let threadgroup = max(quantum, (capped / quantum) * quantum)
        let count = max(logical, 1)
        let (padded, padOverflow) = count.addingReportingOverflow(threadgroup - 1)
        if padOverflow {
            throw BenchError("dispatch grid does not fit in a host integer")
        }
        let groups = padded / threadgroup
        let (grid, gridOverflow) = groups.multipliedReportingOverflow(by: threadgroup)
        if gridOverflow {
            throw BenchError("dispatch grid does not fit in a host integer")
        }
        return LaunchPlan(logical: count, grid: grid, threadgroup: threadgroup)
    }

    private func makeBuffers(work: Work, scale: Float) throws -> [any MTLBuffer] {
        if work.paramCount > Int(UInt32.max) || work.rows > Int(UInt32.max) || work.cols > Int(UInt32.max) {
            throw BenchError("dimension does not fit in a Metal uint")
        }
        let params = try paramsBuffer(
            count: UInt32(work.paramCount),
            rows: UInt32(work.rows),
            cols: UInt32(work.cols),
            scale: scale
        )
        switch work.kind {
        case .noop:
            return [params]
        case .addConst:
            let input = (0..<work.elements).map { Float($0) }
            return [
                try floatBuffer(input),
                try zeroBuffer(byteCount: work.elements * 4),
                params,
            ]
        case .vecAdd:
            let a = (0..<work.elements).map { Float($0 % 1024) * (0.001 as Float) }
            let b = [Float](repeating: 1, count: work.elements)
            return [
                try floatBuffer(a),
                try floatBuffer(b),
                try zeroBuffer(byteCount: work.elements * 4),
                params,
            ]
        case .fma:
            return [
                try zeroBuffer(byteCount: work.elements * 4),
                params,
            ]
        case .copy:
            let values = (0..<work.elements).map { Float($0 % 4096) * (0.25 as Float) }
            return [
                try floatBuffer(values),
                try zeroBuffer(byteCount: work.elements * 4),
                params,
            ]
        case .gemv:
            let matrix = (0..<(work.rows * work.cols)).map { gemvValue($0) }
            let vector = (0..<work.cols).map { gemvValue($0 + 3) }
            return [
                try halfBuffer(matrix),
                try halfBuffer(vector),
                try zeroBuffer(byteCount: work.rows * 2),
                params,
            ]
        }
    }

    private func check(
        work: Work, buffers: [any MTLBuffer], scale: Float, expectedAdd: Float
    ) throws -> String {
        switch work.kind {
        case .noop:
            return "pass (completed)"
        case .addConst:
            let got = readFloats(buffers[1], count: work.elements)
            for index in 0..<work.elements {
                let value = got[index]
                let expect = Float(index) + expectedAdd
                if !value.isFinite || value.bitPattern != expect.bitPattern {
                    throw BenchError("verify probe_add_const index \(index): gpu \(value) expected \(expect)")
                }
            }
            return "pass (\(work.elements)/\(work.elements) exact, addend \(expectedAdd))"
        case .vecAdd:
            let got = readFloats(buffers[2], count: work.elements)
            for index in 0..<work.elements {
                let expect = Float(index % 1024) * (0.001 as Float) + Float(1)
                if got[index].bitPattern != expect.bitPattern {
                    throw BenchError("verify vec_add index \(index): gpu \(got[index]) expected \(expect)")
                }
            }
            return "pass (\(work.elements)/\(work.elements) exact)"
        case .fma:
            let got = readFloats(buffers[0], count: work.elements)
            let sample = min(32, work.elements)
            var maxError: Float = 0
            for index in 0..<sample {
                let value = got[index]
                let expect = fmaReference(tid: index, scale: scale)
                if !value.isFinite || !expect.isFinite {
                    throw BenchError("verify fma_throughput tid \(index): gpu \(value) expected \(expect)")
                }
                let error = abs(value - expect)
                maxError = max(maxError, error)
                let limit = max(Float(1e-4), Float(1e-5) * abs(expect))
                if error > limit {
                    throw BenchError("verify fma_throughput tid \(index): gpu \(got[index]) expected \(expect)")
                }
            }
            return String(
                format: "pass (%d/%d threads, max abs %.3g)",
                sample, work.elements, Double(maxError)
            )
        case .copy:
            let src = readFloats(buffers[0], count: work.elements)
            let dst = readFloats(buffers[1], count: work.elements)
            for index in 0..<work.elements {
                if src[index].bitPattern != dst[index].bitPattern {
                    throw BenchError("verify mem_copy index \(index): dst \(dst[index]) src \(src[index])")
                }
            }
            return "pass (\(work.elements)/\(work.elements) exact)"
        case .gemv:
            let y = readHalf(buffers[2], count: work.rows)
            let xVals = (0..<work.cols).map { Float(Float16(gemvValue($0 + 3))) }
            let periodVals = (0..<17).map { Float(Float16(Float($0 - 8) / Float(8))) }
            // Since gemvValue(base + col) depends only on (base + col) % 17, precompute
            // the 17 possible dot products for phase = base % 17 (exact for all rows!).
            var phaseDot = [Float](repeating: 0, count: 17)
            for phase in 0..<17 {
                var acc: Float = 0
                var idx = phase
                for col in 0..<work.cols {
                    acc += periodVals[idx] * xVals[col]
                    idx += 1
                    if idx == 17 { idx = 0 }
                }
                phaseDot[phase] = Float(Float16(acc))
            }
            var maxError: Float = 0
            for row in 0..<work.rows {
                let expect = phaseDot[(row * work.cols) % 17]
                let value = y[row]
                if !value.isFinite || !expect.isFinite {
                    throw BenchError("verify gemv row \(row): gpu \(value) expected \(expect)")
                }
                let error = abs(value - expect)
                maxError = max(maxError, error)
                let limit = max(Float(0.02), Float(0.002) * abs(expect))
                if error > limit {
                    throw BenchError("verify gemv row \(row): gpu \(value) expected \(expect)")
                }
            }
            return String(
                format: "pass (%d/%d rows, max abs %.3g)",
                work.rows, work.rows, Double(maxError)
            )
        }
    }

    private func fmaReference(tid: Int, scale: Float) -> Float {
        let mul = Float(0.0009765625)
        let step = Float(1.25)
        let add = Float(0.125)
        let x = Float(tid) * mul + scale
        var a0 = x
        var a1 = x + Float(1)
        var a2 = x + Float(2)
        var a3 = x + Float(3)
        for _ in 0..<Self.fmaIterations {
            a0 = fma(a0, step, add)
            a1 = fma(a1, step, add)
            a2 = fma(a2, step, add)
            a3 = fma(a3, step, add)
        }
        return (a0 + a1) + (a2 + a3)
    }

    private func gemvValue(_ index: Int) -> Float {
        Float((index % 17) - 8) / Float(8)
    }

    private func paramsBuffer(count: UInt32, rows: UInt32, cols: UInt32, scale: Float) throws -> any MTLBuffer {
        var raw = Data()
        append(count.littleEndian, to: &raw)
        append(rows.littleEndian, to: &raw)
        append(cols.littleEndian, to: &raw)
        append(scale.bitPattern.littleEndian, to: &raw)
        precondition(raw.count == 16)
        return try makeBuffer(raw)
    }

    private func append(_ value: UInt32, to data: inout Data) {
        var copy = value
        withUnsafeBytes(of: &copy) { data.append(contentsOf: $0) }
    }

    private func floatBuffer(_ values: [Float]) throws -> any MTLBuffer {
        try values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                throw BenchError("empty float buffer")
            }
            guard let buffer = device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared) else {
                throw BenchError("makeBuffer failed")
            }
            return buffer
        }
    }

    private func halfBuffer(_ values: [Float]) throws -> any MTLBuffer {
        var bits = [UInt16](repeating: 0, count: values.count)
        for index in values.indices {
            bits[index] = Float16(values[index]).bitPattern
        }
        return try bits.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                throw BenchError("empty half buffer")
            }
            guard let buffer = device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared) else {
                throw BenchError("makeBuffer failed")
            }
            return buffer
        }
    }

    private func zeroBuffer(byteCount: Int) throws -> any MTLBuffer {
        guard let buffer = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            throw BenchError("makeBuffer(length:) failed")
        }
        memset(buffer.contents(), 0, byteCount)
        return buffer
    }

    private func makeBuffer(_ data: Data) throws -> any MTLBuffer {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                throw BenchError("empty params")
            }
            guard let buffer = device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared) else {
                throw BenchError("makeBuffer failed")
            }
            return buffer
        }
    }

    private func readFloats(_ buffer: any MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func readHalf(_ buffer: any MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { Float(Float16(bitPattern: pointer[$0])) }
    }

    private func product(_ a: Int, _ b: Int, _ what: String) throws -> Int {
        let (value, overflow) = a.multipliedReportingOverflow(by: b)
        if overflow || value < 0 {
            throw BenchError("\(what) does not fit in a host integer")
        }
        return value
    }

    private func spec(for name: String, elements: Int, rows: Int, cols: Int) throws -> Work {
        if elements > Int(UInt32.max) || rows > Int(UInt32.max) || cols > Int(UInt32.max) {
            throw BenchError("dimension does not fit in a Metal uint")
        }
        switch name {
        case "probe_noop":
            return Work(
                kind: .noop, elements: elements, rows: rows, cols: cols,
                logicalThreads: elements, paramCount: elements,
                bytes: 0, flops: 0, formula: "no memory traffic"
            )
        case "probe_add_const":
            return Work(
                kind: .addConst, elements: elements, rows: rows, cols: cols,
                logicalThreads: elements, paramCount: elements,
                bytes: try product(elements, 8, "probe_add_const bytes"), flops: elements,
                formula: "bytes = 2 * elements * 4; flops = elements"
            )
        case "vec_add":
            return Work(
                kind: .vecAdd, elements: elements, rows: rows, cols: cols,
                logicalThreads: elements, paramCount: elements,
                bytes: try product(elements, 12, "vec_add bytes"), flops: elements,
                formula: "bytes = 3 * elements * 4; flops = elements"
            )
        case "fma_throughput":
            return Work(
                kind: .fma, elements: elements, rows: rows, cols: cols,
                logicalThreads: elements, paramCount: elements,
                bytes: try product(elements, 4, "fma bytes"),
                flops: try product(elements, Self.fmaFlopsPerThread, "fma flops"),
                formula: "flops = elements * 4 chains * 64 * 2; bytes = elements * 4 (store only)"
            )
        case "mem_copy":
            if elements % 4 != 0 {
                throw BenchError("mem_copy requires --elements to be a multiple of 4")
            }
            let vectors = elements / 4
            return Work(
                kind: .copy, elements: elements, rows: rows, cols: cols,
                logicalThreads: vectors, paramCount: vectors,
                bytes: try product(elements, 8, "mem_copy bytes"), flops: 0,
                formula: "bytes = 2 * elements * 4; threads = elements / 4"
            )
        case "gemv_fp16", "gemv_fp16_simd", "gemv_fp16_multirow", "gemv_fp16_tuned":
            let cells = try product(rows, cols, "rows*cols")
            let weightBytes = try product(cells, 2, "gemv weight bytes")
            let vectorBytes = try product(cols, 2, "gemv vector bytes")
            let outBytes = try product(rows, 2, "gemv output bytes")
            let (traffic, trafficOverflow) = weightBytes.addingReportingOverflow(vectorBytes)
            let (bytes, bytesOverflow) = traffic.addingReportingOverflow(outBytes)
            if trafficOverflow || bytesOverflow {
                throw BenchError("gemv byte count does not fit in a host integer")
            }
            let logicalThreads: Int
            switch name {
            case "gemv_fp16":
                logicalThreads = rows
            case "gemv_fp16_simd", "gemv_fp16_tuned":
                logicalThreads = try product(rows, 32, "\(name) threads")
            case "gemv_fp16_multirow":
                logicalThreads = try product((rows + 3) / 4, 32, "gemv_fp16_multirow threads")
            default:
                logicalThreads = rows
            }
            return Work(
                kind: .gemv, elements: rows, rows: rows, cols: cols,
                logicalThreads: logicalThreads, paramCount: rows,
                bytes: bytes,
                flops: try product(cells, 2, "gemv flops"),
                formula: "flops = 2 * rows * cols; bytes = 2 * (rows * cols + cols + rows)"
            )
        default:
            throw BenchError("unknown kernel \(name)")
        }
    }

    static func locateShaders(_ explicit: String?) throws -> URL {
        if let explicit {
            let url = URL(fileURLWithPath: explicit)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw BenchError("shader file not found: \(url.path)")
            }
            return url
        }
        var roots = [URL(fileURLWithPath: FileManager.default.currentDirectoryPath)]
        let executable = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        roots.append(executable.deletingLastPathComponent())
        var seen = Set<String>()
        for root in roots {
            var directory = root
            for _ in 0..<8 {
                if seen.contains(directory.path) { break }
                seen.insert(directory.path)
                let candidate = directory.appendingPathComponent("Shaders/kernels.metal")
                if FileManager.default.fileExists(atPath: candidate.path) {
                    return candidate
                }
                let parent = directory.deletingLastPathComponent()
                if parent.path == directory.path { break }
                directory = parent
            }
        }
        throw BenchError("could not find Shaders/kernels.metal; pass --shaders or run from the repo root")
    }
}

private enum Kind {
    case noop
    case addConst
    case vecAdd
    case fma
    case copy
    case gemv
}

private struct Work {
    var kind: Kind
    var elements: Int
    var rows: Int
    var cols: Int
    var logicalThreads: Int
    var paramCount: Int
    var bytes: Int
    var flops: Int
    var formula: String
}
