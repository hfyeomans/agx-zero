import Darwin
import Foundation

#if !arch(arm64)
#error("agx-bench targets Apple Silicon (arm64)")
#endif

@main
enum AGXBenchMain {
    static func main() {
        do {
            try AGXBenchCLI().run(Array(CommandLine.arguments.dropFirst()))
        } catch {
            let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            FileHandle.standardError.write(Data("error: \(message)\n".utf8))
            Darwin.exit(1)
        }
    }
}

struct AGXBenchCLI {
    func run(_ argv: [String]) throws {
        if argv.isEmpty || argv.contains("-h") || argv.contains("--help") || argv.first == "help" {
            FileHandle.standardOutput.write(Data(Self.usage.utf8))
            return
        }
        let command = argv[0]
        let flags = try Flags.parse(Array(argv.dropFirst()))
        let engine = try BenchEngine(shaders: flags.shaders)
        switch command {
        case "dump-archive":
            guard let kernel = flags.kernel else {
                throw BenchError("dump-archive requires --kernel")
            }
            guard let out = flags.out else {
                throw BenchError("dump-archive requires --out")
            }
            try engine.dumpArchive(kernel: kernel, to: URL(fileURLWithPath: out))
        case "run":
            guard let kernel = flags.kernel else {
                throw BenchError("run requires --kernel")
            }
            let report = try engine.measure(
                kernel: kernel,
                elements: flags.elements ?? (1 << 20),
                rows: flags.rows,
                cols: flags.cols,
                warmup: flags.warmup,
                iterations: flags.iterations,
                threadgroup: flags.threadgroup,
                scale: flags.scale,
                expectedAdd: flags.expectAdd,
                archive: flags.archive.map { URL(fileURLWithPath: $0) },
                verify: flags.verify ?? false
            )
            let text = BenchReport.render(reports: [report], warmup: flags.warmup, iterations: flags.iterations)
            FileHandle.standardOutput.write(Data(text.utf8))
            if let json = flags.json {
                try BenchReport.writeJSON([report], warmup: flags.warmup, iterations: flags.iterations, to: URL(fileURLWithPath: json))
            }
        case "bench-all":
            let elements = flags.elements ?? (1 << 22)
            let verify = flags.verify ?? true
            var reports: [KernelReport] = []
            for name in BenchEngine.suite {
                reports.append(try engine.measure(
                    kernel: name,
                    elements: elements,
                    rows: flags.rows,
                    cols: flags.cols,
                    warmup: flags.warmup,
                    iterations: flags.iterations,
                    threadgroup: flags.threadgroup,
                    scale: flags.scale,
                    expectedAdd: flags.expectAdd,
                    archive: flags.archive.map { URL(fileURLWithPath: $0) },
                    verify: verify
                ))
            }
            let text = BenchReport.render(reports: reports, warmup: flags.warmup, iterations: flags.iterations)
            FileHandle.standardOutput.write(Data(text.utf8))
            if let json = flags.json {
                try BenchReport.writeJSON(reports, warmup: flags.warmup, iterations: flags.iterations, to: URL(fileURLWithPath: json))
            }
        default:
            throw BenchError("unknown command \(command)\n\(Self.usage)")
        }
    }

    static let usage = """
    agx-bench — Metal microbenchmarks and MTLBinaryArchive dumps for AGX.

      dump-archive --kernel NAME --out PATH [--shaders PATH]
      run --kernel NAME [--archive PATH] [--elements N] [--rows N] [--cols N]
          [--warmup N] [--iters N] [--threadgroup N] [--scale F]
          [--expect-add F] [--verify] [--json PATH] [--shaders PATH]
      bench-all [--elements N] [--rows N] [--cols N] [--warmup N] [--iters N]
          [--threadgroup N] [--scale F] [--no-verify] [--json PATH]
          [--archive PATH] [--shaders PATH]

    Kernels: probe_noop, probe_add_const, vec_add, fma_throughput, mem_copy, gemv_fp16.
    bench-all runs vec_add, fma_throughput, mem_copy, and gemv_fp16.

    --archive loads an MTLBinaryArchive with MTLPipelineOption.failOnBinaryArchiveMiss.
    A completed run used the archived AGX bytes. A miss is an error, not a recompile.
    --expect-add changes what probe_add_const --verify requires (default 1).
    Use 2 after patching the 1.0 immediate to 2.0. --iters is capped at 100000.

    Rates use the median GPU interval from commandBuffer.gpuEndTime - gpuStartTime.
    Defaults: run uses 2^20 elements; bench-all uses 2^22. GEMV defaults to 4096x4096.
    Threadgroups are multiples of 32 because the pipeline sets
    threadGroupSizeIsMultipleOfThreadExecutionWidth.

    """
}

struct Flags {
    var kernel: String?
    var out: String?
    var archive: String?
    var shaders: String?
    var elements: Int?
    var rows: Int = 4096
    var cols: Int = 4096
    var warmup: Int = 10
    var iterations: Int = 30
    var threadgroup: Int = 256
    var scale: Float = 0.5
    var expectAdd: Float = 1
    var verify: Bool?
    var json: String?

    static func parse(_ argv: [String]) throws -> Flags {
        var flags = Flags()
        var index = 0
        func value(_ flag: String) throws -> String {
            index += 1
            guard index < argv.count else {
                throw BenchError("\(flag) needs a value")
            }
            return argv[index]
        }
        while index < argv.count {
            let arg = argv[index]
            switch arg {
            case "--kernel":
                flags.kernel = try value(arg)
            case "--out":
                flags.out = try value(arg)
            case "--archive":
                flags.archive = try value(arg)
            case "--shaders":
                flags.shaders = try value(arg)
            case "--elements":
                flags.elements = try positive(try value(arg), name: arg)
            case "--rows":
                flags.rows = try positive(try value(arg), name: arg)
            case "--cols":
                flags.cols = try positive(try value(arg), name: arg)
            case "--warmup":
                flags.warmup = try nonNegative(try value(arg), name: arg)
            case "--iters":
                flags.iterations = try positive(try value(arg), name: arg)
                if flags.iterations > 100_000 {
                    throw BenchError("--iters \(flags.iterations) exceeds 100000")
                }
            case "--threadgroup":
                flags.threadgroup = try positive(try value(arg), name: arg)
            case "--scale":
                let text = try value(arg)
                guard let scale = Float(text), scale.isFinite else {
                    throw BenchError("--scale \(text) is not a finite float")
                }
                flags.scale = scale
            case "--expect-add":
                let text = try value(arg)
                guard let addend = Float(text), addend.isFinite else {
                    throw BenchError("--expect-add \(text) is not a finite float")
                }
                flags.expectAdd = addend
            case "--verify":
                flags.verify = true
            case "--no-verify":
                flags.verify = false
            case "--json":
                flags.json = try value(arg)
            default:
                throw BenchError("unknown argument \(arg)")
            }
            index += 1
        }
        return flags
    }

    static func positive(_ text: String, name: String) throws -> Int {
        guard let value = Int(text), value > 0 else {
            throw BenchError("\(name) must be a positive integer")
        }
        return value
    }

    static func nonNegative(_ text: String, name: String) throws -> Int {
        guard let value = Int(text), value >= 0 else {
            throw BenchError("\(name) must be a non-negative integer")
        }
        return value
    }
}
