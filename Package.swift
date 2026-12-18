// swift-tools-version: 6.0
// agx-bench is an Apple Silicon macOS tool. Linux CI runs the Python
// archive parser; this target is built on the Mac with Xcode 27.2.
import PackageDescription

let package = Package(
    name: "agx-zero",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "agx-bench", targets: ["agx-bench"])
    ],
    targets: [
        .executableTarget(
            name: "agx-bench",
            path: "Sources/agx-bench",
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ],
            linkerSettings: [
                .linkedFramework("Metal")
            ]
        )
    ]
)
