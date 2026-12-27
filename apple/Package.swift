// swift-tools-version: 6.0
import Foundation
import PackageDescription

let pkgDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let xcPath = pkgDir.appendingPathComponent("Frameworks/BellbirdEngine.xcframework").path
let demoOnly = ProcessInfo.processInfo.environment["BELLBIRD_APPLE_DEMO_ONLY"] == "1"
let hasBridge = !demoOnly && FileManager.default.fileExists(atPath: xcPath)

var targets: [Target] = []
var coreDeps: [Target.Dependency] = []
var coreLink: [LinkerSetting] = []

if hasBridge {
    targets.append(.binaryTarget(name: "BellbirdEngine", path: "Frameworks/BellbirdEngine.xcframework"))
    coreDeps.append("BellbirdEngine")
    coreLink = [.linkedFramework("CoreML"), .linkedFramework("Foundation"), .linkedLibrary("c++")]
}
targets.append(.target(name: "BellbirdCore", dependencies: coreDeps, linkerSettings: coreLink))
targets.append(.testTarget(name: "BellbirdCoreTests", dependencies: ["BellbirdCore"]))
targets.append(.target(name: "BellbirdUI", dependencies: ["BellbirdCore"]))
targets.append(.testTarget(name: "BellbirdUITests", dependencies: ["BellbirdUI", "BellbirdCore"]))
let macSwiftSettings: [SwiftSetting] = hasBridge ? [.define("BELLBIRD_HAS_NATIVE_BRIDGE")] : []
targets.append(.executableTarget(name: "BellbirdMac", dependencies: ["BellbirdCore", "BellbirdUI"], swiftSettings: macSwiftSettings))

let package = Package(
    name: "BellbirdApple",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "BellbirdCore", targets: ["BellbirdCore"]),
        .library(name: "BellbirdUI", targets: ["BellbirdUI"]),
        .executable(name: "BellbirdMac", targets: ["BellbirdMac"]),
    ],
    targets: targets
)
