// swift-tools-version: 6.0
import Foundation
import PackageDescription

let pkgDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let xcPath = pkgDir.appendingPathComponent("Frameworks/BellbirdEngine.xcframework").path
let hasBridge = FileManager.default.fileExists(atPath: xcPath)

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

let package = Package(
    name: "BellbirdApple",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "BellbirdCore", targets: ["BellbirdCore"]),
        .library(name: "BellbirdUI", targets: ["BellbirdUI"]),
    ],
    targets: targets
)
