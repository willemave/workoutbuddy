// swift-tools-version: 6.0
import PackageDescription
let package = Package(
    name: "WorkoutCore",
    platforms: [.iOS("26.0"), .macOS(.v15)],
    products: [
        .library(name: "WorkoutCore", targets: ["WorkoutCore"]),
        .library(name: "WorkoutPlannerReference", targets: ["WorkoutPlannerReference"])
    ],
    targets: [
        .systemLibrary(name: "CSQLite"),
        .target(name: "WorkoutCore", dependencies: ["CSQLite"], resources: [.copy("Resources/Weekly"), .copy("Resources/MotionsPack.bin"), .copy("Resources/DayRules.json"), .copy("Resources/UnifiedRules.json"), .copy("Resources/BundledGenerationRules.json")]),
        .target(name: "WorkoutPlannerReference", dependencies: ["WorkoutCore"], resources: [.copy("Resources/Weekly")]),
        .testTarget(name: "WorkoutCoreTests", dependencies: ["WorkoutCore", "WorkoutPlannerReference"]),
        .executableTarget(name: "WeeklyTraining", dependencies: ["WorkoutCore", "WorkoutPlannerReference"]),
        .executableTarget(name: "AssetReleaseCheck", dependencies: ["WorkoutCore"])
    ]
)
