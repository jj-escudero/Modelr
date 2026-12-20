// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Hy3DMLX",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "Hy3DMLX", targets: ["Hy3DMLX"]),
        .executable(name: "modelr-mv", targets: ["ModelrMV"]),
        .executable(name: "modelr-mv-gui", targets: ["ModelrMVGUI"]),
    ],
    dependencies: [
        .package(path: "../../vendor/mlx-swift"),
    ],
    targets: [
        .testTarget(name: "Hy3DMLXTests", dependencies: ["Hy3DMLX"]),
        .executableTarget(name: "ModelrMV", dependencies: ["Hy3DMLX"]),
        .executableTarget(name: "ModelrMVGUI", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(
            name: "Hy3DMLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
    ]
)
