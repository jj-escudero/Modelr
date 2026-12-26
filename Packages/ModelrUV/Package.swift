// swift-tools-version: 6.0
import PackageDescription
let package = Package(
    name: "ModelrUV", platforms: [.macOS(.v14)],
    products: [.library(name: "ModelrUV", targets: ["ModelrUV"])],
    targets: [.target(name: "CXatlas", cxxSettings: [.unsafeFlags(["-std=c++14"])]),
              .target(name: "ModelrUV", dependencies: ["CXatlas"])]
)
