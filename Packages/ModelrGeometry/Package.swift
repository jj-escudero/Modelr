// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ModelrGeometry",
    platforms: [.macOS(.v14)],
    products: [.library(name: "ModelrGeometry", targets: ["CShapeGeometry"])],
    targets: [.target(name: "CShapeGeometry")],
    cxxLanguageStandard: .cxx17
)
