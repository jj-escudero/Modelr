import SwiftUI
import AppKit
import SceneKit
import UniformTypeIdentifiers
import simd

/// Separate geometry-only assembly workspace. It does not modify any project or input file.
struct AccessoryEditorView: View {
    @State private var base: AccessoryAssembly.Geometry?
    @State private var accessory: AccessoryAssembly.Geometry?
    @State private var baseName = "Sin seleccionar"
    @State private var accessoryName = "Sin seleccionar"
    @State private var transform = AccessoryAssembly.Transform()
    @State private var status = "Carga el personaje y una pieza independiente."
    @State private var revision = 0
    private var extent: Double {
        guard let p = base?.positions, !p.isEmpty else { return 2 }
        var lo=p[0],hi=p[0];for v in p {lo=simd_min(lo,v);hi=simd_max(hi,v)}
        return max(Double(max(hi.x-lo.x,max(hi.y-lo.y,hi.z-lo.z)))*1.5, 0.1)
    }
    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Accesorios · MVP").font(.title2.bold())
                Text("Une dos mallas independientes sin modificar los originales.").font(.caption).foregroundStyle(.secondary)
                Button("1. Cargar personaje GLB…") { choose(isBase:true) }
                Text(baseName).font(.caption).lineLimit(1)
                Button("2. Cargar accesorio GLB…") { choose(isBase:false) }
                Text(accessoryName).font(.caption).lineLimit(1)
                Text("Para generar la pieza desde un dibujo, créala primero en un proyecto de Modelr y expórtala como GLB sin textura.")
                    .font(.caption).foregroundStyle(.secondary)
                Divider()
                Text("Posición").font(.headline)
                slider("X", value: component(\.translation,0), range: -extent...extent)
                slider("Y", value: component(\.translation,1), range: -extent...extent)
                slider("Z", value: component(\.translation,2), range: -extent...extent)
                Text("Rotación · grados").font(.headline)
                slider("X", value: rotation(0), range: -180...180)
                slider("Y", value: rotation(1), range: -180...180)
                slider("Z", value: rotation(2), range: -180...180)
                slider("Escala", value: Binding(get:{Double(transform.scale)},set:{transform.scale=Float($0)}), range:0.05...3)
                Button("Restablecer pieza") { transform = .init() }.disabled(accessory == nil)
                Divider()
                Button("3. Exportar GLB con dos objetos…", action: export).buttonStyle(.borderedProminent)
                    .disabled(base == nil || accessory == nil)
                Text(status).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
                Text("Solo GLB estáticos sin textura ni animación, con una malla y sin transformaciones de nodo. El encaje, deformación y rig son manuales.")
                    .font(.caption2).foregroundStyle(.orange).fixedSize(horizontal:false,vertical:true)
                Spacer()
            }.padding(16).frame(width: 350).disabled(false)
            Divider()
            AccessoryScene(base:base, accessory:accessory, transform:transform, revision:revision)
                .frame(minWidth:480,minHeight:600)
        }.frame(minWidth: 850,minHeight: 650)
    }
    private func slider(_ label:String,value:Binding<Double>,range:ClosedRange<Double>) -> some View {
        HStack { Text(label).frame(width:45,alignment:.leading);Slider(value:value,in:range);Text(String(format:"%.2f",value.wrappedValue)).monospacedDigit().frame(width:55,alignment:.trailing) }.font(.caption)
    }
    private func component(_ key:WritableKeyPath<AccessoryAssembly.Transform,SIMD3<Float>>,_ i:Int)->Binding<Double> {
        Binding(get:{ Double(transform[keyPath:key][i]) },set:{ var v=transform[keyPath:key];v[i]=Float($0);transform[keyPath:key]=v })
    }
    private func rotation(_ i:Int)->Binding<Double> {
        Binding(get:{ Double(transform.rotation[i])*180/Double.pi },set:{transform.rotation[i]=Float($0*Double.pi/180)})
    }
    private func choose(isBase:Bool) {
        let panel=NSOpenPanel();panel.allowedContentTypes=[UTType(filenameExtension:"glb")!];panel.allowsMultipleSelection=false
        guard panel.runModal() == .OK,let url=panel.url else{return}
        do {
            let geom=try AccessoryAssembly.readGLB(url)
            if isBase { base=geom;baseName=url.lastPathComponent } else { accessory=geom;accessoryName=url.lastPathComponent;transform = .init() }
            revision += 1;status="Archivo cargado: \(geom.triangles.count) triángulos."
        } catch { status="No se pudo cargar: \(error.localizedDescription)" }
    }
    private func export() {
        guard let base, let accessory else{return}
        let panel=NSSavePanel();panel.allowedContentTypes=[UTType(filenameExtension:"glb")!];panel.nameFieldStringValue="personaje-con-accesorio.glb"
        guard panel.runModal() == .OK, let url=panel.url else{return}
        do { let data=try AccessoryAssembly.encode(base:base,accessory:accessory,transform:transform)
            try data.write(to:url,options:.withoutOverwriting);status="Exportado con dos objetos independientes. Los originales no se han modificado."
        } catch { status="No se pudo exportar; elige un archivo nuevo: \(error.localizedDescription)" }
    }
}

private struct AccessoryScene: NSViewRepresentable {
    let base: AccessoryAssembly.Geometry?
    let accessory: AccessoryAssembly.Geometry?
    let transform: AccessoryAssembly.Transform
    let revision: Int
    final class Coordinator { var revision = -1 }
    func makeCoordinator()->Coordinator { Coordinator() }
    func makeNSView(context:Context)->SCNView {
        let v=SCNView();v.allowsCameraControl=true;v.autoenablesDefaultLighting=true;v.backgroundColor = NSColor.controlBackgroundColor
        v.scene=SCNScene();return v
    }
    func updateNSView(_ view:SCNView,context:Context) {
        if context.coordinator.revision != revision {
            context.coordinator.revision=revision
            let scene=SCNScene()
            if let base { let n=SCNNode(geometry:geometry(base,color:.systemGray));n.name="base";scene.rootNode.addChildNode(n) }
            if let accessory { let n=SCNNode(geometry:geometry(accessory,color:.systemOrange));n.name="accessory";scene.rootNode.addChildNode(n) }
            if let base, !base.positions.isEmpty {
                var lo=base.positions[0],hi=lo;for p in base.positions {lo=simd_min(lo,p);hi=simd_max(hi,p)}
                let c=(lo+hi)/2,ex=max(hi.x-lo.x,max(hi.y-lo.y,hi.z-lo.z))
                let camera=SCNNode();camera.camera=SCNCamera();camera.camera?.zNear=0.001
                camera.position=SCNVector3(c.x,c.y,c.z+max(ex*2.7,1));camera.look(at:SCNVector3(c.x,c.y,c.z));scene.rootNode.addChildNode(camera);view.pointOfView=camera
            }
            view.scene=scene
        }
        if let n=view.scene?.rootNode.childNode(withName:"accessory",recursively:false) {
            let p=transform.translation,q=transform.quaternion,s=transform.scale
            n.position=SCNVector3(p.x,p.y,p.z);n.orientation=SCNQuaternion(q.imag.x,q.imag.y,q.imag.z,q.real);n.scale=SCNVector3(s,s,s)
        }
    }
    private func geometry(_ mesh:AccessoryAssembly.Geometry,color:NSColor)->SCNGeometry {
        let vertices=mesh.positions.map { SCNVector3($0.x,$0.y,$0.z) }
        var normal=[SIMD3<Float>](repeating:.zero,count:mesh.positions.count)
        for f in mesh.triangles {let i=Int(f.x),j=Int(f.y),k=Int(f.z),n=simd_cross(mesh.positions[j]-mesh.positions[i],mesh.positions[k]-mesh.positions[i]);normal[i]+=n;normal[j]+=n;normal[k]+=n}
        let ns=normal.map { n -> SCNVector3 in let u=simd_length(n)>1e-12 ? simd_normalize(n) : SIMD3<Float>(0,1,0);return SCNVector3(u.x,u.y,u.z) }
        let indices=mesh.triangles.flatMap { [$0.x,$0.y,$0.z] };let data=indices.withUnsafeBufferPointer{Data(buffer:$0)}
        let element=SCNGeometryElement(data:data,primitiveType:.triangles,primitiveCount:mesh.triangles.count,bytesPerIndex:4)
        let geometry=SCNGeometry(sources:[SCNGeometrySource(vertices:vertices),SCNGeometrySource(normals:ns)],elements:[element])
        let mat=SCNMaterial();mat.diffuse.contents=color;mat.isDoubleSided=true;geometry.materials=[mat];return geometry
    }
}
