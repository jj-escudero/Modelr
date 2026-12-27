"""Prepare and audit STEP6F approved controls without rerunning inference.
Usage: python3 scripts/tests/step6f_fixtures.py prepare --workspace ~/Workspace --out docs/e2e/step6f/fixtures
Then run tests with TEST_RUNNER_MODELR_STEP6F_FIXTURES set to the absolute output path.
Usage: same arguments with audit after the XCTest export.
Only explicit fixture output directories are written. No dependency on Python in Modelr.
"""
import argparse, ast, json, re, shutil, struct
from pathlib import Path
ASSETS = ("moto", "centauro", "tortuga", "traje", "orco")

def glb(path):
    raw = path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", raw)
    assert (magic, version, size) == (b"glTF", 2, len(raw))
    l = struct.unpack_from("<I", raw, 12)[0]
    j = json.loads(raw[20:20+l])
    b = raw[28+l:]
    def blob(i):
        v = j["bufferViews"][i]; o = v.get("byteOffset", 0)
        return b[o:o+v["byteLength"]]
    p = j["meshes"][0]["primitives"][0]
    attrs = p["attributes"] | {"INDICES": p["indices"]}
    data = {k: blob(j["accessors"][i]["bufferView"]) for k, i in attrs.items()}
    material = j["materials"][0]
    images = [blob(i["bufferView"]) for i in j["images"]]
    return data, material, j["textures"], images

def approved(workspace, name):
    return workspace / ("trellis2-step6f-original-quads" if name == "centauro" else f"trellis2-step6f-{name}")

def mesh_bytes(attrs):
    return struct.pack("<ii", len(attrs["POSITION"])//12, len(attrs["INDICES"])//12) + b"".join(attrs[k] for k in ("POSITION","NORMAL","TEXCOORD_0","INDICES"))

def array(text, name):
    m = re.search(r"(?m)^\s*" + re.escape(name) + r" = (\[.*\])", text)
    assert m, name
    return ast.literal_eval(m.group(1))

def prepare(src, d, name):
    d.mkdir(parents=True, exist_ok=False)
    shutil.copy2(src/f"baseline/{name}/shape.mesh", d/"shape.mesh")
    shutil.copy2(src/f"baseline/{name}/dense.mesh", d/"dense.mesh")
    for f in ("albedo.png","mr.png","grouping-verified.json"):
        shutil.copy2(src/"result"/f, d/f)
    (d/"receiver.tmesh").write_bytes(mesh_bytes(glb(src/f"result/{name}-tri.glb")[0]))

def audit(src, d, name):
    orig = glb(src/f"result/{name}-tri.glb"); actual = glb(d/"native.glb")
    assert orig == actual, "GLB accessors, PBR material or image bytes changed"
    text = (d/"native.usda").read_text()
    raw = (d/"shape.mesh").read_bytes()
    nv,nf = struct.unpack_from("<ii", raw)
    for k, off in (("point3f[] points",8),("normal3f[] normals",8+nv*12)):
        v = array(text,k)
        assert struct.pack("<"+"f"*(nv*3),*(x for t in v for x in t)) == raw[off:off+nv*12]
    triangles = list(struct.unpack_from("<"+"I"*(nf*3),raw,8+nv*24))
    assert array(text,"custom int[] modelr:sourceTriangleIndices")==triangles
    gold = json.loads((d/"grouping-verified.json").read_text())
    assert array(text,"int[] faceVertexCounts")==[len(f) for f in gold["faces"]]
    assert array(text,"int[] faceVertexIndices")==[i for f in gold["faces"] for i in f]
    assert array(text,"custom int[] modelr:sourceFaceIDs")==[i for f in gold["source_triangles"] for i in f]
    assert array(text,"custom int[] modelr:sourceFaceCounts")==[len(f) for f in gold["source_triangles"]]
    # Verify top-left->bottom-left conversion for every emitted polygon corner.
    st = array(text,"texCoord2f[] primvars:st")
    uv = list(struct.iter_unpack("<ff",orig[0]["TEXCOORD_0"]))
    recv = list(struct.unpack("<"+"I"*(nf*3),orig[0]["INDICES"]))
    expected = []
    for vertices, ids in zip(gold["faces"],gold["source_triangles"]):
        for v in vertices:
            matches = [uv[recv[3*f+c]] for f in ids for c in range(3) if triangles[3*f+c]==v]
            assert matches and all(x==matches[0] for x in matches)
            u,vv = matches[0]; expected.append((u,1-vv))
    def f32(v):return struct.pack("<ff",*v)
    assert len(st)==len(expected) and all(f32(x)==f32(y) for x,y in zip(st,expected))
    for k in ("albedo","mr"):
        assert (d/f"native_modelr_{k}.png").read_bytes()==(d/f"{k}.png").read_bytes()
    assert "MR.outputs:g" in text and "MR.outputs:b" in text and 'inputs:sourceColorSpace = "sRGB"' in text and 'inputs:sourceColorSpace = "raw"' in text
    coverage = json.loads((src/"paint/baked-audit.json").read_text()); assert coverage["missing"]==0
    return dict(model=name, triangles=nf, quads=sum(len(f)==4 for f in gold["faces"]), glb_accessors_materials_images_exact=True, usd_source_positions_normals_exact=True, usd_uv_per_corner_exact_after_convention=True, uv_covered=coverage["covered"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("prepare","audit"));p.add_argument("--workspace",required=True,type=Path);p.add_argument("--out",required=True,type=Path);args=p.parse_args()
    rows=[]
    for a in ASSETS:
        src=approved(args.workspace,a);d=args.out/a
        if args.command=="prepare":prepare(src,d,a)
        else:rows.append(audit(src,d,a))
    if rows:
        print(json.dumps(rows,indent=2))
