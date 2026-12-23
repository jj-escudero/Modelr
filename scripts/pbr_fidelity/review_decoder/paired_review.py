"""Orchestrate two local decoder proposals on the same registered mesh. Never
exports an atlas; the caller must still transfer, render, and validate both baselines."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageChops
from decoder_slot import decoder_slot
from verify_proposal import VIEWS, verify


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_inputs(glb, capsule, prior, hint):
    source=json.loads((prior/"fuentes.json").read_text())
    sha=digest(glb)
    if source["sha256"] != sha or Path(source["geometria"]).resolve()!=capsule.resolve():
        raise ValueError("atlas or calibrated crop differs from the prior's provenance")
    if set(source["impactos"])!=set(VIEWS) or not any(source["impactos"].values()):
        raise ValueError("missing visibility record for the six registered views")
    guides=[v for v in VIEWS if v in VIEWS[:4] or (capsule/f"{v}.png").exists()]
    hashes={}
    for view in VIEWS:
        for field in ("n","p"):
            path=capsule/f"{view}-{field}.f32"
            if path.stat().st_size!=512*512*3*4:raise ValueError("truncated geometry map")
            hashes[f"capsule/{path.name}"]=digest(path)
        for folder,path in (([("capsule",capsule/f"{view}.png")] if view in guides else [])+
                [(name,loc/f"{view}-{kind}.png") for name,loc in (("prior",prior),("hint",hint))
                 for kind in ("albedo","mr")]):
            with Image.open(path) as im:
                im.load()
                if im.size!=(512,512) or im.mode not in ("RGB","RGBA"):raise ValueError(str(path))
            hashes[f"{folder}/{path.name}"]=digest(path)
        with Image.open(prior/f"{view}-mr.png") as original, Image.open(hint/f"{view}-mr.png") as altered:
            if ImageChops.difference(original.convert("RGB"),altered.convert("RGB")).getbbox():
                raise ValueError("an albedo-only review must keep the original MR")
    return {"glb_sha256":sha, "guideViews":guides, "inputs":hashes}


def run(decoder, weights, glb, capsule, prior, hint, output, seed, resident=False, review_steps=1):
    if not 1<=review_steps<=10:raise ValueError("review_steps must be 1..10")
    flags=["--review-steps",str(review_steps)]
    if not 0<=seed<2**64:raise ValueError("invalid UInt64 seed")
    if output.exists():raise FileExistsError(output)
    receipt=validate_inputs(glb,capsule,prior,hint)
    receipt.update(reviewSteps=review_steps,resident=resident,seed=str(seed),decoder_sha256=digest(decoder),weights=str(weights.resolve()))
    output.mkdir()
    (output/"request.json").write_text(json.dumps(receipt,indent=2))
    with decoder_slot() as slot:
        results={}
        jobs=(("prior",prior),("conditioned",hint))
        if resident:
            with (output/"resident.log").open("xb") as log:
                subprocess.run([str(decoder.resolve()),capsule,weights,output/"prior",str(seed),prior,
                                output/"conditioned",hint,*flags],stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(slot,))
        for label,inputs in jobs:
            dest=output/label
            if not resident:
                with (output/(label+".log")).open("xb") as log:
                    subprocess.run([str(decoder.resolve()),capsule,weights,dest,str(seed),inputs,*flags],
                                   stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(slot,))
            results[label]=verify(dest,seed,review_steps)
            if json.loads((dest/"proposal.json").read_text()).get("guideViews")!=receipt["guideViews"]:
                raise ValueError("decoder did not attest to the registered guide set")
    (output/"pair.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("decoder","weights","glb","capsule","prior","hint","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("seed",type=int)
    parser.add_argument("--review-steps",type=int,choices=range(1,11),default=1)
    parser.add_argument("--resident",action="store_true",help="Reuse weights and geometry for both warm starts")
    run(**vars(parser.parse_args()))
