"""Validate the full decoder deliverable. This checks files, not paint fidelity."""
import argparse
import hashlib
import math
import re
import json
from pathlib import Path
from PIL import Image

VIEWS = ("front", "left", "back", "right", "top", "bottom")
KINDS = ("albedo", "mr", "vae-albedo", "vae-mr")


def verify(folder, seed, review_steps=1, *, canonical_donor=None, impulse_role=None):
    if not 1<=review_steps<=10:raise ValueError("invalid review_steps")
    folder = Path(folder)
    manifest = json.loads((folder/"proposal.json").read_text())
    if 'layoutImpulse' in manifest or impulse_role is not None:
        receipt=manifest.get('layoutImpulse',{})
        if (impulse_role not in ('joint-control','registered','permuted') or review_steps!=7 or receipt.get('role')!=impulse_role or receipt.get('step')!=699 or
            any(re.fullmatch(r'[0-9a-f]{64}',str(receipt.get(k,''))) is None for k in ('state','baseVelocity'))):
            raise ValueError('layout intervention needs its experimental receipt')
        trace=manifest.get('expertTrace',[])
        if ([r['step'] for r in trace]!=([] if impulse_role=='joint-control' else [699]) or
            (impulse_role!='joint-control' and any(trace[0].get(k)!=receipt[k] for k in ('state','baseVelocity')))):
            raise ValueError('unexpected layout intervention window')
    names = [f"{v}-{k}.png" for v in VIEWS for k in KINDS]
    if not (manifest.get("schema")==1 and manifest.get("seed")==str(seed)
            and manifest.get("steps")==list(range(999,0,-100))[-review_steps:]
            and manifest.get("reviewSteps",1)==review_steps and manifest.get("guideResolution")==512
            and manifest.get("classifierFreeGuidance")==3 and manifest.get("views")==list(VIEWS)
            and manifest.get("outputs")==names):
        raise ValueError("manifest is not the expected six-view review")
    if review_steps!=1 or "reviewSteps" in manifest:
        sigma,alpha=manifest.get("initialSigma"),manifest.get("initialAlpha")
        if not (isinstance(sigma,(int,float)) and math.isfinite(sigma) and sigma>0 and
                isinstance(alpha,(int,float)) and math.isclose(alpha,1/math.hypot(1,sigma),rel_tol=1e-6)):
            raise ValueError("invalid initial noise level")
    if canonical_donor is None and 'canonicalFrameSHA256' in manifest:
        raise ValueError('single-photo ablations are not production proposals')
    if canonical_donor is not None:
        if (canonical_donor not in VIEWS or review_steps!=3 or
            manifest.get('guideViews')!=[canonical_donor] or manifest.get('appearanceAnchor')!=canonical_donor
            or manifest.get('conditioningOrder')!=[canonical_donor] or manifest.get('canonicalRole') not in ('world','canonical')
            or any(re.fullmatch(r'[0-9a-f]{64}',str(manifest.get(k,''))) is None for k in ('canonicalFrameSHA256','noiseSHA256'))):
            raise ValueError('invalid single-photo ablation receipt')
    elif 'appearanceAnchor' in manifest or 'conditioningOrder' in manifest:
        guides=manifest.get('guideViews',[]);anchor=manifest.get('appearanceAnchor')
        if (guides!=[k for k in VIEWS if k in guides] or not set(VIEWS[:4])<=set(guides)
          or anchor not in guides or manifest.get('conditioningOrder')!=[anchor]+[k for k in guides if k!=anchor]):
            raise ValueError('appearance anchor/guide order mismatch')
    hashes = {}
    for name in names:
        with Image.open(folder/name) as image:
            if image.format!="PNG" or image.size!=(512,512) or image.mode not in ("RGB","RGBA"):
                raise ValueError(f"{name}: unexpected output format")
            image.load()
            hashes[name] = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
    return hashes


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder"); parser.add_argument("seed",type=int)
    parser.add_argument("--review-steps",type=int,choices=range(1,11),default=1)
    args=parser.parse_args();print(json.dumps(verify(args.folder,args.seed,args.review_steps),indent=2))
