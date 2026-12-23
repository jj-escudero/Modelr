"""Check isolated vs resident inference on identical registered inputs."""
import argparse
import json
from pathlib import Path
from verify_proposal import verify


def compare(first, second):
    a,b=[json.loads((p/"request.json").read_text()) for p in (first,second)]
    for k in ("glb_sha256","inputs","weights","seed"):
        if a[k]!=b[k]:
            raise ValueError(f"{k} differs; not a controlled comparison")
    n=a.get("reviewSteps",1)
    if n!=b.get("reviewSteps",1):raise ValueError("reviewSteps differs")
    result={}
    for branch in ("prior","conditioned"):
        left,right=[verify(p/branch,int(a["seed"]),n) for p in (first,second)]
        result[branch]={"same_rgb":sum(left[k]==right[k] for k in left),
                        "different":[k for k in left if left[k]!=right[k]]}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second"):parser.add_argument(name,type=Path)
    r=compare(**vars(parser.parse_args()));print(json.dumps(r,indent=2))
    raise SystemExit(any(x["different"] for x in r.values()))
