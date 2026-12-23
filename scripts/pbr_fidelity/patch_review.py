"""Read-only acceptance check for rendered evidence, not an exporter. Other gates
(mesh, mask, materials, local shape, independent visual review) are separate.
Usage: python patch_review.py DIRECT_REPORTS CUMULATIVE_REPORTS"""
import json
from pathlib import Path

VIEWS = ("front", "left", "back", "right", "top", "bottom")
CHANNELS = ("valor", "croma")
SIZES = (1024, 1280, 1536)


def evaluate_scale(residual, edges):
    if set(residual) != set(VIEWS) or set(edges) != set(VIEWS):
        raise ValueError("all six registered views are required")
    total = dict(gains=0, losses=0, new_edges=0)
    for view in VIEWS:
        for channel in CHANNELS:
            comparison = residual[view][channel]["padre"]
            edge = edges[view][channel]
            values = comparison["mejora12"], comparison["empeora12"], edge["nuevos"]
            if any(type(n) is not int or n < 0 for n in values):
                raise ValueError("counts must be nonnegative integers")
            if type(edge["pares"]) is not int or edge["pares"] <= 0:
                raise ValueError("no tested edge pairs")
            for key, value in zip(total, values):
                total[key] += value
    return total


def review(direct, cumulative):
    report = {}
    for baseline, root in (("current", direct), ("before_loop", cumulative)):
        root = Path(root)
        for size in SIZES:
            def read(name):
                return json.loads((root / f"{name}-{size}" / "vistas.json").read_text())
            report[f"{baseline}:{size}"] = evaluate_scale(read("reserva"), read("bordes"))
    passed = all(q["gains"] > 0 and not q["losses"] and not q["new_edges"] for q in report.values())
    return {"render_checks_pass": passed, "counts": report}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct"); parser.add_argument("cumulative")
    args = parser.parse_args()
    result = review(args.direct, args.cumulative)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["render_checks_pass"] else 1)
