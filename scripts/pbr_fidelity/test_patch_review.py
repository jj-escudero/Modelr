import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from patch_review import CHANNELS, VIEWS, SIZES, evaluate_scale, review


def fixture():
    r={v:{c:{"padre":{"mejora12":1,"empeora12":0}} for c in CHANNELS} for v in VIEWS}
    e={v:{c:{"nuevos":0,"pares":50} for c in CHANNELS} for v in VIEWS};return r,e


class ReviewTests(unittest.TestCase):
    def test_incomplete_or_unmeasured_is_not_a_pass(self):
        r,e=fixture(); del r["back"]
        with self.assertRaises(ValueError):evaluate_scale(r,e)
        r,e=fixture();e["left"]["valor"]["pares"]=0
        with self.assertRaises(ValueError):evaluate_scale(r,e)
        r,e=fixture();r["right"]["croma"]["padre"]["empeora12"]=-1
        with self.assertRaises(ValueError):evaluate_scale(r,e)

    def test_one_cumulative_edge_cannot_hide_behind_direct_gains(self):
        with TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/v for v in ("current","original"))
            for root in (a,b):
                for size in SIZES:
                    r,e=fixture()
                    for name,data in (("reserva",r),("bordes",e)):
                        d=root/f"{name}-{size}";d.mkdir(parents=True)
                        (d/'vistas.json').write_text(json.dumps(data))
            self.assertTrue(review(a,b)["render_checks_pass"])
            f=b/'bordes-1280/vistas.json';e=json.loads(f.read_text());e["front"]["croma"]["nuevos"]=1;f.write_text(json.dumps(e))
            self.assertFalse(review(a,b)["render_checks_pass"])
