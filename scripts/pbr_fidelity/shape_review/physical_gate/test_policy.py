import unittest
from .policy import qualifies
class Policy(unittest.TestCase):
 def test_no_camera_or_shifted_light_can_hide_regressions(self):
  views=['front','left','back','right'];stages=('nativa','intermedia','alterna')
  mk=lambda:{s:{k:dict(gana=int(s!='alterna' and k=='front'),pierde=0,color_peor3=0,detalle_peor3=0) for k in views} for s in stages}
  self.assertTrue(qualifies(mk(),views))
  for s in stages:
   for k in ('pierde','color_peor3','detalle_peor3'):
    d=mk();d[s]['back'][k]=1;self.assertFalse(qualifies(d,views))
  for s in stages:
   d=mk();del d[s]['right'];self.assertFalse(qualifies(d,views))
  d=mk();d['intermedia']['front']['gana']=False;self.assertFalse(qualifies(d,views))
