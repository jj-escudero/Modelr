from costura_local import config
import unittest
class Selection(unittest.TestCase):
 def setUp(self):self.c=dict(camara=[0,180,512],radio_fraccion_diagonal=.04,trazos_xy=[[[10,14],[18,30]]],mismo_material=True)
 def test_valid(self):self.assertIs(config(self.c),self.c)
 def test_bad(self):
  for key,val in [('camara',[0,0,5000]),('trazos_xy',[[[-1,0],[12,24]]]),('trazos_xy',[]),('trazos_xy',[[[20,20],[20,20]]]),('mismo_material',False),('radio_fraccion_diagonal',.9)]:
   with self.subTest(key=key,val=val),self.assertRaises(ValueError):config(dict(self.c,**{key:val}))
