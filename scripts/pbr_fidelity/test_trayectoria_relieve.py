import unittest
import numpy as np
from trayectoria_relieve import respaldar
class Trayectoria(unittest.TestCase):
 def setUp(self):
  self.x=np.arange(19);self.y=np.arange(-7,8);self.p=np.arange(17);self.a=np.repeat((230+.08*self.p)[:,None],4,axis=1)
 def run_ridge(self,cy,receivers=None):
  z=120-50*np.exp(-((self.y[:,None]-cy)/1.8)**2)
  return respaldar(self.x,z,self.y,self.p,self.a if receivers is None else receivers,7,7)[0]
 def test_recta_inclinada(self):self.assertTrue(np.allclose(self.run_ridge((self.x-9)*.1),self.a[:,0]))
 def test_rasgo_curvo(self):self.assertIsNone(self.run_ridge(3*np.cos(self.x*np.pi/9)))
 def test_receptor_en_conflicto(self):
  a=self.a.copy();a[6,1]+=5;self.assertIsNone(self.run_ridge(0*self.x,a))
 def test_sin_rasgo(self):self.assertIsNone(respaldar(self.x,np.ones((15,19))*62,self.y,self.p,self.a,7,7)[0])
 def test_datos_no_finitos(self):
  a=self.a.copy();a[0,0]=np.nan;self.assertIsNone(self.run_ridge(0*self.x,a))
