import unittest
import numpy as np
from region_error_bound import coefficients


class ErrorBound(unittest.TestCase):
    def test_fractional_steps_upper_bound_actual_absolute_error(self):
        rng=np.random.default_rng(42);n=65
        label=rng.integers(-1,4,(n,4));weights=rng.random((n,4));weights/=weights.sum(1,keepdims=True)
        delta=rng.uniform(-16,16,(n,4,3));base=rng.uniform(30,220,(n,3));g=base+rng.uniform(-12,12,(n,3))
        M=coefficients(g,base,delta,label,weights,4)
        for _ in range(100):
            step=rng.uniform(0,1,4);f=np.where(label<0,0,step[label])
            new=base+(delta*(weights*f)[:,:,None]).sum(1)
            difference=(abs(new-g)-abs(base-g)).mean(1)
            self.assertTrue(np.all(difference<=M@step+1e-8))

    def test_one_owner_keeps_cancellation_and_exact_endpoint(self):
        weights=np.array([[.25,.25,.25,.25]])
        delta=np.array([[[16,16,16],[-16,-16,-16],[8,8,8],[0,0,0]]])
        labels=np.array([[0,0,0,-1]])
        m=coefficients(np.array([[91,91,91]]),np.array([[85,85,85]]),delta,labels,weights,1)
        self.assertAlmostEqual(m.toarray().item(),-2)

    def test_partial_step_across_cost_minimum(self):
        # Starting three levels below reference, full jump overshoots by nine.
        # A one-segment chord predicts a cost INCREASE at quarter amplitude.
        args=(np.array([[83.,83,83]]),np.array([[80.,80,80]]),
              np.full((1,1,3),12.),np.array([[0]]),np.ones((1,1)),1)
        self.assertGreater((coefficients(*args)@np.array([.25])).item(),0)
        self.assertAlmostEqual((coefficients(*args,segments=4)@np.array([1.,0,0,0])).item(),-3.)

    def test_reordering_segment_mass_only_lowers_bound(self):
        rng=np.random.default_rng(16);n=24;N=3
        lab=rng.integers(-1,N,(n,8));w=rng.random((n,8));d=rng.uniform(-20,20,(n,8,3))
        base=rng.uniform(-8,8,(n,3));ref=rng.uniform(-8,8,(n,3));s=4
        m=coefficients(ref,base,d,lab,w,N,s)
        mass=rng.random((s,N));a=mass.mean(0);prefix=np.clip(a*s-np.arange(s)[:,None],0,1)
        actual=base+(d*(w*np.where(lab>=0,a[lab],0))[:,:,None]).sum(1)
        real=(abs(actual-ref)-abs(base-ref)).mean(1)
        self.assertTrue(np.all(real<=m@prefix.ravel()+1e-8))
        self.assertTrue(np.all(m@prefix.ravel()<=m@mass.ravel()+1e-8))
