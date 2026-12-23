import itertools
import numpy as np
from discrete_region_budget import RegionBudget

def test_matches_exhaustive_with_signed_mixed_surface_footprints():
    rng=np.random.default_rng(591);own=np.repeat(np.arange(4),2)
    for _ in range(10):
        a=rng.integers(-5,6,(15,8))*rng.binomial(1,.35,(15,8))
        lo=-rng.integers(0,6,15);hi=rng.integers(0,6,15);gain=rng.uniform(-1,4,8)
        solver=RegionBudget(own,gain);solver.add(a[:8],lo[:8],hi[:8]);solver.add(a[8:],lo[8:],hi[8:])
        best=0
        for opts in itertools.product(range(3),repeat=4):
            pick=np.repeat(opts,2)==np.tile([1,2],4)
            if np.all(a@pick>=lo) and np.all(a@pick<=hi):best=max(best,gain@pick)
        assert np.isclose(gain@solver.solve(),best)

def test_signed_cancellation_can_keep_two_regions():
    s=RegionBudget([4,8],[1,1]);s.add([[4,-4]],[0],[0]);assert s.solve().all()
