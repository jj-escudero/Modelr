import unittest
import numpy as np
from surface_adjacency import mapped_edges,neighbours

class Topology(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,1,0],[2,0,0]])
    def cut(self,g):
        p=self.p[g].reshape(-1,3)
        return mapped_edges(p,np.arange(len(p)).reshape(-1,3),self.p,g)
    def test_uv_split_known_shared_edge_and_two_hops(self):
        E=self.cut(np.array([[0,1,2],[0,2,3],[2,1,4],[4,1,5]]))
        self.assertEqual(E.nnz,6);self.assertFalse(E[1,2]);self.assertTrue((E@E)[1,2])
        np.testing.assert_array_equal(neighbours(E,[[0],[1]],[[2,-1],[0,15]]),[[True,False],[True,False]])
    def test_nonmanifold_or_same_direction_rejected(self):
        for faces in [[[0,1,2],[1,2,4]],[[0,1,2],[2,1,3],[2,1,4]]]:
            self.assertEqual(self.cut(np.array(faces)).nnz,0)
    def test_coincident_disconnected_source_vertices_are_not_an_edge(self):
        g=np.array([[0,1,2],[2,1,4]]);q=self.p[g].reshape(-1,3);f=np.arange(len(q)).reshape(-1,3)
        self.assertEqual(mapped_edges(q,f,q,f).nnz,0)
    def test_duplicate_geometric_face_cannot_supply_a_bridge(self):
        self.assertEqual(self.cut(np.array([[0,1,2],[0,1,2],[2,1,4]])).nnz,0)
