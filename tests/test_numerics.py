"""Checks for the phase law and mixed-system array operations."""
import unittest
import numpy as np
from src.materials import PhaseLaw
from src.flow_utils import collapse_map, combine_pairs, union_ids, classify_local, reduced_indices, csr_row_max, csr_row_l2
from src.partitioning import destinations


class ActiveDofs(unittest.TestCase):
    def test_distributed_support_and_ghost_order(self):
        # Local numbering is not global numbering, and ghost entries can be
        # in arbitrary order. Velocity at a solid interface must be excluded;
        # pressure there remains active, unless it is the chosen gauge.
        active=union_ids([np.array([100,101,103,104]),np.array([102,103,105,106])])
        solid=union_ids([[100,107,108],[104,109]])
        wall=union_ids([[101],[106]])
        gids=np.array([107,103,105,100,104,102,108,101,106,109])
        vmap=np.array([3,7,5,0,6,8,9])
        pmap=np.array([1,2,4])
        free,fixed=classify_local(gids,vmap,pmap,active,solid,wall,103)
        np.testing.assert_array_equal(free,[2,4,5])
        np.testing.assert_array_equal(fixed,[0,1,3,6,7,8,9])
        f,v,p=reduced_indices(free,vmap,pmap,5)
        np.testing.assert_array_equal(f,[2,4])
        np.testing.assert_array_equal(v,[])
        np.testing.assert_array_equal(p,[0,1])
        f,v,p=reduced_indices(free,vmap,pmap,6)
        np.testing.assert_array_equal(f,[2,4,5])
        np.testing.assert_array_equal(v,[2])
        np.testing.assert_array_equal(p,[0,1])

    def test_empty_rank(self):
        f,v,p=reduced_indices(np.array([3,4]),[3],[4],2)
        self.assertEqual(len(f)+len(v)+len(p),0)

    def test_restriction_equivalent_to_exact_homogeneous_elimination(self):
        A=np.array([[4.,1.,2.,0.,0.],[1.,3.,1.,0.,0.],[2.,1.,0.,0.,0.],[0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.]])
        b=np.array([1.,2.,0.,0.,0.])
        free=np.array([0,1,2])
        fixed=np.array([3,4])
        self.assertEqual(np.linalg.matrix_rank(A),3)
        x=np.zeros(5)
        x[free]=np.linalg.solve(A[np.ix_(free,free)],b[free])
        E=A.copy()
        E[fixed,:]=0.
        E[:,fixed]=0.
        E[fixed,fixed]=1.
        np.testing.assert_allclose(x,np.linalg.solve(E,b))
        np.testing.assert_allclose((A@x-b)[free],0.,atol=1e-14)

    def test_bad_map_rejected(self):
        with self.assertRaises(ValueError):
            classify_local(np.arange(4),[0,0],[2,3],[],[],[],2)
        with self.assertRaises(ValueError):
            reduced_indices([1,1],[1],[2],3)


class TestDofMapping(unittest.TestCase):
    def test_collapse_extraction_and_pressure_bc(self):
        v=collapse_map([np.array([0,2,4,6,8,10])],6,8+4,'v')
        p=collapse_map([np.array([1,3,5,7,9,11])],6,12,'p')
        parent=np.arange(12)
        self.assertEqual(parent[v].shape,(6,))
        np.testing.assert_array_equal(p[[2,4]],[5,9])
        np.testing.assert_array_equal(parent[p],np.arange(1,12,2))
        self.assertEqual(np.unique(np.r_[v,p]).size,12)
    def test_pair_union_unequal_lengths(self):
        a=(np.array([9,2,6]),np.array([4,0,3]))
        b=(np.array([6,3]),np.array([3,1]))
        x,y=combine_pairs(a,b)
        np.testing.assert_array_equal(x,[2,3,6,9])
        np.testing.assert_array_equal(y,[0,1,3,4])
        self.assertEqual(x.dtype,np.int32)
        self.assertEqual(combine_pairs(([],[]),([],[]))[0].size,0)
        with self.assertRaises(ValueError):
            combine_pairs(([1],[2]),([1],[3]))
    def test_bad_maps(self):
        for m in ([np.array([0,0])],[np.array([0,8])],[np.array([0])],[]):
            with self.assertRaises(ValueError):
                collapse_map(m,2,3,'bad')
    def test_shared_facet_partition(self):
        xyz=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])
        cells=np.array([[0,1,2,3],[0,1,2,4]])
        d,o,c,k=destinations(cells,xyz,2)
        np.testing.assert_array_equal(c,[1,1])
        self.assertEqual(k,1)
        np.testing.assert_array_equal(o,[0,2,4])
        self.assertEqual(set(d[:2]),{0,1})
        self.assertEqual(set(d[2:]),{0,1})
        self.assertNotEqual(d[0],d[2])


class FlowAlgebra(unittest.TestCase):
    def test_empty_and_explicit_zero_rows(self):
        ia=np.array([0,2,2,4,5])
        v=np.array([3.,-4.,0.,0.,2.])
        np.testing.assert_allclose(csr_row_max(ia,v),[4,0,0,2])
        np.testing.assert_allclose(csr_row_l2(ia,v),[5,0,0,2])
    def test_exact_saddle_point_equivalence(self):
        # A full-rank toy mixed system with an eight-order velocity scale range.
        A=np.array([[1e-4,0.,2e-7],[0.,1e4,-3e-7],[2e-7,-3e-7,0.]])
        b=np.array([1e-6,3e-4,0.])
        d=np.ones(3)
        d[:2]=1/np.sqrt(np.diag(A)[:2])
        d[2]=1/np.linalg.norm((A*d)[2,:])
        scaled=d[:,None]*A*d[None,:]
        y=np.linalg.solve(scaled,d*b)
        x=d*y
        np.testing.assert_allclose(A@x,b,rtol=1e-10,atol=1e-14)
        np.testing.assert_allclose(x,np.linalg.solve(A,b),rtol=1e-10,atol=1e-14)
        self.assertLess(np.linalg.cond(scaled),np.linalg.cond(A))


class TestMaterials(unittest.TestCase):
    def test_phase_laws(self):
        for profile in ('linear','smoothstep'):
            l=PhaseLaw(300.15,302.15,1900.,2240.,243680.,profile)
            f=lambda t:l.fraction(t,np.minimum,np.maximum)
            h=lambda t:l.enthalpy(t,298.15,np.minimum,np.maximum)
            i=lambda t:l.integral_fraction(t,np.minimum,np.maximum)
            self.assertEqual(f(290),0)
            self.assertEqual(f(310),1)
            self.assertAlmostEqual(f(301.15),.5)
            self.assertAlmostEqual(h(298.15),0)
            self.assertAlmostEqual(h(302.15)-h(300.15),243680+2*(1900+2240)/2)
            x=np.linspace(295,310,2000)
            self.assertTrue(np.all(np.diff(h(x))>0))
            self.assertLess(np.max(np.abs((i(x+1e-4)-i(x-1e-4))/2e-4-f(x))),1e-5)
            self.assertAlmostEqual((h(310.001)-h(309.999))/.002,2240,places=5)
