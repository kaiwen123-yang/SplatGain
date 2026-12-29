"""Action paths must respect the opt-out, the analytic comparator and the fixed camera."""
import unittest
import torch
import numpy as np
from splatgain.v7_write import shift_cameras,permissions,move


class Write(unittest.TestCase):
    def test_analytic_independent_of_states(self):
        obs=torch.rand(4,18,21,14)
        obs[...,0]=.65
        obs[...,1]=1.3
        obs[...,2:4]=6
        obs[...,4]=.01
        obs[...,8]=1.
        obs[...,9]=1.
        views=torch.rand(4,18,21,8)*8.
        px=torch.arange(350)[None].repeat(4,1)
        def run(v):
            x=torch.full((4,350),v)
            data=dict(rear=x,support=x,prob=x[...,None].expand(-1,-1,4),value=x[...,None].expand(-1,-1,3),ridge=x)
            return permissions(data,px,obs,views,variant="analytic")
        for a,b in zip(run(.02),run(.99)):
            self.assertTrue(torch.equal(a,b))

    def test_unmatched_does_not_move_a_point(self):
        g=torch.zeros(2,14)
        t=np.eye(4)[None].repeat(3,0)
        ids=torch.tensor([[0,0,1]]*3)
        state=dict(match=ids==1,u=torch.ones(3,3),value=torch.ones(3,3,3),prob=torch.ones(3,3,4)*.25)
        q=move(g,ids,state,t)
        self.assertTrue(torch.equal(q[0],g[0]))
        self.assertGreater(float(q[1,2]),.0001)
        self.assertTrue(torch.equal(q[:,3:],g[:,3:]))

    def test_pose_anchor_and_single_tile_outlier(self):
        t=np.eye(4)[None].repeat(3,0)
        x=torch.zeros(7,3,6)
        x[:,1,1]=.3
        x[1,2]=3.
        y=shift_cameras(t,x)
        self.assertTrue(np.allclose(y[0],t[0])and np.allclose(y[2],t[2]))
        self.assertGreater(y[1,1,3],0.)
        self.assertLess(y[1,1,3],.0061)


if __name__=="__main__":
    unittest.main()
