"""Compare a common translation at every radius to explicit pixel tests."""
import os
import itertools
from pathlib import Path
import unittest

import torch
from splatgain.v9_shift import project,reduce,shifts,module


def exhaustive(p,z,d,delta=0):
    v,n=p.shape[:2]
    answer=torch.full((v,n,4),99,dtype=torch.uint8)
    h,w=d.shape[-2:]
    for du,dv in itertools.product(range(-4,5),repeat=2):
        x,y=(p+torch.tensor([du+delta,dv])).long().unbind(-1)
        legal=(x>=0)&(x<w)&(y>=0)&(y<h)
        px=y.clamp(0,h-1)*w+x.clamp(0,w-1)
        distinct=(px[:,:,0]!=px[:,:,1])&(px[:,:,1]!=px[:,:,2])&(px[:,:,0]!=px[:,:,2])
        local=d.flatten(1).gather(1,px.reshape(v,-1)).reshape(v,n,3)
        valid=legal&(z>=.30)&(z<=8.)&(local>=.30)&(local<=8.)
        step=(local[:,:,[0,2]]-local[:,:,1,None]>.1000001).all(-1)
        for j,tol in enumerate((.1,.02)):
            match=valid&((local-z).abs()<=tol)
            for a,q in enumerate((match[:,:,1],match.all(-1)&distinct&step)):
                score=answer[:,:,j*2+a]
                score[q]=score[q].clamp_max(max(abs(du),abs(dv)))
    return answer


class Shift(unittest.TestCase):
    def test_common_translation_not_three_individual_matches(self):
        target=torch.tensor([[[1.4,1.,1.5]]],dtype=torch.double)
        points=torch.tensor([[[[1,2],[4,2],[7,2]]]])
        d=torch.zeros((1,10,12),dtype=torch.double)
        d[0,3,[1,4,7]]=target[0,0]
        self.assertEqual(exhaustive(points,target,d)[0,0].tolist(),[1,1,1,1])
        d[0,3,1]=0.
        d[0,4,1]=1.4
        self.assertEqual(exhaustive(points,target,d)[0,0].tolist(),[1,99,1,99])

    def test_pose_round_trip_and_orientation(self):
        points=torch.tensor([[3,4,5],[3,4,5]])
        d=torch.tensor([[1.1,.98,1.3],[.8,.5,1.]],dtype=torch.double)
        p,z=project(points,d,(5.,4.,4.,2.),5,9,torch.eye(4,dtype=torch.double)[None])
        torch.testing.assert_close(p[0,:,:,0].long(),points)
        torch.testing.assert_close(z[0],d)
        # Two orientations of a centre. Each is seen by just one camera.
        result=reduce(torch.tensor([[[0,0,1,1],[0,99,1,99]],[[0,99,1,99],[0,0,1,1]]],dtype=torch.uint8),
                      torch.tensor([0,0]),1,torch.tensor([0,1]))
        self.assertEqual(result[0,0].tolist(),[0,0,99,99])

    @unittest.skipUnless("SG_RUN"in os.environ and torch.cuda.is_available(),"CUDA module required")
    def test_against_reference(self):
        lib=Path(os.environ["SG_RUN"])/"v9/native/shift.so"
        if not lib.is_file():
            self.skipTest("compile shift kernel first")
        fn=module(lib)
        gen=torch.Generator().manual_seed(42)
        pos=torch.randint(-6,27,(6,181,3,2),generator=gen,dtype=torch.int32)
        d=torch.randint(0,20,(6,19,23),generator=gen).double()*.09
        z=.3+torch.rand(6,181,3,generator=gen,dtype=torch.double)
        for i in range(12):
            pos[:,i]=torch.tensor([[0,3],[4,3],[8,3]])+i
            z[:,i]=torch.tensor([1.26,.54,.9])
        for delta in (0,4,24):
            real=shifts(pos.cuda(),z.cuda(),d.cuda(),fn,delta)
            self.assertTrue(torch.equal(exhaustive(pos,z,d,delta),real.cpu()))
