import unittest
import numpy as np
try:
    import cv2
    from splatgain.v3be_surface import estimate,assign,edit,choose,tracks,interval_range,STRATEGIES
except ImportError:
    cv2=None


@unittest.skipUnless(cv2,"requires OpenCV and SciPy")
class TestSurface(unittest.TestCase):
    def test_ray_interval(self):
        z=np.full((24,24),2.)
        z[2:21,12:15]=1.
        self.assertEqual(len(tracks(z)),1)
        self.assertEqual(len(tracks(z.T)),0)
        z[:,15]=0.
        self.assertEqual(len(tracks(z)),0)
        q=np.array([[1.,3.],[1.2,1.9],[1.8,2.5]])
        a,b=interval_range(q,0.)
        self.assertAlmostEqual(a,1.85)
        self.assertAlmostEqual(b,-.1)
        with self.assertRaises(ValueError):
            interval_range(q[:,::-1])

    def test_uniform_cross_section(self):
        rng=np.random.default_rng(835)
        valid=0
        for _ in range(256):
            pitch=.01
            w=rng.uniform(.55,6.)*pitch
            length=rng.uniform(.35,1.30)
            n=int(rng.uniform(100,650))
            spec=choose(w,length,pitch,n)
            if spec is None:
                continue
            valid+=1
            x,y=[],[]
            sigma=[]
            for lane in range(spec.columns):
                count=n//spec.columns+int(lane<n%spec.columns)
                dy=length/count
                x.extend([(lane+.5)*w/spec.columns]*count)
                y.extend([(k+.5)*dy for k in range(count)])
                sigma.extend([dy*spec.ratio_y]*count)
            # All six nearest sites of the closest column are present.
            margin=3.*length/(n//spec.columns)
            target=rng.uniform(margin,length-margin,32)
            dx=np.array(x)-rng.uniform(0.,w,len(target))[:,None]
            delta=np.array(y)-target[:,None]
            for blur in (0.,.1*pitch):
                a=.96*np.exp(-.5*(dx**2/(spec.sigma_x**2+blur**2)
                                   +delta**2/(np.square(sigma)+blur**2)))
                a[a<1/255.]=0.
                self.assertTrue((1.-np.prod(1.-a,1)>=spec.min_core-1.e-8).all())
                coords=np.where(np.arange(32)%2==0,w+.5*pitch,-.5*pitch)
                d=np.array(x)-coords[:,None]
                z=.96*np.exp(-.5*(d**2/(spec.sigma_x**2+blur**2)
                                   +delta**2/(np.square(sigma)+blur**2)))
                self.assertLessEqual(float((1.-np.prod(1.-z,1)).max()),spec.max_side+1.e-8)
        self.assertGreater(valid,160)

    def test_recovery_without_scene_coordinates(self):
        poses=np.tile(np.eye(4),(20,1,1))
        poses[:,0,3]=np.linspace(-.24,.19,20)
        K=np.array([[140.,0.,80.],[0.,140.,60.],[0.,0.,1.]])
        y,x=np.mgrid[:120,:160]
        u=(x[None]-80.)/140.*1.31+poses[:,0,3,None,None]
        v=(y[None]-60.)/140.*1.31
        mask=(abs(u-.067)<.011)&(abs(v-.012)<.26)
        depth=np.where(mask,1.31,2.48)
        image=np.full((*mask.shape,3),.72)
        sheets,_,_=estimate(depth,image,K,poses)
        self.assertEqual(len(sheets),1)
        q=sheets[0]
        self.assertAlmostEqual(q.width,.022,delta=.0035)
        self.assertAlmostEqual(q.center[0],.067,delta=.003)
        points=np.zeros((300,14),"f")
        points[:,:3]=q.center
        points[:,3]=1.
        points[:,7:10]=[.01,.01,.002]
        points[:,10:]=.75
        points[-3:,0]+=.10
        models=assign(points,sheets)
        self.assertEqual(len(models),1)
        self.assertEqual(len(models[0].indices),297)
        for name in STRATEGIES:
            left=edit(points,models,name)
            np.testing.assert_array_equal(left[-3:],points[-3:])
            np.testing.assert_allclose(np.linalg.norm(left[:,3:7],axis=1),1.,atol=1.e-6)
        np.testing.assert_allclose(edit(points,models,"round")[:,7:9].prod(1),
                                   edit(points,models,"physical")[:,7:9].prod(1),rtol=5.e-7)
        self.assertFalse(estimate(depth[:2],image[:2],K,poses[:2])[0])
