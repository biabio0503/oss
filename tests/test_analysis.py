import unittest
import tempfile
import subprocess
import sys
from pathlib import Path
import numpy as np
from climbdiff.analysis import angle, clean, feature_series, dtw_open, compare
from climbdiff.pose import write_pose
from examples.make_synthetic import pose

class AnalysisTests(unittest.TestCase):
    def test_angle(self):
        self.assertAlmostEqual(float(angle(np.array([1.,0]),np.array([0.,0]),np.array([0.,1]))),90)

    def test_scale_and_translation(self):
        t,p=pose(); p2=p.copy(); p2[:,:,:2]=p2[:,:,:2]*2+25
        f=feature_series(t,clean(t,p)[0]); g=feature_series(t,clean(t,p2)[0]); np.testing.assert_allclose(f,g,atol=1e-8)

    def test_gaps_remain_missing_if_too_long(self):
        t,p=pose(); p[10:15,11,2]=0
        xy,quality=clean(t,p,max_gap=.3)
        self.assertTrue(np.isnan(xy[10:15,11]).all())
        p[10:15,11,2]=1; p[10,11,2]=0
        xy,quality=clean(t,p,max_gap=.3)
        self.assertTrue(np.isfinite(xy[10,11]).all())
        self.assertGreater(quality['interpolated_fraction'],0)

    def test_partial_path_does_not_reach_end(self):
        reference=np.column_stack([np.linspace(0,1,101),np.linspace(0,2,101)])
        target=np.column_stack([np.linspace(0,.5,101),np.linspace(0,1,101)])
        path=dtw_open(target,reference)
        self.assertLess(path[-1][1],75)
        self.assertEqual(path[0],(0,0))

    def test_analyze_offline_and_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); ref=base/'ref.csv'; target=base/'target.csv'
            write_pose(ref,*pose()); write_pose(target,*pose(offset=.35,end=.7))
            result=subprocess.run([sys.executable,'-m','climbdiff','compare','--reference',str(ref),'--target',str(target),'--output',str(base/'out')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            for name in ('report.txt','result.json','comparison.csv','alignment.csv'):
                self.assertTrue((base/'out'/name).is_file())
            self.assertIn('not proven causes',(base/'out'/'report.txt').read_text())

if __name__=='__main__': unittest.main()
