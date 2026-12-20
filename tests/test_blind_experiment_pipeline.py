"""Small independent built-in-unittest tests; no GPU or pytest needed."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"src"))
import run_blind_revision_experiments as r
from scipy.stats import binom

class ProtocolTests(unittest.TestCase):
    def test_loading(self):
        for name in r.WATERMARKS:
            for n in (16,24,32,48,64,128):
                a=r.load_wm(name,n)
                self.assertEqual(a.shape,(n,n))
                self.assertEqual(set(np.unique(a)),{0,255})
        self.assertEqual(len(r.host_paths()),12)
        self.assertEqual(len(r.train_paths()),9)

    def test_capacity_and_threshold(self):
        p=r.BlindHessParams()
        self.assertEqual(r.repetition(512,32,p),12)
        self.assertEqual(r.repetition(512,128,p),0)
        self.assertEqual(r.repetition(1024,128,p),3)
        self.assertEqual(r.repetition(512,32,replace(p,repeat_limit=1)),1)
        k=r.threshold_errors(1024)
        self.assertEqual(k,435)
        self.assertLessEqual(binom.cdf(k,1024,.5),1e-6)
        self.assertGreater(binom.cdf(k+1,1024,.5),1e-6)
        self.assertEqual(len(r.reviewer45_attack_suite(False)),45)

    def test_payload_and_decoder(self):
        h=r.load_host(r.host_paths()[0],256)
        w=r.load_wm("W1",32)
        p=r.BlindHessParams(resync=False,repeat_limit=1)
        m=r.ProposalBlindHess(p,secret=r.EXPERIMENT_KEY)
        marked,key=m.embed(h,w)
        self.assertEqual(key.stats["repetition"],1)
        minimal=r.BlindHessKey(key.secret,key.watermark_shape,key.params)
        self.assertEqual(m.extract(marked,minimal).shape,w.shape)
        self.assertEqual(marked.shape,h.shape)

    def test_calibration_and_comparison_adapters(self):
        h=r.load_host(r.host_paths()[0])
        w=r.load_wm("W1",64)
        for method,(_,lo,hi) in r.BASELINES.items():
            with self.subTest(method=method):
                m=r.make_method(method,r.BlindHessParams().to_dict(),(lo*hi)**.5)
                marked,key=m.embed(h,w)
                self.assertEqual(marked.shape,h.shape)
                self.assertEqual(m.extract(marked,key).shape,w.shape)
        c=r.calibrate(lambda q:r.ProposalBlindHess(r.BlindHessParams(q=q,resync=False)),
                      40,[h],[w],10,300,grid=4,refine=3)
        self.assertTrue(np.isfinite(c["train_psnr"]))
        self.assertTrue(c["trace"])

if __name__=="__main__": unittest.main()
