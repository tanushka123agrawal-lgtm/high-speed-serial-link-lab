from dataclasses import replace
import math
import unittest
import numpy as np
from link_model import (Config, PeriodicChannel, Receiver, aperture_margin, calibrate, compare_errors,
                        conditional_ber, fit_ffe, prbs7, run_case, width_centered)

class LinkTests(unittest.TestCase):
    def test_prbs7_maximal_and_balanced(self):
        b=prbs7(254)
        np.testing.assert_array_equal(b[:127],b[127:])
        self.assertEqual(int(b[:127].sum()),64)
        states={tuple(b[i:i+7]) for i in range(127)}
        self.assertEqual(len(states),127)
        self.assertNotIn((0,)*7,states)
        np.testing.assert_array_equal(b[7:],b[6:-1]^b[:-7])
        with self.assertRaises(ValueError): prbs7(10,0)

    def test_channel_bandwidth_and_periodic_interpolation(self):
        c=PeriodicChannel(Config())
        self.assertAlmostEqual(c.cfg.ui_ps,100.0)
        self.assertAlmostEqual(c.gain_db([0])[0],0.,places=6)
        self.assertAlmostEqual(c.gain_db([2.5])[0],-3.0102999566,places=6)
        self.assertLess(c.gain_db([5])[0],-17.)
        t=np.array([-127.2,-.01,0,1.01,40.8,130.])
        np.testing.assert_allclose(c.sample(t),c.sample(t+127),atol=1e-12)

    def test_noise_aware_fit_and_tap_order(self):
        rng=np.random.default_rng(11)
        x=rng.normal(size=(512,3))+np.array([.7,-.3,.2])
        truth=np.array([.2,1.1,-.34])
        y=x@truth+.33
        taps,c=fit_ffe(x,y,0.)
        np.testing.assert_allclose(taps,truth,atol=1e-7)
        np.testing.assert_allclose(Receiver(1.,taps,c).apply(x),y,atol=1e-7)
        attenuated,unused=fit_ffe(x,y,.4)
        self.assertLess(np.linalg.norm(attenuated),np.linalg.norm(truth))
        self.assertAlmostEqual(Receiver(1.,np.array([1.,2.,2.])).noise_rms(.02),.06)

    def test_ber_estimate_matches_gaussian_special_case(self):
        b=np.array([0,1]); v=np.array([[-.2,.2],[-.2,.2]])
        self.assertAlmostEqual(conditional_ber(v,b,.1),.5*math.erfc(2/math.sqrt(2)))
        self.assertEqual(conditional_ber(v,b,0.),0.)
        self.assertEqual(conditional_ber(np.zeros((1,2)),b,0.),.5)

    def test_eye_aperture_and_linear_width(self):
        margin,gap=aperture_margin(np.array([[-.25,.5],[-.25,.5]]),np.array([0,1]),1)
        self.assertEqual((margin,gap),(.25,.75))
        x=np.array([-5,-2,0,2,5])
        self.assertAlmostEqual(width_centered(x,[-1,1,2,1,-1]),7.)
        self.assertEqual(width_centered(x,[-1,0,0,1,-1]),0.)

    def test_reproducible_common_random_samples(self):
        cfg=replace(Config(),bits=100_001)
        c=PeriodicChannel(cfg); raw,eq=calibrate(c)
        e,j=compare_errors(c,raw,eq)
        self.assertEqual((e,j),compare_errors(c,raw,eq))
        self.assertAlmostEqual(j,1.,delta=.02)
        same,j2=compare_errors(c,raw,raw)
        self.assertEqual(same[0],same[1])
        self.assertEqual(j,j2)

    def test_baseline_benchmark_reopens_eye(self):
        _,m,j=run_case(Config())
        r,e=m
        self.assertGreater(r['estimated_ber'],.02)
        self.assertEqual(r['width_ps'],0.)
        self.assertGreater(e['height_pct'],18.)
        self.assertLess(e['height_pct'],30.)
        self.assertTrue(45<e['width_ps']<60)
        self.assertLess(e['estimated_ber'],.0005)
        self.assertGreater(e['bit_errors'],0)
        self.assertGreater(r['counted_ber']/e['counted_ber'],75)
        self.assertAlmostEqual(j,1.,delta=.01)

    def test_bad_settings_fail(self):
        for cfg in [replace(Config(),rate_gbps=0),replace(Config(),cutoff_ghz=0),replace(Config(),noise_v=-1),
                    replace(Config(),jitter_ps=float('nan')),replace(Config(),samples_per_ui=8),replace(Config(),bits=0)]:
            with self.assertRaises(ValueError):
                cfg.validate()
