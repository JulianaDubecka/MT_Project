import unittest
import numpy as np
import torch
from PIL import Image
from run_TrustMark_Q_Balanced_ResNet50 import quality, resize_for_quality, condition_list, modify, wilson

class QualityChecks(unittest.TestCase):
    def test_identical_image_is_infinite_psnr_and_unit_ssim(self):
        im=Image.fromarray(np.random.default_rng(22).integers(0,256,(48,48,3),dtype=np.uint8))
        q=quality(im,im)
        self.assertIsNone(q['psnr_db']);self.assertTrue(q['psnr_infinite'])
        self.assertAlmostEqual(q['ssim'],1,places=12)

    def test_embedding_psnr_includes_border_pixels(self):
        a=np.zeros((48,48,3),dtype=np.uint8);b=a.copy();b[0,0]=20
        q=quality(Image.fromarray(a),Image.fromarray(b))
        self.assertAlmostEqual(q['psnr_db'],10*np.log10(255**2/(400/(48*48))),places=10)

    def test_constant_image_ssim_matches_analytic_formula(self):
        a=Image.new('RGB',(48,48),(50,50,50));b=Image.new('RGB',(48,48),(100,100,100))
        q=quality(a,b);c=(0.01*255)**2
        expected=(2*50*100+c)/(50**2+100**2+c)
        self.assertAlmostEqual(q['ssim'],expected,places=10)
        self.assertAlmostEqual(q['psnr_db'],10*np.log10(255**2/2500),places=10)

    def test_perspective_border_pixels_are_included(self):
        a=np.full((48,48,3),100,dtype=np.uint8);b=a.copy();b[:5]=0
        q=quality(Image.fromarray(a),Image.fromarray(b))
        self.assertFalse(q['psnr_infinite'])
        self.assertLess(q['ssim'],1)

    def test_perspective_is_not_reversed_for_quality(self):
        cfg={'resize_factors':[0.5,0.75],'jpeg_qualities':[50,75],'perspective_fraction':0.1}
        im=Image.fromarray(np.random.default_rng(44).integers(0,256,(512,512,3),dtype=np.uint8))
        changed=modify(im,{'kind':'perspective','name':'perspective_only'},cfg)
        score_image=resize_for_quality(changed,im.size)
        np.testing.assert_array_equal(np.asarray(score_image),np.asarray(changed))
        self.assertFalse(np.array_equal(np.asarray(score_image),np.asarray(im)))

    def test_twenty_conditions_include_all_chain_prefixes(self):
        cfg={'resize_factors':[0.5,0.75],'jpeg_qualities':[50,75],'perspective_fraction':0.1}
        cs=condition_list(cfg);self.assertEqual(len(cs),20)
        self.assertEqual(len({c['name'] for c in cs}),20)
        im=Image.fromarray(np.random.default_rng(33).integers(0,256,(512,512,3),dtype=np.uint8))
        c=next(c for c in cs if c['name']=='resize_perspective_0.5')
        changed=modify(im,c,cfg);self.assertEqual(changed.size,(256,256))
        score_image=resize_for_quality(changed,im.size)
        self.assertEqual(score_image.size,im.size)
        np.testing.assert_array_equal(np.asarray(score_image),np.asarray(changed.resize(im.size,Image.Resampling.LANCZOS)))
        # The actual decode image must retain its true transformed resolution.
        self.assertEqual(changed.size,(256,256))

    def test_zero_success_wilson_has_nonzero_upper_bound(self):
        lo,hi=wilson(0,5000);self.assertAlmostEqual(lo,0,places=12);self.assertGreater(hi,0)

if __name__=='__main__':unittest.main()
