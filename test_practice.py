"""The practice signals must match their text, and the real-air exam must stay a test."""
import unittest,numpy as np,torch,os,inspect,morse_ai as m,airtest
class T(unittest.TestCase):
    def test_text_matches_sound(self):
        net=m.load_model("morse_model.pt" if os.path.exists("morse_model.pt") else "best3.pt");r=np.random.default_rng(1)
        easy=dict(m.BAND,near=0,fade=0,agc=0,floor=0,crash=0,narrow=0,rough=0,strong=1);C=[m.band_clip(r,3000,4,easy) for _ in range(24)]
        got=["".join(c[0] for c in cs if c[0]!=" ") for cs in m.read_batch(net,np.stack([c[0] for c in C]))]
        want=[c[1].replace(" ","") for c in C];wrong=sum(m.edit_distance(a,b) for a,b in zip(got,want))/sum(map(len,want));self.assertLess(wrong,.08)
    def test_known_letters_only(self):
        r=np.random.default_rng(2)
        for _ in range(300):
            x,t=m.practice(r,2000,-16,.5);self.assertEqual(x.shape,(2000,));self.assertTrue(np.isfinite(x).all());self.assertTrue(all(c in m.C2I for c in t),t)
    def test_scoring(self):
        self.assertEqual(0,airtest.fuzzy("K5OT","TUK5OTK5OT"));self.assertEqual(1,airtest.fuzzy("K5OT","TUK5T"));self.assertEqual(4,airtest.fuzzy("K5OT",""))
    def test_exam_is_never_practice(self):
        for f in (m.practice,m.band_clip,m.synth,m.HarshData.__iter__,m.Learner._batch): self.assertNotIn("airtest",inspect.getsource(f))
if __name__=="__main__": unittest.main()
