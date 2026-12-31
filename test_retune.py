"""What was heard just before the dial moved, or before stopping, must still be shown."""
import unittest,numpy as np,morse_ai as m
class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.net=m.load_model("morse_model.pt" if __import__("os").path.exists("morse_model.pt") else "best3.pt")
    def run_to(self,text,cut):
        x=m.simulate_audio(text,20,25,650,seed=3);d,o=m.MultiDecoder(self.net,None,300,1200,1.0),m.Overs();out=[]
        for i in range(0,int(len(x)-cut*8000),2000): out+=o.add(d.feed(x[i:i+2000]),d.done)
        return d,o,out
    def test_last_words(self):
        d,o,out=self.run_to("CQ CWT K5OT K5OT",2.3)
        self.assertEqual("",m.clean(" ".join(t for _,_,t in out)))       # nothing shown yet when the dial moves
        self.assertIn("K5OT",m.clean(" ".join(t for _,_,t in m.last_words(d,o))));self.assertEqual({},o.open)
    def test_moving_dial_is_quiet(self):
        d,o=m.MultiDecoder(self.net,None,300,1200,1.0),m.Overs();r=np.random.default_rng(1)
        for _ in range(20):
            d.feed((r.standard_normal(2000)*.1).astype("f"));self.assertEqual([],m.last_words(d,o));d.reset()
    def test_static_adds_nothing(self):
        d,o=m.MultiDecoder(self.net,None,300,1200,1.0),m.Overs();r=np.random.default_rng(2);n=0
        for _ in range(12):
            for _ in range(24): o.add(d.feed((r.standard_normal(2000)*.1).astype("f")),d.done)
            n+=len(m.last_words(d,o));d.reset()
        self.assertEqual(0,n)
if __name__=="__main__": unittest.main()
