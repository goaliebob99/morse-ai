"""Checks for keeping, choosing and restoring networks. Run:  python test_registry.py"""
import os, tempfile, unittest
import bench
from registry import Registry


class Keep(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory(); self.addCleanup(self.d.cleanup)
        self.live = self.put("morse_model.pt", b"one")

    def put(self, name, data):
        p = os.path.join(self.d.name, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def now(self):
        with open(self.live, "rb") as f:
            return f.read()

    def test_life_of_a_model(self):
        self.put("morse_model.pt.bak", b"older")
        reg = Registry(self.live)
        self.assertEqual(reg.adopt()["id"], "m1")
        self.assertEqual(len(reg.data["models"]), 2)
        new = reg.add(self.put("x.pt", b"two"), "test", "m1")
        self.assertEqual(self.now(), b"one", "adding must not change the network in use")
        self.assertEqual(reg.add(self.put("y.pt", b"two"), "again")["id"], new["id"])
        reg.use(new["id"], "test")
        self.assertEqual(self.now(), b"two")
        reg = Registry(self.live)                # as after a restart
        self.assertEqual(reg.rollback()[1]["id"], "m1")
        self.assertEqual(self.now(), b"one")
        self.assertRaises(ValueError, reg.rollback)

    def test_a_network_replaced_by_hand_is_kept(self):
        reg = Registry(self.live); reg.adopt()
        self.put("morse_model.pt", b"copied over")
        reg.use("m1", "test")
        self.assertEqual({m["origin"] for m in reg.data["models"]}, {"in use when the registry was started", "found in use"})

    def test_damaged_file_is_refused(self):
        reg = Registry(self.live); reg.adopt()
        m = reg.add(self.put("x.pt", b"two"), "test")
        with open(reg.file(m), "wb") as f:
            f.write(b"broken")
        self.assertRaises(ValueError, reg.use, m["id"], "test")
        self.assertEqual(self.now(), b"one")


class Decide(unittest.TestCase):
    def result(self, right=90, noise=0, **change):
        cells = {f"plain|20|{s}": dict(sent=100, right=right, wrong=5, extra=0) for s in bench.SNR}
        cells.update({k.replace("_", "|"): v for k, v in change.items()})
        return dict(cells=dict(cells, noise=noise), set="validation")

    def test_rules(self):
        self.assertTrue(bench.judge(self.result(), self.result(93))[0])
        self.assertFalse(bench.judge(self.result(), self.result())[0])
        self.assertFalse(bench.judge(self.result(), self.result(95, noise=50))[0], "more invented letters")
        worse = self.result(95); worse["cells"]["plain|20|0"] = dict(sent=100, right=80, wrong=5)
        self.assertFalse(bench.judge(self.result(), worse)[0], "worse somewhere")

    def test_untested_models_do_not_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.pt")
            open(p, "wb").close()
            reg = Registry(p); reg.adopt()
            self.assertFalse(bench.verdict(reg, "m1", "m1")[0])

    def test_letters_are_counted_apart(self):
        got, _ = bench.align("K9SAT", "K9AAT5")
        self.assertEqual((got["right"], got["wrong"], got["extra"], got["missing"]), (4, 1, 1, 0))

    def test_signals_are_the_frozen_ones(self):
        for name in bench.SETS:
            self.assertEqual(bench.fingerprint(name), bench.FINGERPRINT[name])


if __name__ == "__main__":
    unittest.main()
