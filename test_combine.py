"""Checks for combining repeats. Run:  python test_combine.py"""
import collections, unittest
import torch
from combine import Repeats, attach, fuzzy

CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?"
INDEX = {c: i + 1 for i, c in enumerate(CHARS)}
FRAME = .05
W = collections.namedtuple("W", "text conf reading rconf copies", defaults=(None, 0, 0))


def copy(t0, text, doubt=None):
    """Made-up network output. doubt: {position: {letter: chance}} where it hesitates."""
    lp, letters, t = torch.full((int((len(text) + 6) / 5 / FRAME), len(CHARS) + 1), 1e-5), [], t0
    for i, c in enumerate(text):
        k = int((t + .1 - t0) / FRAME)
        for x, p in (doubt or {}).get(i, {c: .998}).items():
            lp[k, INDEX[x]] = p
        best = max((doubt or {}).get(i, {c: .998}).items(), key=lambda q: q[1])
        letters.append((best[0], t + .1, best[1])); t += .2
    lp[:, 0] = (1 - lp[:, 1:].sum(1)).clamp(min=.001)
    return letters, [(t0, lp.log())]


class Combine(unittest.TestCase):
    def send(self, *copies, hz=600):
        r, out = Repeats(INDEX, FRAME), []
        for i, (text, doubt) in enumerate(copies):
            out.append(r.add(hz if not isinstance(hz, list) else hz[i], *copy(i * 8.0, text, doubt)))
        return out

    def test_three_broken_copies_make_one_call(self):
        # K9?AT, ?9SA?, K?SAT: each has two doubtful places, and none is right by itself
        a = {5: {"S": .40, "H": .45}}
        b = {3: {"K": .35, "N": .50}, 7: {"T": .40, "E": .50}}
        c = {4: {"9": .40, "8": .50}}
        got = self.send(("CQ K9SAT", a), ("CQ K9SAT", b), ("CQ K9SAT", c))
        i, j, was, best, p, n = got[-1][0]
        self.assertEqual((was, best, n), ("K8SAT", "K9SAT", 3))
        self.assertGreater(p, .6)

    def test_two_clear_stations_stay_two(self):
        got = self.send(*[(f"CQ {c}", None) for c in ("K1ABC", "K1ABD") * 3])
        for k, out in enumerate(got):
            for q in out:
                self.assertEqual(q[3], ("K1ABC", "K1ABD")[k % 2])

    def test_other_pitch_is_another_station(self):
        self.assertEqual(self.send(("CQ K9SAT", None), ("CQ K8SAT", None), hz=[600, 700]), [[], []])

    def test_once_is_not_a_repeat(self):
        self.assertEqual(self.send(("CQ K9SAT", None)), [[]])

    def test_a_call_cut_short_is_not_offered(self):
        got = self.send(("TU W1WEF", None), ("TU W1WEF", None), ("TU W1W", None), ("TU W1W", None))
        self.assertNotIn("W1W", [q[3] for out in got for q in out])

    def test_decoded_words_are_kept(self):
        make = lambda t, c, best, p, n: W(t, c, best, p, n)
        out = attach([W("CWT", .9), W("PJ", .5), W("WEF", .6)], [(3, 8, "PJWEF", "W1WEF", .99, 9)], make)
        self.assertEqual([(w.text, w.reading) for w in out], [("CWT", None), ("PJ WEF", "W1WEF")])
        out = attach([W("JACK", .9), W("49", .5)], [(0, 6, "JACK49", "JACK48", .99, 9)], make)
        self.assertEqual([(w.text, w.reading) for w in out], [("JACK", None), ("49", "48")])
        same = [W("K9SAT", .9)]
        self.assertEqual(attach(same, [(0, 5, "K9SAT", "K9SAT", .99, 3), (0, 5, "K9SAT", "K9SAR", .3, 2)], make), same)

    def test_search(self):
        self.assertEqual(fuzzy("K9SAT", "CQK9SATK", 0), [(0, 2, 7)])


if __name__ == "__main__":
    unittest.main()
