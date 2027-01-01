"""Checks for repairing doubtful words by their sense. Run:  python test_sense.py"""
import unittest
from sense import Sense, second_reading


def line(text, doubt=""):
    """A line as decoded; letters written small are doubtful."""
    return [(c.upper(), i * .2, .5 if c.islower() else .98) for i, c in enumerate(text)]


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.s = Sense()

    def setUp(self):
        self.s.reset()

    def read(self, text, fit=0.0):
        """fit: how much worse, in nats, the sound fits any other word."""
        got = self.s.read(line(text), lambda i, j, ws: [0.0] + [-fit] * (len(ws) - 1))
        return " ".join(w for w, _ in got)

    def same(self, *lines):
        for t in lines:
            self.assertEqual(t.upper(), self.read(t))

    def test_doubtful_letter(self):
        self.assertEqual("THE NEXT QUALIFYING RUNS", self.read("THE NEXn QUALIFYING RUNS"))
        self.assertEqual("IT WUDNT GO TODAY = SO TU", self.read("IT WUDNT GO TODAc = SO TU"))

    def test_clear_letter_stays(self):
        self.same("THE NEXN QUALIFYING RUNS", "IT WUDNT GO TODAC = SO TU")

    def test_sound_says_no(self):
        self.assertEqual("THE NEXN QUALIFYING RUNS", self.read("THE NEXn QUALIFYING RUNS", fit=40))

    def test_shorthand_is_not_an_error(self):
        self.same("tnx fer call ur rst 579 579 = hw cpy? om", "vy gud sig hr es fb ant", "cul om 73 es hny gl de", "wx hr sunny es cold temp 42f",
                  "rig ftdx10 es ant efhw up 30 ft", "cuagn bcnu gm hpe cu dwn the log")

    def test_callsigns_and_numbers_stay(self):
        self.same("de k9sat k9sat k", "cq skn de n2uhc n2uhc k", "wa6ara de kw6g kn", "ur rst 559 5nn 599", "pwr 100w to g5rv up 35 ft", "grid dm41 dm41",
                  "cq de w5nxt w5nxt", "va3ob/p de wb6zfg")

    def test_names_and_places_stay(self):
        self.same("NAME HR IS GARi GARi", "OP KEITh KEITi", "QTH TEXARKANi TX", "QTH NEAR WIKIEUo AZ")

    def test_split_words(self):
        for a, b in (("PROPA GATION", "PROPAGATION"), ("CON DITIONS", "CONDITIONS"), ("MY S KCC NR 43", "MY SKCC NR 43"), ("VIBROPLEX STRAIG HTKEY", "VIBROPLEX STRAIGHT KEY")):
            self.assertEqual(b, self.read(a))

    def test_run_together(self):
        for a, b in (("THIS KEY BUTHVE A BUG", "THIS KEY BUT HVE A BUG"), ("IWAS GOING TO", "I WAS GOING TO"), ("THE FISTFEELS GUD", "THE FIST FEELS GUD")):
            self.assertEqual(b, self.read(a))

    def test_good_spaces_stay(self):
        self.same("QTH MARS HALL TX", "CHANCE FOR M DASH CLASS FLARES", "THE SUN IS UP NOW", "I AM ON AT 7 PM EST, OR 9 AM PST", "AT 35 30 25 20 15 13 AND 10 WPM",
                  "ANT IS UP 40 FT", "JANUARY 7 0000Z, AND JANUARY 8", "TEMP 42F = BTU")

    def test_call_sent_with_a_gap(self):
        self.same("DE KG 5IEE SKN")
        words = "DE KG 5IEE SKN".split()
        self.s.note(words); self.s.note(words)
        self.assertEqual("DE KG5IEE SKN", self.read("DE KG 5IEE SKN"))

    def test_odd_word_sent_twice_is_the_senders_own(self):
        self.assertEqual("MY DOG WELL IS HERE", self.read("MY DOG WELw IS HERE"))
        self.s.note(["WELW"]); self.s.note(["WELW"])
        self.assertEqual("MY DOG WELW IS HERE", self.read("MY DOG WELw IS HERE"))

    def test_letter_broken_in_two(self):
        self.assertEqual("THE WX WAS NICE", self.read("THE WX ATAS NICE"))

    def test_rough_copy_is_left_alone(self):
        self.same("iee nd fe upn h h0ft myo kekt", "rsts eei ttae e qvex ip", "eeiee setis s ee")

    def test_no_word_list(self):
        s = Sense("no such file")
        self.assertFalse(s.ready)
        self.assertEqual([], s.read(line("THE NEXn RUNS")))

    def test_every_letter_accounted_for(self):
        """Nothing heard may vanish from the note of what was heard."""
        import random
        r = random.Random(4)
        for _ in range(400):
            t = " ".join("".join(r.choice("ETAINOSHRDLUKCMW5N7=?.,/") for _ in range(r.randint(1, 8))) for _ in range(r.randint(1, 8)))
            t = "".join(c.lower() if r.random() < .3 else c for c in t)
            got, heard = self.s.read(line(t), lambda i, j, ws: [0.0] * len(ws)), ""
            for w, h in got:
                heard += w if h is None else h.replace(" ", "").replace("_", "")
            self.assertEqual(t.upper().replace(" ", ""), heard)

    def test_second_reading(self):
        self.assertIsNone(second_reading(self.s, line("GE OM TNX FER CALL"), [], {}, .05))
        got = second_reading(self.s, line("PROPA GATION IS GoOD"), [], {}, .05)
        self.assertEqual([("PROPAGATION", True), ("IS", False), ("GoOD", False)], got)


if __name__ == "__main__":
    unittest.main()
