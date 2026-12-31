"""Checks for the callsign and grid rules. Run:  python test_callsigns.py"""
import json, os, sqlite3, tempfile, unittest
from callsigns import (Classifier, Databases, SENSITIVITY, Settings, Word, explain, headline, itu_prefix, parse_call,
                       parse_grid, pattern_of)


def hear(*bursts, sens="balanced", expect=(), db=None, conf=.95, pitch=600):
    c = Classifier(Settings(sens), db, expect)
    for i, b in enumerate(bursts):
        c.feed([(w, conf) for w in b.split()], i * 4.0, pitch)
    return c


class Base(unittest.TestCase):
    def call(self, c, text, level, role=None):
        r = c.result(text)
        self.assertIsNotNone(r, f"{text} was not put forward as a callsign")
        self.assertEqual(r.level, level, f"{headline(r)}\n{explain(r)}")
        if role:
            self.assertEqual(r.role, role)
        return r

    def grid(self, c, text, *levels):
        r = c.result(text, "grid")
        self.assertIsNotNone(r, f"{text} was not put forward as a grid")
        self.assertIn(r.level, levels or ("probable", "confirmed"), f"{headline(r)}\n{explain(r)}")
        return r

    def none(self, c, text, kind="call"):
        r = c.result(text, kind)
        self.assertTrue(r is None or r.level == "candidate", r and headline(r))


class RequiredTransmissions(Base):
    def test_cq_k9sat_twice(self):
        self.call(hear("CQ CQ DE K9SAT K9SAT"), "K9SAT", "confirmed", "sending")

    def test_cq_test_w1aw(self):
        self.call(hear("CQ TEST W1AW"), "W1AW", "probable", "sending")
        db = Databases(); db.calls.add("W1AW")
        self.call(hear("CQ TEST W1AW", "CQ TEST W1AW", db=db), "W1AW", "confirmed", "sending")

    def test_pa75ov(self):
        c = hear("CQ DE PA75OV PA75OV")
        self.call(c, "PA75OV", "confirmed", "sending")
        self.none(c, "PA75OV", "grid")

    def test_pa75hv_is_a_call_though_it_looks_like_a_grid(self):
        self.assertEqual(parse_grid("PA75HV"), "PA75HV")
        for expect in ((), ("grid",), ("rst", "grid")):
            c = hear("CQ DE PA75HV", expect=expect)
            self.call(c, "PA75HV", "probable", "sending")
            self.none(c, "PA75HV", "grid")

    def test_report_and_grid(self):
        c = hear("K9SAT 599 DM42")
        self.call(c, "K9SAT", "probable", "called")
        self.grid(c, "DM42")
        self.none(c, "DM42")

    def test_my_grid(self):
        self.grid(hear("MY GRID DM42"), "DM42", "confirmed")

    def test_portable(self):
        self.call(hear("CQ K1ABC/P"), "K1ABC/P", "probable", "sending")

    def test_9a1a(self):                         # also reads as the cut number 9111
        self.call(hear("CQ 9A1A"), "9A1A", "probable", "sending")

    def test_1x1(self):
        self.call(hear("CQ K1A"), "K1A", "probable", "sending")

    def test_who_is_calling_whom(self):
        c = hear("K9SAT DE W1AW")
        self.call(c, "K9SAT", "probable", "called")
        self.call(c, "W1AW", "probable", "sending")

    def test_unknown_special_event_calls(self):
        for t in "HA2021ITU TM100TOUR 8J70JARL II2WRTC DL2025BUGA LM9L40Y GB13COL 3DA0RU 4U1UN".split():
            self.call(hear(f"CQ CQ DE {t} {t}"), t, "confirmed", "sending")

    def test_partial_calls(self):
        for t in ("K9S?T", "?9SAT", "K9", "9SAT"):
            r = self.call(hear(f"CQ DE {t}"), t, "candidate")
            self.assertTrue(r.partial)
        c = hear("CQ DE K9 SAT")                 # a false space
        self.call(c, "K9SAT", "probable")
        self.assertEqual(c.result("K9").level, "candidate")

    def test_partial_resolved_later(self):
        c = hear("CQ DE K9S?T")
        self.assertIsNone(c.result("K9S?T").part_of)
        c.feed([(w, .95) for w in "CQ DE K9SAT K9SAT".split()], 9.0, 600)
        self.assertEqual(c.result("K9S?T").part_of, "K9SAT")
        self.call(c, "K9SAT", "confirmed")

    def test_miscopy_never_confirmed(self):
        c = hear("CQ DE K9SAT", "CQ DE K9SAT", "CQ DE K9SAI", "CQ DE K9SAT")
        self.assertEqual(self.call(c, "K9SAI", "candidate").part_of, "K9SAT")
        self.call(c, "K9SAT", "confirmed")
        c = hear("AF4T", "AF4T", "MF4T", "AF4T", "MF4T", "AF4T", "MF4T")     # from the 30 December log
        self.assertNotEqual(c.result("MF4T").level, "confirmed")
        c = Classifier()                         # two different stations one letter apart are both kept
        for i in range(4):
            c.feed([("CQ", .95), ("DE", .95), (("K1ABC", "K1ABD")[i % 2], .95)], i * 4.0, 600)
        self.call(c, "K1ABC", "confirmed"); self.call(c, "K1ABD", "confirmed")

    def test_words_after_a_grid_are_not_joined_to_it(self):
        c = hear("GRID DM42 DE K9SAT K")
        self.grid(c, "DM42", "confirmed")
        self.assertIsNone(c.result("DM42DE"))

    def test_grids_outside_contests(self):
        self.grid(hear("UR 599 599 GRID IS DM42 DM42 HW?"), "DM42", "confirmed")
        self.grid(hear("LOC JO20XX"), "JO20XX", "confirmed")
        self.grid(hear("QTH IS EM12AB"), "EM12AB")
        self.grid(hear("K1ABC DE W5UN FN42"), "FN42")
        self.grid(hear("VVV DE W1XYZ/B W1XYZ/B FN42 FN42"), "FN42")

    def test_calls_shaped_like_grids(self):
        for t in "PA75HV DM42AB FN31PR EA25AX JO20XX HB75AA OE50AB II75AX".split():
            self.assertIsNotNone(parse_grid(t))
            c = hear(f"CQ DE {t} {t}")
            self.call(c, t, "confirmed", "sending")
            self.none(c, t, "grid")
            c = hear(f"MY GRID IS {t}")
            self.grid(c, t)
            self.none(c, t)


class Ambiguity(Base):
    def test_alone_it_stays_open_then_is_settled(self):
        c = hear("PA75HV")
        self.assertTrue(c.result("PA75HV").ambiguous)
        self.assertTrue(c.result("PA75HV", "grid").ambiguous)
        c.changes()
        c.feed([(w, .95) for w in "CQ DE PA75HV PA75HV".split()], 9.0, 600)
        self.call(c, "PA75HV", "confirmed")
        self.assertIsNone(c.result("PA75HV", "grid"))
        self.assertIn("withdrawn", [r.level for r in c.changes() if r.kind == "grid"])

    def test_other_way_round(self):
        c = hear("PA75HV", "MY LOC PA75HV")
        self.grid(c, "PA75HV")
        self.none(c, "PA75HV")

    def test_contest_leans_but_does_not_decide(self):
        plain, contest = hear("DM42AB"), hear("DM42AB", expect=("grid",))
        self.assertGreater(contest.result("DM42AB", "grid").p, plain.result("DM42AB", "grid").p)
        self.assertIsNotNone(contest.result("DM42AB"), "the callsign reading must be kept")
        self.assertAlmostEqual(plain.result("DM42AB", "grid").p, plain.result("DM42AB").other_p)

    def test_cut_number_or_call(self):
        c = hear("K9SAT 5NN N1N", expect=("rst", "nr"))
        self.none(c, "N1N")
        for t in "9A1A N1A N0A N1NN A4A 9A0A TA1A".split():
            self.call(hear(f"CQ TEST {t} {t}", expect=("rst", "nr")), t, "confirmed")


class Words(Base):
    def test_shapes(self):
        good = ("K9SAT W1AW 9A1A K1A PA75OV HA2021ITU 3DA0RU S55S E51AB C6AGU VP2E/K9SAT K9SAT/7/P EA8/DL1ABC/P W1AW/VE3 "
                "K9SAT/QRP K9SAT/MM 4X/K1ABC/P A61AJ 2E0ABC LM9L40Y")
        for t in good.split():
            s = parse_call(t)
            self.assertTrue(s and s.full, t)
        for t in "VP2E/K9SAT K9SAT/7/P EA8/K9SAT/P K9SAT/VE3 K9SAT/QRP".split():
            self.assertEqual(parse_call(t).base, "K9SAT", t)
        for t in "HELLO 599 5NN 14 ? 73 TEST".split():
            self.assertFalse(parse_call(t), t)
        for t in "DM42 K9 K9SA? K9SAT/".split():
            self.assertFalse(parse_call(t).full, t)

    def test_prefixes(self):
        for t in "K9 W1 9A1 A61 S55 3DA E51 PA7 2E0 VK2 J37 1A0".split():
            self.assertTrue(itu_prefix(t), t)
        for t in "QR5 U4T 0A1 1Z9 E1A X5A T1A".split():
            self.assertFalse(itu_prefix(t), t)

    def test_whole_words_only(self):
        c = hear("XK9SATX5Q22 IC7300")
        self.assertIsNone(c.result("K9SAT"))
        self.none(hear("RIG IC7300 ES ANT K3S"), "K3S")

    def test_missing_spaces(self):
        c = hear("CQDEK9SAT K9SATK")
        self.call(c, "K9SAT", "confirmed")
        c = hear("K1ABC5NNDM42")
        self.call(c, "K1ABC", "probable", "called")
        self.grid(c, "DM42")
        self.call(hear("CQ 250 DE W1AW/9IN W1AW/9IN"), "W1AW/9", "confirmed")

    def test_nothing_decoded_is_lost(self):
        text = "CQDEK9SAT K9S?T 5NNDM42 XX7Q9Z ... E E TU73 PA75HV"
        c = Classifier()
        seen = c.feed([(w, .95) for w in text.split()])
        raws = list(dict.fromkeys(s.raw for s in seen))
        self.assertEqual(raws, list(dict.fromkeys(text.split())))
        self.assertEqual("".join(s.text for s in seen if "." not in s.raw), "".join(w for w in text.split() if "." not in w))

    def test_scrap_before_a_report_is_not_a_call(self):
        c = Classifier(); c.feed([("W5NN", .5), ("19", .9)])
        self.assertIsNone(c.result("W5NN"))
        c = Classifier(); c.feed([("CQ", .95), ("W5NN", .95), ("W5NN", .95)])
        self.call(c, "W5NN", "confirmed")        # a real call that ends the same way

    def test_rolling_buffer(self):
        c = hear(*["CQ DE K9SAT"] + ["TNX FER CALL OM UR RST 579 579 NAME BOB"] * 12)
        self.assertLessEqual(sum(len(s.text) + 1 for s in c.tracks[0]["seen"]), 256)
        self.call(c, "K9SAT", "probable")        # out of the buffer, but the verdict stands

    def test_signals_are_kept_apart(self):
        c = Classifier()
        c.feed([("CQ", .95), ("DE", .95), ("K9SAT", .95)], 0, 500)
        c.feed([("K9SAT", .95)], 3, 700)
        self.assertEqual(len(c.tracks), 2)
        self.assertEqual(c.result("K9SAT").count, 1)


class Lists(Base):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def file(self, name, text):
        p = os.path.join(self.dir.name, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_patterns_match_the_published_examples(self):
        for call, pat in dict(VE3NEA="VE3@@@", HA2021ITU="HA2###@@@", N4ZR="N4@@", **{"3DA0RU": "3DA0@@", "4U1UN": "4U1@@"}).items():
            self.assertEqual(pattern_of(call), pat)

    def test_folder(self):
        self.file("MASTER.SCP", "# comment\nK9SAT\nW1AW\nHA2021ITU\nnonsense\n")
        self.file("patt3ch.lst", "+ K9@@@\n+ OH2@@\n  PA7#@@\n")
        self.file("watch.lst", "# beacons\n4U1UN\n")
        db_path = os.path.join(self.dir.name, "SCP.DB")
        con = sqlite3.connect(db_path); con.execute("create table t (id integer, call text)")
        con.execute("insert into t values (1, 'ZL4GW')"); con.commit(); con.close()
        db = Databases(); db.add_folder(self.dir.name)
        self.assertEqual(db.calls, {"K9SAT", "W1AW", "HA2021ITU", "ZL4GW"})
        look = lambda t: db.standing(parse_call(t))
        self.assertEqual([look(t) for t in "4U1UN K9SAT K9XYZ PA75OV JA1ABC K9SAT/P".split()],
                         ["watch", "listed", "common", "seen", "unknown", "listed"])

    def test_binary_list(self):
        p = os.path.join(self.dir.name, "MASTER.DTA")
        with open(p, "wb") as f:
            f.write(b"\x01\x02\0\0K9SAT\0W1AW\0\xff\xfe")
        self.assertEqual(Databases.read_calls(p), {"K9SAT", "W1AW"})

    def test_a_list_helps_but_is_not_required(self):
        db = Databases(); db.calls |= {"W1AW", "K9SAR"}
        self.call(hear("CQ CQ DE K9SAT K9SAT", db=db), "K9SAT", "confirmed")
        self.assertEqual(hear("CQ K9SAT", db=db).result("K9SAT").p, hear("CQ K9SAT").result("K9SAT").p)
        self.assertGreater(hear("W1AW", db=db).result("W1AW").p, hear("W1AW").result("W1AW").p)

    def test_similar_listed_call_never_replaces_the_decoded_one(self):
        db = Databases(); db.calls.add("K9SAR")
        c = Classifier(db=db)
        for i in range(3):
            seen = c.feed([("CQ", .95), Word("K9SAT", .8, "K9SAR", .9)], i * 4.0, 600)
        self.assertEqual(seen[1].text, "K9SAT")
        self.assertIsNotNone(c.result("K9SAT"))
        self.assertNotEqual(c.result("K9SAR").level, "confirmed")       # suggested, never itself decoded

    def test_watch_list_needs_one_hearing(self):
        db = Databases(); db.add_watch("ZD9XF, K1A")
        self.call(hear("CQ ZD9XF", db=db), "ZD9XF", "confirmed")


class SettingsAndEvidence(Base):
    def test_levels_get_harder(self):
        n = [sum(r.level == "confirmed" for r in hear("CQ DE K9SAT", "CQ DE K9SAT", "W1AW", "W1AW", "CQ TEST 9A1A 9A1A 9A1A 9A1A 9A1A",
                                                     sens=s).results.values()) for s in ("aggressive", "balanced", "strict")]
        self.assertEqual(n, [3, 2, 1])

    def test_change_level_live(self):
        c = hear("CQ DE K9SAT K9SAT", sens="strict")
        self.call(c, "K9SAT", "probable")
        c.choose("balanced")
        self.call(c, "K9SAT", "confirmed")

    def test_stricter_level_examines_old_verdicts_again(self):
        c = hear("CQ DE K9SAT K9SAT")
        c.choose("strict")
        self.call(c, "K9SAT", "probable")

    def test_repeats_hours_apart_do_not_add_up(self):
        c = Classifier()
        for i in range(6):
            c.feed([("W1V", .95)], i * 3600.0, 600)
        self.assertEqual(c.result("W1V").count, 1)

    def test_config_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.json")
            with open(p, "w") as f:
                json.dump(dict(levels=dict(balanced=dict(repeats=dict(unknown=9), context=0)), weights=dict(after_de=1.0)), f)
            s = Settings("balanced", p)
            self.assertEqual((s.repeats["unknown"], s.repeats["listed"], s.weights["after_de"]), (9, 2, 1.0))
            self.assertEqual(SENSITIVITY["balanced"]["repeats"]["unknown"], 3)
            with open(p, "w") as f:
                json.dump(dict(weights=dict(typo=1)), f)
            self.assertRaises(ValueError, Settings, "balanced", p)

    def test_poor_copy_counts_less(self):
        self.assertLess(hear("CQ K9SAT", conf=.3).result("K9SAT").p, hear("CQ K9SAT").result("K9SAT").p)

    def test_doubtful_letters_never_confirm(self):
        c = hear(*["CQ CQ DE K9SAT K9SAT"] * 4, conf=.45)
        self.assertNotEqual(c.result("K9SAT").level, "confirmed")
        self.assertEqual(c.spots(), [])

    def test_evidence_is_shown_and_adds_up(self):
        r = hear("CQ DE PA75HV").result("PA75HV")
        self.assertIn("sent right after DE", explain(r))
        self.assertTrue(r.against, "the grid reading must be shown too")
        json.dumps(r.as_dict())

    def test_only_confirmed_senders_are_spotted(self):
        c = hear("CQ DE K9SAT K9SAT", "W1AW 5NN 14", "W1AW 5NN 14", "W1AW 5NN 14", "CQ DE K1ABC")
        self.assertEqual([r.text for r in c.spots()], ["K9SAT"])

    def test_noise_is_not_confirmed(self):
        c = hear("E5E T EE 5I T4T", "H4T ESE 5E", "QR5N V8M IIE5", "M6 TT5E 1KR", "ZL1RP6GEPETER VV3VVV")
        self.assertEqual([r.text for r in c.results.values() if r.level == "confirmed"], [])


try:
    import morse_ai
except (ImportError, SystemExit):
    morse_ai = None


@unittest.skipUnless(morse_ai, "PyTorch is not installed here")
class InTheDecoder(unittest.TestCase):
    def follow(self, key, *lines):
        c, ev = morse_ai.ContestX("K9SAT", key), []
        for i, l in enumerate(lines):
            ev += c.over([(w, .96) for w in l.split()], i * 4.0, "20m")
        return ev, c

    def test_calls_the_old_rules_lost(self):
        for key in ("auto", "cqww", "arrl10", "stewperry", "fieldday"):
            for t in "9A1A N1A N0A PA75HV HA2021ITU 3DA0RU K1ABC/P K6A".split():
                ev, _ = self.follow(key, f"CQ TEST {t} {t}")
                self.assertIn(t, [e[1] for e in ev if e[0] == "call"], f"{t} in {key}")

    def test_grid_contest(self):
        ev, c = self.follow("stewperry", "CQ SP PA75HV", "CQ SP PA75HV", "K9SAT JO20")
        self.assertEqual([e[1:3] for e in ev if e[0] == "exchange"], [("PA75HV", "JO20")])

    def test_vhf_contests(self):
        ev, _ = self.follow("auto", "CQ VHF DE PA75HV PA75HV", "K9SAT 599 DM42")
        self.assertEqual([e[1:3] for e in ev if e[0] == "exchange"], [("PA75HV", "DM42")])
        ev, _ = self.follow("euvhf", "CQ TEST DL75AA DL75AA", "K9SAT 599 014 JO20XX")
        self.assertEqual([e[1:3] for e in ev if e[0] == "exchange"], [("DL75AA", "014 JO20XX")])

    def test_garbage_never_stops_it(self):
        import random
        rnd = random.Random(1)
        parts = "5NN 599 CQ DE TEST TU K9SAT W1AW/9 PA75HV DM42 / ? = . , 9 IN 5N9 K R 73 EE STEVE AZ 3TN6 QRZ? N1N".split()
        for key in list(morse_ai.CONTESTS) + ["auto"] * 40:
            c, s = morse_ai.ContestX("K9SAT", key, known={"K9SAT", "KO4VW"}, to_me=rnd.random() < .5), morse_ai.WordSplitter()
            for i in range(60):
                words = ["".join(rnd.choice(parts) if rnd.random() < .5 else rnd.choice(morse_ai.CHARS[1:]) for _ in range(rnd.randint(1, 5)))
                         for _ in range(rnd.randint(1, 7))]
                s(" ".join(words))
                toks = [morse_ai.Word(w, rnd.random(), *((rnd.choice(["KO4VW", "19", "5NN"]), rnd.random()) if rnd.random() < .1 else ()))
                        for w in words]
                c.settle(i * 3.0)
                c.over(toks, i * 3.0, "20m", rnd.choice([500, 600, 700]))
                c.coach(i * 3.0)
                for r in c.engine.changes():
                    explain(r), headline(r), json.dumps(r.as_dict())

    def test_prompt_follows_the_verdict(self):
        _, c = self.follow("auto", "CQ TEST G3ABC G3ABC TEST")
        self.assertEqual(c.coach(1.0)[0], "SEND YOUR CALL")

    def test_windows_of_weak_copy_are_kept_and_noise_is_not(self):
        weak = [(ch, i * .4, .35) for i, ch in enumerate("K9SAT")]
        self.assertTrue(morse_ai.readable(weak))
        self.assertFalse(morse_ai.readable(weak, strict=True))      # the rule that hid weak signals
        self.assertFalse(morse_ai.readable([("T", 1, .6)]))         # one letter is no evidence

    def test_practice_text_leaves_out_cut_letters(self):
        chars = [("E", .1, .95), (" ", .9, 1)] + [(ch, 1.5 + i * .5, .95) for i, ch in enumerate("K9SAT")] + [(" ", 4.6, 1)] \
            + [(ch, 5.2 + i * .5, .95) for i, ch in enumerate("W1AW")] + [(" ", 8, 1), ("T", 11.9, .95)]
        text, a, b = morse_ai.whole_words(chars, 12.0)
        self.assertEqual((text, a, b), ("K9SAT W1AW", .9, 8))

    def test_own_copy_is_not_training_material(self):
        import tempfile, numpy as np
        with tempfile.TemporaryDirectory() as d:
            x = np.ones(3000, np.complex64)
            for i, more in enumerate((dict(), dict(kind="pseudo"), dict(kind="rejected"), dict(kind="operator", group="a"),
                                      dict(kind="verified", group="a"), dict(kind="operator", group="a"))):
                np.savez(os.path.join(d, f"{10 ** 17 + i}.npz"), x=x, text="K9SAT W1AW", **more)
            lr = morse_ai.Learner(None, "", d)
            self.assertEqual(lr.kinds["unverified"], 1)
            self.assertEqual(sorted((len(lr.clips), len(lr.tests))), [0, 3])     # one station's clips stay together
            self.assertEqual(len(morse_ai.Learner(None, "", d, pseudo=True).clips) + len(lr.tests), 5)

    def test_call_list_survives_doubtful_letters(self):
        import torch
        book = morse_ai.CallBook({"K9SAT"})
        book.recent["K9SAr"] = 1                 # lowercase stopped version 14 in the middle of a contest
        lp = torch.zeros(60, len(morse_ai.CHARS) + 1).log_softmax(-1)
        self.assertIn(book.read(lp, "K9SAR")[0], ("K9SAT", "K9SAR"))

    def test_misread_test_is_not_the_station(self):
        ev, c = self.follow("auto", "CQ T5T K9SAT K9SAT TEST")
        self.assertTrue(c.running)
        ev, c = self.follow("auto", "CQ T5T G3ABC G3ABC TEST")
        self.assertEqual([e[1] for e in ev if e[0] == "call"], ["G3ABC"])

    def test_word_splitter(self):
        s = morse_ai.WordSplitter()
        self.assertEqual(s("CQPOTAKD7LXK"), "CQ POTA KD7LX K")
        for t in "HA2021ITU PA75HV 9A1A TM100TOUR VP2E/K9SAT".split():
            self.assertEqual(s(t), t)


if __name__ == "__main__":
    unittest.main()
