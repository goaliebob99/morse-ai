"""Checks for recording and audio input. Run:  python test_recorder.py"""
import glob, json, os, tempfile, time, unittest
import numpy as np
import recorder as r


def flat(*a):
    pass


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory(); self.addCleanup(self.d.cleanup)

    def sound(self, n, ch=1, seed=0, bits=24):
        q = np.random.default_rng(seed).integers(-2 ** (bits - 2), 2 ** (bits - 2), (n, ch))
        return (q / 2 ** (bits - 1)).astype(np.float32)

    def run_archive(self, blocks, fs=48000, **k):
        a = r.Archive(self.d.name, info=dict(device="test"), spare_gb=0, say=flat, **k)
        t = 1.8e9
        for x in blocks:
            t += len(x) / fs
            a.audio(x, t, fs)
        return a

    def files(self, ext="json"):
        return sorted(glob.glob(os.path.join(self.d.name, "*." + ext)))

    def metas(self):
        out = []
        for f in self.files():
            with open(f) as h:
                out.append(json.load(h))
        return out

    def test_bit_exact_flac_and_wav(self):
        keep = r.soundfile
        try:
            for lib in ([keep] if keep else []) + [None]:
                for bits in (16, 24):
                    r.soundfile = lib
                    x = self.sound(48000 * 3, 1, bits, bits)
                    a = self.run_archive(np.array_split(x, 12)); a.close()
                    p = [f for f in self.files("*") if not f.endswith("json")][-1]
                    y, fs = r.read_audio(p)
                    self.assertEqual(fs, 48000)
                    self.assertTrue(np.array_equal(x, y), f"{p} {bits} bits")
                    for f in self.files("*"):
                        os.remove(f)
        finally:
            r.soundfile = keep

    def test_nothing_lost_between_files(self):
        x = self.sound(48000 * 7)
        a = self.run_archive(np.array_split(x, 28), minutes=2 / 60); a.close()
        got = self.metas()
        self.assertEqual(len(got), 4)
        y = np.concatenate([r.read_audio(os.path.join(self.d.name, m["file"]))[0] for m in got])
        self.assertTrue(np.array_equal(x, y))
        self.assertEqual([m["first_sample"] for m in got], [0, 96000, 192000, 288000])

    def test_same_channels_stored_once(self):
        one = self.sound(48000)
        a = self.run_archive([np.repeat(one, 2, 1)]); a.close()
        self.assertEqual(self.metas()[0]["channels_kept"], [0])
        a = self.run_archive([self.sound(48000, 2)]); a.close()
        self.assertEqual(self.metas()[-1]["channels_kept"], [0, 1])

    def test_dither_does_not_make_extra_channels(self):
        one, rng = self.sound(48000 * 2, 1, 5, 16), np.random.default_rng(3)
        x = np.concatenate([one] + [one + rng.integers(-1, 2, one.shape) / 32768] + [rng.integers(-1, 2, one.shape) / 32768 for _ in range(6)], 1)
        a = self.run_archive(np.array_split(x.astype(np.float32), 8)); a.close()
        m = self.metas()
        self.assertEqual((len(m), m[0]["channels_kept"]), (1, [0]))
        self.assertTrue(np.array_equal(r.read_audio(os.path.join(self.d.name, m[0]["file"]))[0], one))

    def test_late_signal_lands_in_the_right_file(self):
        a = self.run_archive(np.array_split(self.sound(48000 * 5), 20), minutes=2 / 60)
        a.signal(1.0, 1.5, text="K9SAT", doubtful=True)
        a.event("frequency", 4.5, mhz=7.03); a.close()
        got = self.metas()
        self.assertEqual(got[0]["signals"][0]["start"], 1.0)
        self.assertEqual([len(m["signals"]) for m in got], [1, 0, 0])
        self.assertEqual(got[2]["events"][0]["mhz"], 7.03)

    def test_limit_keeps_a_mix_and_marked_files(self):
        a = r.Archive(self.d.name, gb=.004, spare_gb=0, minutes=1 / 60, say=flat)
        t = 1.8e9
        for i in range(60):
            t += 1
            a.audio(self.sound(48000, 1, i), t, 48000)
            a.signal(i + .1, i + .9, text="X", doubtful=i % 3 == 0) if i % 3 != 1 else None
            if i == 3:
                time.sleep(.3)
                first = self.files()[0]; m = self.metas()[0]; m["keep"] = True
                with open(first, "w") as h: json.dump(m, h)
        a.close()
        self.assertLess(a.size(), .0043e9)
        self.assertTrue(os.path.exists(first))
        kinds = {m["kind"] for m in self.metas()}
        self.assertGreaterEqual(len(kinds & {"difficult", "strong", "quiet"}), 3)

    def test_crash_leaves_readable_audio(self):
        keep, r.soundfile = r.soundfile, None
        try:
            p = os.path.join(self.d.name, "20260101_000000Z.wav")
            f = r.WavFile(p + ".part", 48000, 1); f.write(np.arange(48000)[:, None]); f.f.flush()
            r.Archive(self.d.name, spare_gb=0, say=flat).close()
            self.assertEqual(len(r.read_audio(p)[0]), 48000)
        finally:
            r.soundfile = keep


class Stream(unittest.TestCase):
    def test_no_seams_when_resampling(self):
        for fs in (44100, 48000, 96000):
            x = np.random.default_rng(1).standard_normal(fs * 2).astype(np.float32)
            s = r.Resampler(fs, 8000)
            y = np.concatenate([s(b) for b in np.array_split(x, 9)])
            whole = r.sps.resample_poly(x, s.up, s.down)
            k = s.edge // s.down * s.up
            self.assertGreater(len(y), 15000)
            self.assertLess(np.abs(y[k:] - whole[k:len(y)]).max(), 1e-5, fs)

    def fake(self, script):
        """A sound card that follows a script of (blocks, pause)."""
        import threading
        class SD:
            opened = 0
            def query_devices(s, d=None, k=None): return dict(name="Fake", default_samplerate=8000.0, max_input_channels=1)
            class InputStream:
                def __init__(s, callback, **k): s.cb, s.go = callback, True
                def __enter__(s):
                    n = SD.opened; SD.opened += 1
                    def run():
                        due = time.monotonic()
                        for blocks, pause in script[min(n, len(script) - 1)]:
                            for _ in range(blocks):
                                due += .05
                                time.sleep(max(0, due - time.monotonic()))
                                if s.go: s.cb(np.full((400, 1), .1, np.float32), 400, None, None)
                            due += pause
                    threading.Thread(target=run, daemon=True).start()
                def __exit__(s, *a): s.go = False
        return SD()

    def take(self, inp, seconds):
        t, n = time.monotonic(), 0
        for y in inp.blocks():
            n += len(y)
            if time.monotonic() - t > seconds: return n

    def test_gap_is_noticed(self):
        inp = r.AudioInput(self.fake([[(45, .5), (60, 0)]]), None, 8000, lambda x: x[:, 0], lambda i: 1, say=flat)
        with inp: self.take(inp, 4.5)
        self.assertEqual(inp.gaps, 1)

    def test_steady_audio_has_no_gaps(self):
        inp = r.AudioInput(self.fake([[(90, 0)]]), None, 8000, lambda x: x[:, 0], lambda i: 1, say=flat)
        with inp: self.take(inp, 3.5)
        self.assertEqual(inp.gaps, 0)

    def test_reconnects(self):
        inp = r.AudioInput(self.fake([[(10, 0)], [(200, 0)]]), None, 8000, lambda x: x[:, 0], lambda i: 1, say=flat)
        inp.LOST = 1.0
        with inp: self.take(inp, 5)
        self.assertEqual(inp.reopened, 1)


if __name__ == "__main__":
    unittest.main()
