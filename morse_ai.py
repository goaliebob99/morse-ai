#!/usr/bin/env python3
"""
morse_ai.py - neural-network Morse (CW) decoder for weak signals.

  python morse_ai.py gpu                           check whether the NVIDIA GPU is in use
  python morse_ai.py devices                       list audio inputs
  python morse_ai.py listen [--device N]           decode the microphone or radio input
  python morse_ai.py listen --learn                same, and keep learning from what it hears
  python morse_ai.py listen --learn --rig localhost:4532 --scan 7.000-7.050,14.000-14.060
                                                   tune the radio itself, hunting for Morse
  python morse_ai.py study band.wav                learn from a long recording, no transcript
  python morse_ai.py decode recording.wav          decode a WAV file
  python morse_ai.py simulate "CQ DE W1AW" t.wav --snr -10    make a test signal
  python morse_ai.py learn clip.wav "CQ DE W1AW"   teach it from your own clip
  python morse_ai.py train --minutes 60 --resume   more practice on simulated signals

Output: UPPERCASE = confident, lowercase = best guess, treat with suspicion.
SNR figures are key-down signal power against noise in a 2500 Hz bandwidth.
"""
import argparse, copy, glob, math, os, queue, shutil, socket, sys, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as sps
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "morse_model.pt")

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
    "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
    "8": "---..", "9": "----.", "/": "-..-.", "?": "..--..", ".": ".-.-.-",
    ",": "--..--", "=": "-...-",
}
CHARS = " " + "".join(MORSE)                    # network class = index + 1
C2I = {c: i + 1 for i, c in enumerate(CHARS)}   # class 0 is the CTC "blank"

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUDIO_FS = 8000          # audio is resampled to this
BB_FS = 250              # rate after mixing the tone down to 0 Hz
DECIM = AUDIO_FS // BB_FS
NFFT, WIN, HOP = 32, 16, 3
KEEP = 12                # keep +/-12 bins = +/-94 Hz around the tone
STRIDE = 2
FRAME_S = HOP * STRIDE / BB_FS                  # seconds per network output


# ------------------------------------------------------------------ simulator
WORDS = ("CQ DE TEST QRZ QSL QTH QRM QRN QSB QRP QRO QSO RST UR 599 5NN 73 88 TU "
         "TNX FER CALL NAME IS OP HW CPY BK KN SK AR WX RIG ANT DIPOLE WATTS PSE "
         "AGN K R THE AND FOR YOU ARE GUD GM GA GE ES HR VY FB OM DR HPE CUL ABT "
         "RAIN SUNNY COLD TEMP VERTICAL YAGI SOTA POTA PARK NR STATE").split()


def random_text(rng, n):
    """Mostly random characters, so the net learns sounds rather than guessing words."""
    L, D = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
    pick = lambda s, k: "".join(s[i] for i in rng.integers(len(s), size=k))
    out = ""
    while len(out) < n:
        r = rng.random()
        if r < 0.30:
            w = WORDS[rng.integers(len(WORDS))]
        elif r < 0.50:
            w = pick(L, rng.integers(1, 3)) + pick(D, 1) + pick(L, rng.integers(1, 4))
        elif r < 0.85:
            w = pick(L, rng.integers(1, 7))
        else:
            w = pick(CHARS[1:], rng.integers(1, 6))
        out += w + " "
    return out


def key_text(rng, text, wpm, sloppy=0.0, weight=3.0, char_gap=3.0, word_gap=7.0):
    """Turn text into on/off times. Returns intervals (k,2) and per-character spans."""
    dit = 1.2 / wpm
    j = lambda u: max(0.35 * u, u * (1 + sloppy * rng.standard_normal())) * dit
    t, iv, spans = 0.0, [], []
    for w, word in enumerate(text.split()):
        if w:
            g = j(word_gap)
            spans.append((" ", t, t + g))
            t += g
        for i, c in enumerate(word):
            if i:
                t += j(char_gap)
            t0 = t
            for k, e in enumerate(MORSE[c]):
                if k:
                    t += j(1.0)
                d = j(1.0 if e == "." else weight)
                iv.append((t, t + d))
                t += d
            spans.append((c, t0, t))
    return np.array(iv), spans


def envelope(iv, t0, n, fs):
    """Keying envelope sampled at fs (each sample is the mean over its width)."""
    if not len(iv):
        return np.zeros(n)
    cum = np.concatenate([[0], np.cumsum(iv[:, 1] - iv[:, 0])])
    xs = np.empty(2 * len(iv)); ys = np.empty_like(xs)
    xs[0::2], xs[1::2] = iv[:, 0], iv[:, 1]
    ys[0::2], ys[1::2] = cum[:-1], cum[1:]
    return np.diff(np.interp(t0 + np.arange(n + 1) / fs, xs, ys)) * fs


def slow_noise(rng, n, fs, rate):
    """Smooth random curve, about unit variance, changing `rate` times a second."""
    k = max(4, int(n / fs * rate) + 4)
    return np.interp(np.arange(n), np.linspace(0, n, k), rng.standard_normal(k))


def random_keying(rng, n):
    """A random operator somewhere in the middle of sending."""
    wpm = rng.uniform(9, 36)
    dur = n / BB_FS
    text = random_text(rng, int(dur * wpm / 60 * 6.5) + 6)
    iv, spans = key_text(rng, text, wpm, sloppy=rng.choice([0, .05, .1, .16]),
                         weight=rng.uniform(2.6, 3.6), char_gap=rng.uniform(2.6, 4.2),
                         word_gap=rng.uniform(6, 10))
    r = rng.random()
    t0 = rng.uniform(0, 3) if r < 0.6 else -rng.uniform(0, dur * 0.6)
    if rng.random() < 0.2:                       # transmission stops part-way
        stop = t0 + rng.uniform(0.3, 1.0) * dur
        spans = [s for s in spans if s[2] <= stop]
        last = max([s[2] for s in spans if s[0] != " "], default=t0)
        iv = iv[iv[:, 1] <= last + 1e-6]
    lab = "".join(c for c, a, b in spans if a >= t0 - .02 and b <= t0 + dur + .02)
    return envelope(iv, t0, n, BB_FS), lab.strip()


def synth(rng, n, snr_lo, snr_hi):
    """One simulated radio clip at baseband, with its true text."""
    t = np.arange(n) / BB_FS
    if rng.random() < 0.07:
        env, lab = np.zeros(n), ""               # nobody there: must stay silent
    else:
        env, lab = random_keying(rng, n)
    amp = np.ones(n)
    if rng.random() < 0.5:                       # QSB: fading
        amp = 10 ** (rng.uniform(1, 5) * slow_noise(rng, n, BB_FS, rng.uniform(.1, 1)) / 20)
        amp = np.minimum(amp, 2)
    f = rng.uniform(-12, 12) + rng.uniform(0, 3) * slow_noise(rng, n, BB_FS, .15)
    x = env * amp * np.exp(2j * np.pi * np.cumsum(f) / BB_FS + 1j * rng.uniform(0, 6.28))
    snr = rng.uniform(snr_lo, snr_hi)
    npow = BB_FS / (2500 * 10 ** (snr / 10))
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(npow / 2)
    if rng.random() < 0.4:                       # hiss that is not flat across the band
        fr = np.fft.fftfreq(n)
        db = rng.uniform(-6, 6) * fr * 2 + rng.uniform(0, 3) * np.cos(
            2 * np.pi * (fr * rng.uniform(.5, 3) + rng.random()))
        noise = np.fft.ifft(np.fft.fft(noise) * 10 ** (db / 20))
    if rng.random() < 0.4:                       # noise floor rising and falling
        noise = noise * 10 ** (rng.uniform(1, 4) * slow_noise(rng, n, BB_FS, rng.uniform(.1, 1.5)) / 20)
    if rng.random() < 0.45:                      # QRN: static crashes and crackle
        for _ in range(rng.poisson(n / BB_FS * rng.uniform(.2, 3))):
            a = rng.integers(n); k = min(n - a, int(rng.uniform(1, 60)))
            noise[a:a + k] *= 1 + rng.uniform(1, 9) * np.exp(-3 * np.arange(k) / k)
    x = x + noise
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):   # QRM: neighbouring stations
        off = rng.uniform(38, 120) * rng.choice([-1, 1])
        lvl = 10 ** (rng.uniform(-10, 8) / 20)
        e = np.ones(n) if rng.random() < .25 else random_keying(rng, n)[0]
        x = x + lvl * e * np.exp(2j * np.pi * off * t + 1j * rng.uniform(0, 6.28))
    if rng.random() < 0.3:                       # receiver AGC pumping
        x = x * 10 ** (2 * slow_noise(rng, n, BB_FS, .5) / 20)
    return x.astype(np.complex64), lab


# -------------------------------------------------------------------- network
_window = torch.hann_window(WIN)


def features(x):
    """(batch, samples) complex baseband -> (batch, frames, bins) log spectrogram."""
    fr = x.unfold(-1, WIN, HOP) * _window.to(x.device)
    p = torch.fft.fft(fr, n=NFFT).abs() ** 2
    p = torch.cat([p[..., -KEEP:], p[..., :KEEP + 1]], -1)
    db = torch.log(p + 1e-12)
    db = db - db.flatten(1).median(1).values[:, None, None]
    return (db / 2).clamp(-3, 5)


class MorseNet(nn.Module):
    def __init__(self, hidden=144):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, (5, 5), stride=(1, 2), padding=(2, 2))
        self.c2 = nn.Conv2d(16, 24, (5, 3), stride=(STRIDE, 2), padding=(2, 1))
        self.proj = nn.Linear(24 * 7, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.rnn = nn.LSTM(hidden, hidden, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, len(CHARS) + 1)

    def forward(self, feats):
        h = F.relu(self.c2(F.relu(self.c1(feats[:, None]))))
        h = h.permute(0, 2, 1, 3).flatten(2)
        h, _ = self.rnn(F.relu(self.norm(self.proj(h))))
        return self.out(h).log_softmax(-1)


def load_model(path):
    if not os.path.exists(path):
        sys.exit(f"Model file not found: {path}\nKeep morse_model.pt beside this program, "
                 "or make one with:  python morse_ai.py train")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = MorseNet(sd["norm.weight"].shape[0])
    m.load_state_dict(sd)
    return m.to(DEV).eval()


def save_model(m, path):
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, path + ".tmp")
    os.replace(path + ".tmp", path)


def ctc_chars(logp):
    """Greedy decode of (frames, classes) -> [(char, time_s, confidence)]."""
    p, k = logp.exp().max(-1)
    p, k = p.tolist(), k.tolist()
    out, prev = [], 0
    for i, (pi, ki) in enumerate(zip(p, k)):
        if ki and ki != prev:
            out.append([CHARS[ki - 1], (i + .5) * FRAME_S, pi])
        elif ki and pi > out[-1][2]:
            out[-1][1:] = [(i + .5) * FRAME_S, pi]
        prev = ki
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def ctc_loss(model, x, labels):
    lp = model(features(x.to(DEV, non_blocking=True)))
    lens = torch.tensor([len(l) for l in labels])
    tgt = torch.tensor([C2I[c] for l in labels for c in l], dtype=torch.long, device=DEV)
    il = torch.full((len(labels),), lp.shape[1], dtype=torch.long)
    loss = F.ctc_loss(lp.transpose(0, 1), tgt, il, lens, reduction="none", zero_infinity=True)
    return (loss / (lens.to(DEV) + 4)).mean()


def sim_batch(rng, size, lo, hi, seconds=None):
    n = int((seconds or rng.uniform(5, 13)) * BB_FS)
    xs, ls = zip(*[synth(rng, n, lo, hi) for _ in range(size)])
    return torch.from_numpy(np.stack(xs)), ls


class SimData(torch.utils.data.IterableDataset):
    """Endless simulated batches, made by several CPU processes to keep a GPU busy."""
    def __init__(self, size, level, seed):
        self.size, self.level, self.seed = size, level, seed

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            lo = float(self.level[0])
            yield sim_batch(rng, self.size, lo, lo + 14)


def train(a):
    gpu = DEV.type == "cuda"
    seed = a.seed if a.seed is not None else int(time.time())
    size = a.batch or (128 if gpu else 32)
    workers = a.workers if a.workers is not None else (min(8, max(1, (os.cpu_count() or 2) - 1)) if gpu else 0)
    level = torch.zeros(1).share_memory_()       # weakest signal, shared with the workers
    level[0] = -15 if a.resume else 4
    data = iter(torch.utils.data.DataLoader(SimData(size, level, seed), batch_size=None,
                                            num_workers=workers, pin_memory=gpu))
    print(f"Training on {DEV}, batch {size}, {workers} helper processes")
    model = MorseNet(a.hidden).to(DEV)
    if a.resume:
        model = load_model(a.model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    start, step, avg = time.time(), 0, None
    total = a.minutes * 60
    peak = a.lr or (8e-4 if a.resume else 3e-3)
    last_save = start
    while (el := time.time() - start) < total:
        q = el / total
        lr = peak * min(1, (step + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * q)) + 1e-5
        for g in opt.param_groups:
            g["lr"] = lr
        # begin with loud signals, then dig steadily deeper into the noise
        lo = -15 if a.resume else 4 - 19 * min(1, q / 0.4)
        level[0] = lo
        model.train()
        loss = ctc_loss(model, *next(data))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        avg = loss.item() if avg is None else .98 * avg + .02 * loss.item()
        step += 1
        if step % 100 == 0:
            print(f"{el/60:6.1f} min  step {step:6d}  weakest {lo:5.1f} dB  loss {avg:.3f}", flush=True)
        if time.time() - last_save > 120:
            save_model(model, a.model); last_save = time.time()
    save_model(model, a.model)
    print("saved", a.model)


# --------------------------------------------------------------- audio decoding
_lp = sps.firwin(513, 115, fs=AUDIO_FS)


def to_baseband(audio, f0):
    t = np.arange(len(audio)) / AUDIO_FS
    y = sps.oaconvolve(audio * np.exp(-2j * np.pi * f0 * t), _lp, mode="same")
    return y[DECIM // 2::DECIM].astype(np.complex64)


def find_tones(audio, lo, hi, count=4):
    """Likely signal frequencies: narrow peaks standing above the local noise floor."""
    f, p = sps.welch(audio, AUDIO_FS, nperseg=2048, nfft=4096)
    floor = sps.medfilt(p, 201) + 1e-20
    r = np.where((f >= lo) & (f <= hi), p / floor, 0)
    found = []
    for _ in range(count):
        k = int(r.argmax())
        if r[k] < 1.5:
            break
        found.append(float(f[k]))
        r[np.abs(f - f[k]) < 25] = 0
    return found


class Decoder:
    """Streaming decoder. Each stretch of audio is read with context on both sides."""
    WINDOW, STEP = 12.0, 0.5

    def __init__(self, model, tone=None, lo=300, hi=1200, lag=2.0, learner=None):
        self.model, self.fixed, self.lo, self.hi = model, tone, lo, hi
        self.buf = np.zeros(0, np.float32)
        self.t0 = 0.0            # time of buf[0]
        self.done = 0.0          # everything before this has been reported
        self.tone = tone
        self.last, self.last_t = " ", -1.0
        self.LAG, self.learner = lag, learner

    def reset(self):
        """Forget the current station, for example after retuning."""
        self.t0 += len(self.buf) / AUDIO_FS
        self.done, self.last, self.last_t = self.t0, " ", self.t0
        self.buf, self.tone = np.zeros(0, np.float32), self.fixed

    def feed(self, audio, final=False):
        """Add audio; returns newly decoded [(char, time, confidence)]."""
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        while True:
            end = self.t0 + len(self.buf) / AUDIO_FS
            until = self.done + self.STEP
            if end >= until + self.LAG:
                out += self._window(until + self.LAG, until)
            elif final and end > self.done:
                out += self._window(end, end + 1)
                return out
            else:
                return out
            drop = int((self.done + self.LAG + self.STEP - self.WINDOW - self.t0) * AUDIO_FS)
            if drop > 0:
                self.buf = self.buf[drop:]
                self.t0 += drop / AUDIO_FS

    def _window(self, end, until):
        a = max(self.t0, end - self.WINDOW)
        i0, i1 = round((a - self.t0) * AUDIO_FS), round((end - self.t0) * AUDIO_FS)
        x = self.buf[i0:i1]
        since, self.done = self.done, until
        if len(x) < AUDIO_FS or not np.any(x):
            return []
        tones = [self.fixed] if self.fixed else find_tones(x, self.lo, self.hi)
        if not self.fixed and self.tone:
            tones = [self.tone] + tones
        if not tones:
            return []
        bb = torch.from_numpy(np.stack([to_baseband(x, f) for f in tones]))
        with torch.no_grad():
            lp = self.model(features(bb.to(DEV))).cpu()
        res = [ctc_chars(l) for l in lp]
        # The network itself judges which tone is really Morse.
        score = [sum(2 * c[2] - 1 for c in r if c[0] != " ") for r in res]
        best = int(np.argmax(score))
        if not self.fixed:
            if self.tone:
                near = [i for i in range(len(tones)) if abs(tones[i] - self.tone) <= 20]
                mine = max(near, key=lambda i: score[i])
                if score[mine] > 1.0 or score[best] < 3.0:
                    best = mine                 # stay with the station we have
            elif score[best] < 1.0:
                best = None
        if self.learner:
            i = 0 if best is None else best
            self.learner.offer(bb[i].numpy(), res[i], end)
        if best is None:
            return []
        if not self.fixed:
            self.tone = tones[best]
        out = []
        for c, t, p in res[best]:
            t += a
            # Timing can shift slightly between readings, so look back a little and
            # skip whatever has already been reported.
            if not since - 0.15 <= t < until or t <= self.last_t:
                continue
            if c == self.last and (c == " " or t - self.last_t < 0.12):
                continue
            out.append((c, t, p))
            self.last, self.last_t = c, t
        return out


class Learner:
    """Self-teaching. Copy that was strong enough to be sure about is buried in extra
    noise, some of it recorded from your own band, and the network practises reading
    it. A new version is used only if it does better on clips held back for testing
    without getting worse on simulated signals."""
    NEED, KEEP_MAX = 8, 600

    def __init__(self, model, path, folder, log=print):
        self.model, self.path, self.folder, self.log = model, path, folder, log
        self.lock = threading.Lock()
        self.clips, self.tests, self.noise = [], [], []
        self.new, self.next_t, self.next_noise, self.decoder = 0, 0.0, 0.0, None
        self.stop = threading.Event()
        self.ref = None
        os.makedirs(folder, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(folder, "*.npz")))[-self.KEEP_MAX:]:
            z = np.load(f)
            self._file(z["x"], str(z["text"]))

    def _file(self, x, text):
        with self.lock:
            if not text:
                self.noise = (self.noise + [x])[-100:]
                return
            self.new += 1
            if (len(self.clips) + len(self.tests)) % 5 == 4:
                self.tests = (self.tests + [(x, text)])[-60:]
            else:
                self.clips = (self.clips + [(x, text)])[-self.KEEP_MAX:]

    def offer(self, x, chars, t):
        n = int(Decoder.WINDOW * BB_FS)
        if len(x) < n:
            return
        x = x[:n] / (np.sqrt(np.mean(np.abs(x[:n]) ** 2)) + 1e-12)
        letters = [c for c in chars if c[0] != " "]
        if len(letters) >= 8 and min(c[2] for c in chars) >= 0.9 and t >= self.next_t:
            self.next_t = t + Decoder.WINDOW
            text = "".join(c[0] for c in chars).strip()
        elif not letters and t >= self.next_noise:
            self.next_noise = t + 2 * Decoder.WINDOW
            text = ""
        else:
            return
        self._file(x, text)
        np.savez(os.path.join(self.folder, f"{time.time_ns()}.npz"), x=x, text=text)

    def _bury(self, rng, x, noise):
        n = len(x)
        x = x * np.exp(2j * np.pi * rng.uniform(-10, 10) * np.arange(n) / BB_FS)
        power = np.percentile(np.abs(np.convolve(x, np.ones(10) / 10, "same")) ** 2, 85)
        if noise and rng.random() < 0.5:
            v = np.roll(noise[rng.integers(len(noise))], rng.integers(n))
            v = v / (np.sqrt(np.mean(np.abs(v) ** 2)) + 1e-12)
        else:
            v = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        snr = rng.uniform(-13, -2)
        return (x + v * math.sqrt(power * BB_FS / 2500 / 10 ** (snr / 10))).astype(np.complex64)

    def _batch(self, rng, clips, noise, size):
        pick = [clips[i] for i in rng.integers(len(clips), size=size)]
        return torch.from_numpy(np.stack([self._bury(rng, x, noise) for x, _ in pick])), [l for _, l in pick]

    def ready(self):
        return self.new >= self.NEED and len(self.clips) >= self.NEED and self.tests

    def practise(self):
        with self.lock:
            clips, tests, noise = list(self.clips), list(self.tests), list(self.noise)
            self.new = 0
        gpu = DEV.type == "cuda"
        rng = np.random.default_rng()
        fixed = np.random.default_rng(1)
        sim = sim_batch(fixed, 64, -12, 0, 10)
        real = self._batch(fixed, tests, noise, 48)

        def measure(m):
            m.eval()
            with torch.no_grad():
                return ctc_loss(m, *sim).item(), ctc_loss(m, *real).item()
        s0, r0 = measure(self.model)
        if self.ref is None:
            self.ref = s0
        m = copy.deepcopy(self.model)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
        steps, size = (300, 64) if gpu else (60, 16)
        for i in range(steps):
            if self.stop.is_set():
                return
            m.train()
            for g in opt.param_groups:
                g["lr"] = 2e-4 * (1 - i / steps) + 1e-5
            loss = ctc_loss(m, *self._batch(rng, clips, noise, size)) \
                + ctc_loss(m, *sim_batch(rng, size, -15, 0, 12))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        s1, r1 = measure(m)
        if r1 < 0.99 * r0 and s1 < 1.04 * self.ref:
            backup(self.path)
            save_model(m, self.path)
            self.model = m
            if self.decoder:
                self.decoder.model = m
            self.log(f"[learned from {len(clips)} clips: {1 - r1 / r0:.0%} better on held-back copy]")
        else:
            self.log(f"[practised on {len(clips)} clips: no improvement, kept the current model]")

    def run(self):
        while not self.stop.wait(1.0):
            if self.ready():
                self.practise()


def backup(path):
    if os.path.exists(path) and not os.path.exists(path + ".bak"):
        shutil.copy(path, path + ".bak")


def show(chars, threshold=0.7):
    return "".join(c if p >= threshold else c.lower() for c, _, p in chars)


def read_wav(path):
    fs, x = wavfile.read(path)
    if x.dtype.kind == "u":
        x = x.astype(np.float32) - 128
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != AUDIO_FS:
        g = math.gcd(int(fs), AUDIO_FS)
        x = sps.resample_poly(x, AUDIO_FS // g, fs // g).astype(np.float32)
    return x / (np.abs(x).max() + 1e-9)


def make_decoder(a):
    return Decoder(load_model(a.model), a.tone, a.low, a.high, a.delay)


def cmd_decode(a):
    d = make_decoder(a)
    chars = d.feed(read_wav(a.wav), final=True)
    print(show(chars).strip() or "(no Morse found)")
    if chars:
        print(f"[tone {d.tone:.0f} Hz, average confidence "
              f"{np.mean([p for _, _, p in chars]):.0%}]", file=sys.stderr)


def cmd_gpu(a):
    print("PyTorch", torch.__version__, "using",
          torch.cuda.get_device_name(0) if DEV.type == "cuda" else "the CPU (no NVIDIA GPU available to PyTorch)")
    model = load_model(a.model)
    x = torch.zeros(4, 3000, dtype=torch.complex64) + torch.randn(4, 3000)
    for _ in range(12):
        t = time.time()
        with torch.no_grad():
            model(features(x.to(DEV))).cpu()
        ms = (time.time() - t) * 1000
    print(f"One reading takes {ms:.0f} ms; live decoding needs one every {Decoder.STEP * 1000:.0f} ms")


def cmd_study(a):
    lr = Learner(load_model(a.model), a.model, a.folder)
    for w in a.wav:
        d = Decoder(lr.model, a.tone, a.low, a.high, a.delay, lr)
        lr.next_t = lr.next_noise = 0.0
        d.feed(read_wav(w), final=True)
        print(f"{w}: {len(lr.clips) + len(lr.tests)} clear clips and {len(lr.noise)} noise clips so far")
    if len(lr.clips) < lr.NEED or not lr.tests:
        sys.exit("Not enough clear copy yet; it needs about 2 minutes of clearly readable Morse.")
    for _ in range(a.rounds):
        lr.practise()


def get_sounddevice():
    try:
        import sounddevice
        return sounddevice
    except (ImportError, OSError) as e:
        sys.exit(f"Live audio needs the sounddevice package ({e}).\n"
                 "Run: pip install sounddevice   (Linux also: sudo apt install libportaudio2)")


def cmd_devices(a):
    print(get_sounddevice().query_devices())


class Rig:
    """Receive-only radio control through Hamlib's rigctld. It sends only the
    frequency (F) and mode (M) commands and has no way to key the transmitter."""
    def __init__(self, address, ranges, step, dwell):
        host, _, port = address.partition(":")
        try:
            self.sock = socket.create_connection((host, int(port or 4532)), timeout=5)
        except OSError as e:
            sys.exit(f"Cannot reach rigctld at {address} ({e}). Start it first; see README.md.")
        self.freqs = []
        for part in ranges.split(","):
            lo, hi = (round(float(v) * 1e6) for v in part.split("-"))
            self.freqs += range(lo, hi + 1, step)
        if not self.freqs:
            sys.exit("--scan needs ranges in MHz, for example 7.000-7.050")
        self.dwell, self.i, self.since, self.heard = dwell, -1, 0.0, 0.0
        self.send("M CW 0", must=False)
        self.next(0.0)

    def send(self, cmd, must=True):
        self.sock.sendall((cmd + "\n").encode())
        reply = b""
        while not reply.endswith(b"\n"):
            got = self.sock.recv(256)
            if not got:
                raise OSError("rigctld closed the connection")
            reply += got
        if must and b"RPRT 0" not in reply:
            print(f"\n[radio refused '{cmd}': {reply.decode(errors='replace').strip()}]")

    def next(self, now):
        self.i = (self.i + 1) % len(self.freqs)
        self.send(f"F {self.freqs[self.i]}")
        self.since = self.heard = now

    def should_move(self, now, new, longest=180):
        """Stay while confident letters keep coming, for up to three minutes."""
        if sum(p >= 0.8 for c, _, p in new if c != " ") >= 1:
            self.heard = now
        return now - max(self.since, self.heard) > self.dwell or now - self.since > longest


def cmd_listen(a):
    sd = get_sounddevice()
    d, q = make_decoder(a), queue.Queue()
    learner = None
    if a.learn:
        learner = Learner(d.model, a.model, a.folder, lambda m: print(f"\n{m}", flush=True))
        learner.decoder, d.learner = d, learner
        threading.Thread(target=learner.run, daemon=True).start()
    if a.rig and not a.scan:
        sys.exit("--rig also needs --scan, for example --scan 7.000-7.050")
    rig, now, skip = None, 0.0, 0
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    fs = int(sd.query_devices(dev, "input")["default_samplerate"])
    g = math.gcd(fs, AUDIO_FS)
    log = open(a.log, "a", encoding="utf-8") if a.log else None
    if log:
        log.write(time.strftime("\n--- %Y-%m-%d %H:%M:%S ---\n"))
    name = sd.query_devices(dev, "input").get("name", "default input")
    print(f"Listening to {name} on {DEV}, about {a.delay + .5:.1f} seconds behind. Ctrl+C stops.\n")
    quiet = 0
    if a.rig:
        rig = Rig(a.rig, a.scan, a.scan_step, a.dwell)
    shown, col = None, 0
    try:
        with sd.InputStream(device=dev, samplerate=fs, channels=1, blocksize=fs // 4,
                            callback=lambda x, n, t, s: q.put(x[:, 0].copy())):
            while True:
                try:
                    x = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                quiet = quiet + 1 if np.abs(x).max() < 1e-4 else 0
                if quiet == 40:
                    print("\n[no sound is arriving: check the input, its level and microphone permission]")
                now += len(x) / fs
                if skip:                         # let the radio settle after tuning
                    skip -= 1
                    continue
                new = d.feed(sps.resample_poly(x, AUDIO_FS // g, fs // g))
                if rig and rig.should_move(now, new):
                    rig.next(now)
                    d.reset()
                    shown, skip = None, 2
                    while not q.empty():         # drop audio from the old frequency
                        now += len(q.get()) / fs
                    continue
                if not new:
                    continue
                if shown is None or abs(d.tone - shown) > 20:
                    where = f"{rig.freqs[rig.i] / 1e6:.4f} MHz, " if rig else ""
                    head = f"\n[{where}tone {d.tone:.0f} Hz] "
                    print(head, end="")
                    if log:
                        log.write(head)
                    shown, col = d.tone, 0
                s = show(new)
                print(s, end="", flush=True)
                col += len(s)
                if col > 70 and s.endswith(" "):
                    print(); col = 0
                if log:
                    log.write(s); log.flush()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if learner:
            learner.stop.set()
        if log:
            log.close()


def simulate_audio(text, snr, wpm=20, tone=650, seed=None, fade=0.0, sloppy=0.05, qrm=False):
    """Realistic audio clip at AUDIO_FS (made at audio rate, unlike training data)."""
    rng = np.random.default_rng(seed)
    iv, spans = key_text(rng, text, wpm, sloppy=sloppy)
    n = int((spans[-1][2] + 2.5) * AUDIO_FS)
    t = np.arange(n) / AUDIO_FS
    env = np.convolve(envelope(iv, -1.0, n, AUDIO_FS), np.hanning(42) / np.hanning(42).sum(), "same")
    env *= np.minimum(10 ** (fade * slow_noise(rng, n, AUDIO_FS, .4) / 20), 2)
    x = env * np.sin(2 * np.pi * tone * t)                      # key-down power 0.5
    if qrm:
        iv2, _ = key_text(rng, random_text(rng, 400), rng.uniform(15, 28))
        x += envelope(iv2, 3, n, AUDIO_FS) * np.sin(2 * np.pi * (tone + 80) * t)
    npow = 0.5 / 10 ** (snr / 10) * (AUDIO_FS / 2) / 2500
    x += rng.standard_normal(n) * math.sqrt(npow)
    return (x / np.abs(x).max() * 0.9).astype(np.float32)


def clean(text):
    return " ".join("".join(c if c in C2I else " " for c in text.upper()).split())


def cmd_simulate(a):
    text = clean(a.text)
    if not text:
        sys.exit("Nothing to send in that text.")
    x = simulate_audio(text, a.snr, a.wpm, a.tone or 650, a.seed, a.fade, qrm=a.qrm)
    wavfile.write(a.wav, AUDIO_FS, (x * 32767).astype(np.int16))
    print(f"Wrote {a.wav} ({len(x)/AUDIO_FS:.0f} s)")


def cmd_learn(a):
    """Fine-tune on a real clip, mixed with simulated ones so old skills are kept."""
    text = clean(a.text)
    x = read_wav(a.wav)
    dur = len(x) / AUDIO_FS
    if not text or not 2 <= dur <= 30:
        sys.exit(f"Give the exact text and a clip of 2 to 30 seconds (this one is {dur:.0f} s).")
    model = load_model(a.model)
    tone = a.tone
    if not tone:
        cands = find_tones(x, a.low, a.high)
        if not cands:
            sys.exit("Could not find a tone; give it with --tone.")
        with torch.no_grad():                    # which tone best matches the text?
            tone = min(cands, key=lambda f: ctc_loss(
                model, torch.from_numpy(to_baseband(x, f))[None], [text]).item())
    print(f"Learning from {dur:.0f} s at {tone:.0f} Hz")
    rng = np.random.default_rng()

    def clip(shift):
        return torch.from_numpy(to_baseband(x, tone + shift))[None]

    def measure():
        model.eval()
        with torch.no_grad():
            own = "".join(c[0] for c in ctc_chars(model(features(clip(0)))[0])).strip()
            return edit_distance(own, text) / len(text), ctc_loss(model, *held).item(), own
    held = sim_batch(np.random.default_rng(1), 64, -12, 0, 10)
    e0, s0, _ = measure()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for i in range(a.steps):
        model.train()
        loss = 0.3 * ctc_loss(model, clip(rng.uniform(-10, 10)), [text]) \
            + ctc_loss(model, *sim_batch(rng, 16, -15, 0))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 20 == 0:
            print(f"  step {i+1}/{a.steps}", flush=True)
    e1, s1, own = measure()
    print(f"Errors on your clip: {e0:.0%} -> {e1:.0%}   now reads: {own}")
    if s1 > s0 * 1.15:
        sys.exit("General performance got worse, so the change was NOT saved.")
    backup(a.model)
    save_model(model, a.model)
    print(f"Saved. The original model is kept as {a.model}.bak")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, tuning=False):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--model", default=DEFAULT_MODEL)
        if tuning:
            s.add_argument("--tone", type=float, help="fix the pitch in Hz instead of searching")
            s.add_argument("--low", type=float, default=300, help="search from this pitch")
            s.add_argument("--high", type=float, default=1200, help="search up to this pitch")
            s.add_argument("--delay", type=float, default=2.0, help="seconds of look-ahead; more is more accurate")
        return s
    add("devices", cmd_devices)
    add("gpu", cmd_gpu)
    s = add("study", cmd_study, True)
    s.add_argument("wav", nargs="+")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--folder", default=os.path.join(HERE, "heard"))
    s = add("listen", cmd_listen, True)
    s.add_argument("--device", help="input number or name from the devices command")
    s.add_argument("--learn", action="store_true", help="keep learning from what it hears")
    s.add_argument("--folder", default=os.path.join(HERE, "heard"), help="where learning clips are kept")
    s.add_argument("--rig", help="address of Hamlib rigctld, usually localhost:4532")
    s.add_argument("--scan", help="MHz ranges to search, such as 7.000-7.050,14.000-14.060")
    s.add_argument("--scan-step", type=int, default=700, help="Hz between stops")
    s.add_argument("--dwell", type=float, default=12, help="seconds without Morse before moving on")
    s.add_argument("--log", help="also append the text to this file")
    s = add("decode", cmd_decode, True)
    s.add_argument("wav")
    s = add("simulate", cmd_simulate, True)
    s.add_argument("text"); s.add_argument("wav")
    s.add_argument("--snr", type=float, default=-8)
    s.add_argument("--wpm", type=float, default=20)
    s.add_argument("--fade", type=float, default=0, help="fading depth in dB, try 4")
    s.add_argument("--qrm", action="store_true", help="add an equally strong station 80 Hz away")
    s.add_argument("--seed", type=int)
    s = add("learn", cmd_learn, True)
    s.add_argument("wav"); s.add_argument("text")
    s.add_argument("--steps", type=int, default=100)
    s = add("train", train)
    s.add_argument("--minutes", type=float, default=60)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--lr", type=float)
    s.add_argument("--batch", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--hidden", type=int, default=144, help="network size for a fresh model; try 256 on a GPU")
    s.add_argument("--seed", type=int)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
