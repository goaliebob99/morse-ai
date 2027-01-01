#!/usr/bin/env python3
"""
morse_ai.py - neural-network Morse (CW) decoder for weak signals.

  python morse_ai.py gpu                           check whether the NVIDIA GPU is in use
  python morse_ai.py devices                       list audio inputs
  python morse_ai.py levels                        find which input has the radio on it
  python morse_ai.py listen [--device N]           decode the microphone or radio input
  python morse_ai.py listen --collect --rig localhost:4532 --scan auto
                                                   tune up and down the ham bands, collecting signals
  python morse_ai.py contest --call K9SAT --n1mm   copy a contest alongside N1MM Logger+
  python morse_ai.py contests                      exchanges it understands: contests, POTA, clubs
  python morse_ai.py classify "CQ DE PA75HV"       why a word is taken for a callsign, a grid or neither
  python morse_ai.py listen --window               watch letters appear on a live waterfall
                                                   (works with contest too)
  python morse_ai.py eartest                       your ears against the decoder, scored
  python morse_ai.py bands                         show the built-in CW frequencies
  python morse_ai.py models                        versions of the network: list, test, use, roll back
  python morse_ai.py decode recording.wav          decode a WAV file
  python morse_ai.py simulate "CQ DE W1AW" t.wav --snr -10    make a test signal
  python morse_ai.py learn clip.wav "CQ DE W1AW"   teach it from your own clip
  python morse_ai.py train --minutes 60 --resume   more practice on simulated signals
  python morse_ai.py listen --master --window      listen, and train at full power while CW is being received
  python morse_ai.py master --hours 10             full power: big network, your radio's signals and
                                                   static, hardest conditions

The original audio is recorded in the archive folder while it listens. Nothing it copies is taken for the
truth, and the network in use only changes with the models command.

Output: UPPERCASE = confident, lowercase = best guess, treat with suspicion.
SNR figures are key-down signal power against noise in a 2500 Hz bandwidth.
"""
import argparse, base64, copy, csv, glob, ipaddress, json, math, os, queue, re, socket, sqlite3, sys, zlib, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as sps
from scipy.io import wavfile
try:
    from callsigns import RANK, SENSITIVITY, Classifier, Settings, Word, explain, headline, parse_call, parse_grid
except ImportError:
    sys.exit("callsigns.py is missing. Copy it into the same folder as morse_ai.py.")
try:
    import airtest
    import combine
    import sense
    from recorder import Archive, AudioInput, measure_snr, read_audio
    from registry import Registry
except ImportError as e:
    sys.exit(f"{e.name}.py is missing. Copy it into the same folder as morse_ai.py.")

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "0.20"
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
DITS = {c: sum(1 if e == "." else 3 for e in m) + len(m) - 1 for c, m in MORSE.items()}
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
        if r < 0.12:                             # contest reports, full and cut numbers
            num = f"{rng.integers(1, 3000):0{rng.integers(2, 5)}d}"
            if rng.random() < .3:
                num = num.replace("0", "T").replace("9", "N")
            w = "5NN " + num
        elif r < 0.30:
            w = WORDS[rng.integers(len(WORDS))]
        elif r < 0.50:
            w = pick(L, rng.integers(1, 3)) + pick(D, 1) + pick(L, rng.integers(1, 4))
        elif r < 0.85:
            w = pick(L, rng.integers(1, 7))
        else:
            w = pick(CHARS[1:], rng.integers(1, 6))
        out += w + " "
    return out


def key_text(rng, text, wpm, sloppy=0.0, weight=3.0, char_gap=3.0, word_gap=7.0, wander=0.0, bug=False):
    """Turn text into on/off times. Returns intervals (k,2) and per-character spans."""
    dit = 1.2 / wpm
    j = lambda u: max(0.35 * u, u * (1 + sloppy * rng.standard_normal())) * dit
    steady = lambda u: max(0.6 * u, u * (1 + .03 * rng.standard_normal())) * dit    # a bug makes its own dots
    t, iv, spans = 0.0, [], []
    for w, word in enumerate(text.split()):
        if wander:                               # speed changes from word to word
            dit = 1.2 / wpm * math.exp(wander * rng.standard_normal())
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
                    t += steady(1.0) if bug else j(1.0)
                d = steady(1.0) if bug and e == "." else j(1.0 if e == "." else weight)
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


def random_keying(rng, n, wpm=(9, 42), rough=0.0, wide=.12):
    """A random operator somewhere in the middle of sending. rough: chance of a poor fist."""
    wpm = rng.uniform(*wpm)
    dur = n / BB_FS
    text = random_text(rng, int(dur * wpm / 60 * 6.5) + 6)
    if rng.random() < rough:                     # straight key or bug, uneven speed and spacing
        iv, spans = key_text(rng, text, wpm, sloppy=rng.uniform(.12, .26), weight=rng.uniform(2.3, 4.5),
                             char_gap=rng.uniform(2.3, 5), word_gap=rng.uniform(5.5, 12),
                             wander=rng.uniform(0, .15), bug=rng.random() < .4)
    elif rng.random() < wide:                    # slow practice style: quick letters, wide gaps (W1AW)
        gap = rng.uniform(4.5, 13)
        iv, spans = key_text(rng, text, rng.uniform(13, 26), sloppy=rng.choice([0, .05, .1]), weight=rng.uniform(2.7, 3.4),
                             char_gap=gap, word_gap=gap * rng.uniform(2.1, 2.9))
    else:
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


# Chance of each difficulty in a practice signal: normal mix, and the harshest mix.
NORMAL = dict(empty=.1, fade=.5, fade_db=(1, 5), flutter=.2, tilt=.4, floor=.4, floor_db=(1, 4), crash=.45,
              crash_x=(1, 9), qrm=.5, qrm_hz=(38, 120), qrm_db=(-10, 8), agc=.3, wpm=(9, 42), rough=0,
              chirp=0, hum=0, narrow=0, junk=.6, wide=.12)
HARSH = dict(NORMAL, fade=.6, fade_db=(3, 10), flutter=.4, floor=.6, floor_db=(2, 7), crash=.6, crash_x=(3, 25),
             qrm=.7, qrm_hz=(26, 120), qrm_db=(-5, 20), agc=.5, wpm=(6, 50), rough=.5, chirp=.2, hum=.15, narrow=.5)
QUIET = {k: 0 if not isinstance(v, tuple) else v for k, v in NORMAL.items()}


def not_morse(rng, n):
    """Signals that share the band but carry no Morse: pulses, data tones, carriers being tuned past."""
    t = np.arange(n) / BB_FS
    kind = rng.integers(4)
    if kind == 0:                                # steady pulses
        x = ((t * rng.uniform(4, 28) + rng.random()) % 1 < rng.uniform(.25, .7)).astype(float)
        f = np.zeros(n) + rng.uniform(-12, 12)
    elif kind == 1:                              # two-tone data
        k = max(2, int(BB_FS / rng.uniform(20, 90)))
        x, f = np.ones(n), np.repeat(rng.integers(0, 2, n // k + 1), k)[:n] * rng.uniform(25, 170) - rng.uniform(0, 80)
    elif kind == 2:                              # a carrier sliding through
        x, f = np.ones(n), np.cumsum(np.cumsum(rng.standard_normal(n))) * 1e-3 * rng.uniform(.2, 3) + rng.uniform(-90, 90)
    else:                                        # a plain carrier, perhaps switched now and then
        x, f = (slow_noise(rng, n, BB_FS, .3) > rng.uniform(-2, .3)).astype(float), np.zeros(n) + rng.uniform(-12, 12)
    if rng.random() < .4:                        # only there part of the time
        a, b = sorted(rng.integers(n, size=2)); x = x * ((np.arange(n) >= a) & (np.arange(n) < b))
    return x * np.exp(2j * np.pi * np.cumsum(f) / BB_FS)


def synth(rng, n, snr_lo, snr_hi, p=NORMAL, static=None):
    """One simulated radio clip at baseband, with its true text."""
    t, junk = np.arange(n) / BB_FS, 0
    if rng.random() < p["empty"]:
        junk = not_morse(rng, n) if rng.random() < p["junk"] else 0
        env, lab = np.zeros(n), ""               # nobody there: must stay silent
    else:
        env, lab = random_keying(rng, n, p["wpm"], p["rough"], p["wide"])
    amp = np.ones(n)
    if rng.random() < p["fade"]:                 # QSB: fading
        amp = 10 ** (rng.uniform(*p["fade_db"]) * slow_noise(rng, n, BB_FS, rng.uniform(.1, 1)) / 20)
        amp = np.minimum(amp, 2)
    if rng.random() < p["flutter"]:              # flutter and selective fading (Rayleigh)
        rate = rng.uniform(.2, 6)
        z = slow_noise(rng, n, BB_FS, rate) + 1j * slow_noise(rng, n, BB_FS, rate)
        k = rng.uniform(.5, 4)                   # steady part against the scattered part
        amp = np.minimum(np.abs(math.sqrt(k / (k + 1)) + z / math.sqrt(2 * (k + 1))), 2)
    f = rng.uniform(-12, 12) + rng.uniform(0, 3) * slow_noise(rng, n, BB_FS, .15)
    if rng.random() < p["chirp"]:                # pitch slides at the start of each element
        f = f + rng.uniform(-35, 35) * (env - sps.lfilter([.15], [1, -.85], env))
    if rng.random() < p["hum"]:                  # raw, buzzing note
        amp = amp * (1 + rng.uniform(.2, .8) * np.sin(2 * np.pi * rng.uniform(45, 110) * t))
    x = env * amp * np.exp(2j * np.pi * np.cumsum(f) / BB_FS + 1j * rng.uniform(0, 6.28)) + junk
    snr = rng.uniform(snr_lo, snr_hi)
    npow = BB_FS / (2500 * 10 ** (snr / 10))
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(npow / 2)
    if static is not None and rng.random() < .5:     # real static recorded from this radio
        v = np.concatenate([static[i] for i in rng.integers(len(static), size=n // len(static[0]) + 2)])
        v = v[(a := rng.integers(len(v) - n)):a + n]
        if not lab:                              # "static" may hold CW too weak to be noticed. Scramble it, or it
            k = np.fft.fft(v)                    # would teach the network to ignore just such signals.
            v = np.fft.ifft(np.abs(k) * np.exp(2j * np.pi * rng.random(n)))
        noise = v * (rng.choice([1, -1]) * math.sqrt(npow / (np.mean(np.abs(v) ** 2) + 1e-12)))
        if rng.random() < .5:
            noise = noise.conj()                 # mirrored in pitch: twice the variety
    if rng.random() < p["tilt"]:                 # hiss that is not flat across the band
        fr = np.fft.fftfreq(n)
        db = rng.uniform(-6, 6) * fr * 2 + rng.uniform(0, 3) * np.cos(
            2 * np.pi * (fr * rng.uniform(.5, 3) + rng.random()))
        noise = np.fft.ifft(np.fft.fft(noise) * 10 ** (db / 20))
    if rng.random() < p["floor"]:                # noise floor rising and falling
        noise = noise * 10 ** (rng.uniform(*p["floor_db"]) * slow_noise(rng, n, BB_FS, rng.uniform(.1, 1.5)) / 20)
    if rng.random() < p["crash"]:                # QRN: static crashes and crackle
        for _ in range(rng.poisson(n / BB_FS * rng.uniform(.2, 3))):
            a = rng.integers(n); k = min(n - a, int(rng.uniform(1, 60)))
            noise[a:a + k] *= 1 + rng.uniform(*p["crash_x"]) * np.exp(-3 * np.arange(k) / k)
    x = x + noise
    for _ in range(rng.choice([1, 1, 2]) if rng.random() < p["qrm"] else 0):   # QRM: neighbouring stations
        off = rng.uniform(*p["qrm_hz"]) * rng.choice([-1, 1])
        lvl = 10 ** (rng.uniform(*p["qrm_db"]) / 20)
        e = np.ones(n) if rng.random() < .25 else random_keying(rng, n)[0]
        x = x + lvl * e * np.exp(2j * np.pi * off * t + 1j * rng.uniform(0, 6.28))
    if rng.random() < p["narrow"]:               # the radio's own CW filter, not always centred
        fr = np.fft.fftfreq(n, 1 / BB_FS)
        half, mid = rng.uniform(45, 130), rng.uniform(-25, 25)
        db = -np.clip((np.abs(fr - mid) - half) * rng.uniform(.5, 3), 0, rng.uniform(15, 50))
        x = np.fft.ifft(np.fft.fft(x) * 10 ** (db / 20))
    if rng.random() < p["agc"]:                  # receiver AGC pumping
        x = x * 10 ** (rng.uniform(1, 4) * slow_noise(rng, n, BB_FS, .5) / 20)
    return x.astype(np.complex64), lab


NAMES = ("TOM JACK DAVE BOB ERIC JIM SCOTT DAN BRUCE JEFF STAN TIM ALAN ED MARK MIKE JOHN BILL RICK STEVE RON KEN GARY LARRY "
         "CHAS ANDY FRED HANK JOE PAUL PETE PHIL RAY ROB SAM TED VIC WALT ART BUD CARL DON DOUG FRANK GEO HAL IRA JAY KARL LEE "
         "LOU MAX NEIL NICK OLE PAT RICH ROY SID TONY VAL WES YURI ANN BARB GENE GLEN GREG GUY HUGH IAN IVAN JAN").split()
PLACES = "AL AZ CA CO CT FL GA IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY OH OK ON OR PA QC RI SC SD TN TX UT VA VT WA WI WV WY".split()


def random_call(rng):
    """A made-up callsign with the shapes heard on the bands."""
    L, D = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
    pick = lambda s, k: "".join(s[i] for i in rng.integers(len(s), size=k))
    r = rng.random()
    if r < .6:                                   # United States: 1x2, 2x1, 1x3, 2x2, 2x3
        a, b = ((1, 2), (2, 1), (1, 3), (2, 2), (2, 3))[rng.choice(5, p=[.27, .2, .3, .15, .08])]
        c = pick("KNW", 1) if a == 1 else pick("KNWA", 1) + pick(L, 1)
        c += pick(D, 1) + pick(L, b)
    elif r < .72:
        c = pick("V", 1) + pick("EAO", 1) + pick(D, 1) + pick(L, rng.integers(2, 4))
    else:
        c = pick(L + "23456789", 1) + pick(L, 1) + pick(D, 1) + pick(L, rng.integers(1, 4))
    if rng.random() < .05:
        c += "/" + (pick(D, 1) + pick(L, 2) * (rng.random() < .5) if rng.random() < .6 else rng.choice(["P", "QRP", "M"]))
    return c


def cut_number(rng, t):
    return t.replace("0", "T").replace("9", "N") if rng.random() < .3 else t


def contest_over(rng, call, other):
    """One short transmission as sent in a contest. call: who is sending."""
    pick = lambda *q: q[rng.integers(len(q))]
    num = cut_number(rng, str(rng.integers(1, 3500)))
    test = pick("CWT", "CWT", "TEST", "SST", "MST", "POTA", "NA", "WW", "FD")
    r = rng.random()
    if r < .27:
        t = pick(f"CQ {test} {call}", f"CQ {test} {call} {call}", f"CQ {call} {call} {test}", f"{test} {call}", f"CQ {call} {call}",
                 f"CQ TEST {call} {call}", f"CQ {call}", f"CQ CQ DE {call} {call} K")
    elif r < .45:
        t = pick(f"TU {call}", f"TU {call} {test}", f"R TU {call}", f"TU EE", f"73 {call}", f"HNY {call}", f"TU {call} {call}")
    elif r < .62:
        t = pick(call, call, f"{call} {call}", f"DE {call}")
    elif r < .85:
        info = pick(f"{pick(*NAMES)} {num}", f"{pick(*NAMES)} {num}", f"{pick(*NAMES)} {pick(*PLACES)}", f"5NN {num}", f"5NN {pick(*PLACES)}",
                    f"5NN {int(rng.integers(1, 40)):02d}", f"{pick(*NAMES)} {random_call(rng)[:4]}")
        t = pick(info, info, f"{other} {info}", f"{other} {info}", f"TU {info}", f"R {info}", f"{info} {info}")
    elif r < .92:
        t = pick("AGN", "AGN?", "NR?", "NAME?", "?", "CALL?", "QRZ?", f"{other}?", "R", "TU", f"{num} {num}")
    else:
        t = random_text(rng, int(rng.integers(3, 16))).strip()
    return t


def contest_band(rng, n, lo, p):
    """Stations taking turns on one pitch, as on a run frequency: each at its own speed and strength, slightly off the
    other's pitch, answering within moments. -> signal with 1.0 as the strength at 0 dB, and all that can be read of it."""
    dur, t = n / BB_FS, -rng.uniform(0, 5) if rng.random() < .75 else rng.uniform(0, 3)
    x, lab, time = np.zeros(n, complex), [], np.arange(n) / BB_FS
    run = rng.uniform(lo, 24) if rng.random() < p["strong"] else rng.uniform(lo, lo + 12)
    def station(snr):
        wpm = float(np.clip(rng.normal(34, 5), 18, 48)) if rng.random() < .85 else rng.uniform(13, 30)
        return dict(call=random_call(rng), snr=snr, wpm=wpm, off=rng.normal(0, 6), rough=rng.random() < p["rough"],
                    word=rng.uniform(5, 8), gap=rng.uniform(2.7, 3.6), weight=rng.uniform(2.7, 3.4), rate=rng.uniform(.2, 5),
                    k=rng.uniform(.8, 12), fade=rng.random() < p["fade"], quick=rng.uniform(1, 1.3) if rng.random() < .25 else 1)
    host, guest, turn = station(run), None, rng.integers(2)
    while t < dur:
        if guest is None or rng.random() < .25:
            guest = station(float(np.clip(run + rng.normal(0, 11), lo, 28)))
        who, other = (host, guest) if turn == 0 else (guest, host)
        turn = 1 - turn if rng.random() < .8 else turn
        text = contest_over(rng, who["call"], other["call"])
        iv, spans = key_text(rng, text, who["wpm"] * (who["quick"] if any(c.isdigit() for c in text) else 1),
                             sloppy=rng.uniform(.1, .2) if who["rough"] else rng.choice([0, 0, .03]), weight=who["weight"],
                             char_gap=who["gap"], word_gap=who["word"], bug=who["rough"] and rng.random() < .5)
        end = t + iv[-1][1]
        if end > 0:
            amp = np.full(n, 10 ** (who["snr"] / 20))
            if who["fade"]:                      # quick, deep dips inside a word
                z = slow_noise(rng, n, BB_FS, who["rate"]) + 1j * slow_noise(rng, n, BB_FS, who["rate"])
                amp = amp * np.minimum(np.abs(math.sqrt(who["k"] / (who["k"] + 1)) + z / math.sqrt(2 * (who["k"] + 1))), 2)
            x += envelope(iv, -t, n, BB_FS) * amp * np.exp(2j * np.pi * who["off"] * time + 1j * rng.uniform(0, 6.28))
            lab.append("".join(c for c, a, b in spans if t + a >= -.02 and t + b <= dur + .02).strip())
        t = end + (rng.uniform(.12, .8) if rng.random() < .75 else rng.uniform(.8, 4))
    return x, " ".join(" ".join(lab).split())


BAND = dict(strong=.65, fade=.4, rough=.06, near=.55, near_hz=(24, 110), near_db=(-22, 8), agc=.6, tilt=.4, crash=.15, floor=.3, narrow=.6)


def band_clip(rng, n, lo, p=BAND, static=None):
    """A practice clip modelled on recordings of contests from the station this was written for (December 2026)."""
    x, lab = contest_band(rng, n, lo, p)
    t = np.arange(n) / BB_FS
    x = x * np.exp(2j * np.pi * rng.uniform(-9, 9) * t)
    for _ in range(rng.choice([1, 1, 2]) if rng.random() < p["near"] else 0):      # another frequency in use close by
        y, _ = contest_band(rng, n, lo, p)
        loud = lambda v: np.sqrt(np.mean(np.sort(np.abs(v) ** 2)[-n // 5:]) + 1e-12)
        y = y * (loud(x) / loud(y)) * 10 ** (rng.uniform(*p["near_db"]) / 20)
        x = x + y * np.exp(2j * np.pi * rng.uniform(*p["near_hz"]) * rng.choice([-1, 1]) * t)
    npow = BB_FS / 2500
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(npow / 2)
    if static is not None and lab and rng.random() < .5:
        v = np.concatenate([static[i] for i in rng.integers(len(static), size=n // len(static[0]) + 2)])
        v = v[(a := rng.integers(len(v) - n)):a + n]
        noise = v * math.sqrt(npow / (np.mean(np.abs(v) ** 2) + 1e-12))
    if rng.random() < p["floor"]:
        noise = noise * 10 ** (rng.uniform(1, 3) * slow_noise(rng, n, BB_FS, rng.uniform(.1, 1)) / 20)
    if rng.random() < p["crash"]:
        for _ in range(rng.poisson(n / BB_FS * rng.uniform(.2, 2))):
            a = rng.integers(n); k = min(n - a, int(rng.uniform(1, 60)))
            noise[a:a + k] *= 1 + rng.uniform(1, 9) * np.exp(-3 * np.arange(k) / k)
    x = x + noise
    if rng.random() < p["narrow"]:               # the receive filter: a steep edge on one side
        fr = np.fft.fftfreq(n, 1 / BB_FS) * rng.choice([-1, 1])
        x = np.fft.ifft(np.fft.fft(x) * 10 ** (-np.clip((fr - rng.uniform(20, 120)) * rng.uniform(.3, 1.2), 0, 45) / 20))
    if rng.random() < p["agc"]:                  # slow AGC: the noise sinks under a loud station and climbs back after it
        e, g, fall = np.abs(x), np.empty(n), math.exp(-1 / (BB_FS * rng.uniform(.3, 3)))
        rest = 10 ** (rng.uniform(-5, 10) / 20)  # below this strength the gain stays put
        held = rest
        for i, v in enumerate(np.maximum(e, rest).tolist()):
            held = v if v > held else rest + (held - rest) * fall
            g[i] = held
        x = x / g ** rng.uniform(.5, 1)
    return x.astype(np.complex64), lab


def practice(rng, n, lo, harsh, static=None):
    """One practice clip for the master command: half contests as recorded, half single stations in every difficulty."""
    r = rng.random()
    if r < .06:                                  # nobody there: silence has to be practised as well
        return synth(rng, n, lo, lo + 24, dict(HARSH, empty=1, qrm=0), static)
    if r < .53:
        return band_clip(rng, n, max(lo, -14), BAND, static)
    if rng.random() < .4:                        # strong ones too, or the easy letters are forgotten
        return synth(rng, n, lo + 8, lo + 36, HARSH if rng.random() < harsh else NORMAL, static)
    return synth(rng, n, lo, lo + (12 if lo <= -14 else 14), HARSH if rng.random() < harsh else NORMAL, static)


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
    def __init__(self, hidden=144, layers=2):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, (5, 5), stride=(1, 2), padding=(2, 2))
        self.c2 = nn.Conv2d(16, 24, (5, 3), stride=(STRIDE, 2), padding=(2, 1))
        self.proj = nn.Linear(24 * 7, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, len(CHARS) + 1)

    def forward(self, feats):
        h = F.relu(self.c2(F.relu(self.c1(feats[:, None]))))
        h = h.permute(0, 2, 1, 3).flatten(2)
        self.rnn.flatten_parameters()            # keep the weights in one block on the GPU
        h, _ = self.rnn(F.relu(self.norm(self.proj(h))))
        return self.out(h).log_softmax(-1)


def net_like(sd):
    """An empty network of the size these saved weights need."""
    return MorseNet(sd["norm.weight"].shape[0], sum(bool(re.fullmatch(r"rnn\.weight_ih_l\d+", k)) for k in sd))


def load_model(path):
    if not os.path.exists(path):
        sys.exit(f"Model file not found: {path}\nKeep morse_model.pt beside this program, "
                 "or make one with:  python morse_ai.py train")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = net_like(sd)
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


LOSS_DEV = DEV           # tune_gpu may find the loss runs faster on the processor


def ctc_loss(model, x, labels):
    lp = model(features(x.to(DEV, non_blocking=True))).to(LOSS_DEV)
    lens = torch.tensor([len(l) for l in labels])
    tgt = torch.tensor([C2I[c] for l in labels for c in l], dtype=torch.long, device=LOSS_DEV)
    il = torch.full((len(labels),), lp.shape[1], dtype=torch.long)
    loss = F.ctc_loss(lp.transpose(0, 1), tgt, il, lens, reduction="none", zero_infinity=True)
    return (loss / (lens.to(LOSS_DEV) + 4)).mean()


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


class HarshData(torch.utils.data.IterableDataset):
    """Practice for the master command: level[0] is the weakest signal, level[1] the harsh share."""
    def __init__(self, size, level, seed, folder):
        self.size, self.level, self.seed, self.folder = size, level, seed, folder

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        ear, checked = Learner(None, "", self.folder, newest=1500), time.time()
        ear.clips, ear.tests = [], []            # helpers only need the static
        while True:
            if time.time() - checked > 900:      # pick up what the radio has heard since
                ear.refresh()
                ear.clips, ear.tests, checked = [], [], time.time()
            static = ear.noise if len(ear.noise) >= 5 else None
            lo, share = float(self.level[0]), float(self.level[1])
            n = int(rng.uniform(5, 13) * BB_FS)
            xs, ls = zip(*[practice(rng, n, lo, share, static) for _ in range(self.size)])
            yield torch.from_numpy(np.stack(xs)), ls


EXAM = [  # name, SNR range, conditions
    ("Clean copy, 0 dB", 0, 0, {}),
    ("Weak, -8 dB", -8, -8, {}),
    ("Very weak, -10 dB", -10, -10, {}),
    ("Buried, -12 dB", -12, -12, {}),
    ("Static crashes, -6 dB", -6, -6, dict(crash=1, crash_x=(3, 20), floor=1, floor_db=(2, 6))),
    ("Deep fading, -4 dB", -4, -4, dict(fade=1, fade_db=(3, 8), flutter=.5)),
    ("Crowded band, -4 dB", -4, -4, dict(qrm=1, qrm_hz=(30, 120), qrm_db=(0, 18))),
    ("Rough hand sending, -4 dB", -4, -4, dict(rough=1)),
    ("Fast, 38 to 50 WPM, -4 dB", -4, -4, dict(wpm=(38, 50))),
    ("Slow, 6 to 10 WPM, -8 dB", -8, -8, dict(wpm=(6, 10))),
    ("Wide letter spacing, 0 dB", 0, 0, dict(wide=1)),
    ("Everything at once, -6 dB", -6, -6, HARSH),
]


# Modelled on the contests recorded at the station, where the exam above had stopped telling networks apart.
BAND_EXAM = [("Contest, strong", 4, dict(near=0, strong=1)), ("Contest, close neighbours", -4, dict(near=1, strong=1, near_db=(-10, 8))),
             ("Contest, quick deep fading", -2, dict(fade=1, strong=1)), ("Contest, weak", -13, dict(strong=0)), ("Contest, everything", -10, {})]


def read_batch(m, x):
    with torch.no_grad():
        return [ctc_chars(l) for l in m(features(torch.as_tensor(x).to(DEV))).cpu()]


class Exam:
    """The same fixed questions every time, never used for practice."""
    def __init__(self, learner, count=64):
        self.parts = []
        for i, (name, lo, hi, p) in enumerate(EXAM):
            rng = np.random.default_rng([2026, i])
            got = [synth(rng, 12 * BB_FS, lo, hi, dict(QUIET, **{**p, "empty": 0})) for _ in range(count)]
            self.parts.append((name, torch.from_numpy(np.stack([g[0] for g in got])), [g[1] for g in got]))
        self.old = len(self.parts)
        for i, (name, lo, p) in enumerate(BAND_EXAM):
            rng = np.random.default_rng([2027, i])
            got = [band_clip(rng, 12 * BB_FS, lo, dict(BAND, **p)) for _ in range(count)]
            self.parts.append((name, torch.from_numpy(np.stack([g[0] for g in got])), [g[1] for g in got]))
        self.count, self.fixed = count, len(self.parts)
        self.air = airtest.AirExam() if os.path.exists(airtest.FILE) else None
        self.radio(learner)
        rng = np.random.default_rng(77)
        self.empty = torch.from_numpy(np.stack([synth(rng, 12 * BB_FS, -10, 5, dict(HARSH, empty=1, qrm=0, junk=.5))[0]
                                                for _ in range(count)]))

    def radio(self, learner):
        """Questions from real signals off your radio that were kept out of practice."""
        self.parts = self.parts[:self.fixed]
        if len(learner.tests) >= 2:
            x, l = learner._batch(np.random.default_rng(5), learner.tests, learner.noise, self.count)
            self.parts.append((f"VERIFIED CLIPS, weakened ({len(learner.tests)})", x, l))

    def read(self, m, x):
        out = []
        for part in x.split(16):
            with torch.no_grad():
                out += ["".join(c[0] for c in ctc_chars(l)).strip() for l in m(features(part.to(DEV))).cpu()]
        return out

    def sit(self, m):
        """Share right for each part, then false letters a minute on empty static."""

        m.eval()
        res = []
        for _, x, labels in self.parts:
            wrong = sum(min(len(l), edit_distance(g, l)) for g, l in zip(self.read(m, x), labels))
            res.append(1 - wrong / max(1, sum(map(len, labels))))
        false = sum(len(g.replace(" ", "")) for g in self.read(m, self.empty)) / (len(self.empty) * .2)
        return res, false

    def score(self, result):
        made_up, real = result[0][:self.fixed], result[0][self.fixed:]
        return float(np.mean([np.mean(made_up[:self.old]), np.mean(made_up[self.old:])] + real)) - .02 * result[1]

    def on_air(self, m):
        """Real contest recordings with known text. Decides nothing by itself, but a network that slips here is not saved."""
        if not self.air:
            return None
        m.eval()
        return self.air.summary(self.air.errors(lambda x: read_batch(m, x)))

    def card(self, now, new, air=None, air_new=None):
        print(f"\n    {'EXAM (share of letters right)':34}{'best yet':>8}{'new':>8}")
        for (name, _, _), a, b in zip(self.parts, now[0], new[0]):
            print(f"    {name:34}{a:8.1%}{b:8.1%}" + ("   better" if b > a + .01 else "   worse" if b < a - .01 else ""))
        print(f"    {'False letters a minute, no Morse':34}{now[1]:8.1f}{new[1]:8.1f}")
        print(f"    {'OVERALL':34}{self.score(now):8.1%}{self.score(new):8.1%}")
        if air:
            for k, name in (("all", "REAL CONTESTS, all"), ("clear", "  clear signals"), ("hard", "  weak or crowded"),
                            ("perfect", "  pieces without a mistake")):
                print(f"    {name:34}{air[k]:8.1%}{air_new[k]:8.1%}")
        print(flush=True)


def tune_gpu(model, size):
    """Try several ways of splitting the work and keep the fastest for this card. Windows lets a
    program overflow graphics memory into ordinary memory, which works but is many times slower."""
    global LOSS_DEV
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(max(.2, min(.95, .92 * free / total)))
    print(f"Testing the graphics card: {free / 1e9:.1f} of {total / 1e9:.1f} GB free", flush=True)
    x, labels = sim_batch(np.random.default_rng(3), size, -8, 0, 13)
    best = (0.0, size, DEV)

    def speed(part, where):
        global LOSS_DEV
        LOSS_DEV = where
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        done, t = 0, 0.0
        for i in range(4):                       # the first one only warms up
            torch.cuda.synchronize()
            t0 = time.time()
            model.zero_grad()
            ctc_loss(model, x[:part], labels[:part]).backward()
            torch.cuda.synchronize()
            if i:
                done, t = done + part, t + time.time() - t0
            if i and t > 8:
                break
        return done / t, torch.cuda.max_memory_allocated() / 1e9
    model.train()
    part, worse = size, 0
    while part >= 8 and worse < 2:
        try:
            v, gb = speed(part, DEV)
            print(f"  {part:4d} at a time: {v:6.0f} signals/s, {gb:.1f} GB", flush=True)
            worse = 0 if v > best[0] else worse + 1
            best = max(best, (v, part, DEV), key=lambda b: b[0])
        except torch.cuda.OutOfMemoryError:
            print(f"  {part:4d} at a time: does not fit", flush=True)
        part //= 2
    cpu = torch.device("cpu")
    try:
        v, gb = speed(best[1], cpu)
        print(f"  {best[1]:4d} at a time, scoring on the processor: {v:6.0f} signals/s", flush=True)
        if v > 1.1 * best[0]:
            best = (v, best[1], cpu)
    except torch.cuda.OutOfMemoryError:
        pass
    LOSS_DEV = best[2]
    model.zero_grad()
    torch.cuda.empty_cache()
    print(f"Using {best[1]} at a time: {best[0]:.0f} signals/s."
          + ("  That is slow for this card: please report these lines." if best[0] < 150 else ""), flush=True)
    return math.ceil(size / best[1])


def stay_awake(on):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def cmd_master(a):
    if not (a.follow and os.name == "nt"):
        return master(a)
    try:                                         # in its own window: keep the last message readable
        master(a)
    except BaseException:
        import traceback
        traceback.print_exc()
    input("Press Enter to close this window.")


def master(a):
    """Long, full-power training. Installs the result only if it passes the exam better."""
    gpu = DEV.type == "cuda"
    if gpu:
        torch.set_float32_matmul_precision("high")
    reg = Registry(a.model)
    start = reg.adopt()["id"]
    if a.start:                                  # carry on from any network on file
        try:
            begin = reg.file(reg.find(a.start))
        except ValueError as e:
            sys.exit(str(e))
        a.improve = True
    current = load_model(begin if a.start else a.model)
    learner = Learner(current, a.model, a.folder, pseudo=a.pseudo)
    trusted = sum(learner.kinds.get(k, 0) for k in Learner.TRUSTED)
    print(f"Clips in {a.folder}: {', '.join(f'{v} {k}' for k, v in sorted(learner.kinds.items())) or 'none'}. "
          + ("EXPERIMENT: also training on the program's own copy." if a.pseudo else
             f"Training on simulated signals, your radio's static and {trusted} verified clips."))
    folder = os.path.dirname(os.path.abspath(a.model))
    ck_path = os.path.join(folder, f"master_progress_{a.start}.pt" if a.start else "master_progress.pt")
    print("Writing the exam...", flush=True)
    exam = Exam(learner, a.questions)
    now, air = exam.sit(current), exam.on_air(current)
    if a.start:
        print(f"Starting from {a.start}: exam {exam.score(now):.1%}" + (f", real contests {air['all']:.1%}" if air else ""))
    ck = None
    if os.path.exists(ck_path) and not a.fresh:
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model = net_like(ck["model"])
        model.load_state_dict(ck["model"])
        print(f"Carrying on from {ck['spent'] / 3600:.1f} hours of earlier master training (--fresh starts over)")
    elif a.improve:
        model = copy.deepcopy(current)
    else:
        model = MorseNet(a.hidden, a.layers)
    model.to(DEV)
    average = copy.deepcopy(model)               # smoothed copy: steadier than the raw one
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    spent, step, ramp = 0.0, 0, .15 * a.hours * 3600
    if ck:
        average.load_state_dict(ck["average"]); opt.load_state_dict(ck["opt"])
        spent, step, ramp = ck["spent"], ck["step"], ck["ramp"]
        ck = None
    total = spent + a.hours * 3600
    roomy = gpu and torch.cuda.get_device_properties(0).total_memory > 10e9
    size = a.batch or (256 if roomy else 160 if gpu else 32)
    cores = os.cpu_count() or 2
    workers = a.workers if a.workers is not None else (max(1, min(cores - 1, 4)) if gpu else 0)
    level = torch.zeros(2).share_memory_()
    seed = int(time.time())
    while True:
        try:
            data = iter(torch.utils.data.DataLoader(HarshData(size, level, seed, a.folder), batch_size=None, num_workers=workers,
                                                    pin_memory=gpu, prefetch_factor=4 if workers else None))
            break
        except (OSError, RuntimeError):          # not enough memory for that many helpers
            if workers <= 1:
                raise
            workers //= 2
    params = sum(p.numel() for p in model.parameters())
    print(f"Training a {params / 1e6:.1f} million parameter network on "
          f"{torch.cuda.get_device_name(0) if gpu else 'the CPU'}, {size} signals at a time, {workers} CPU helpers, "
          f"{len(learner.clips)} real clips.\nCtrl+C stops early and keeps your progress.", flush=True)
    split = tune_gpu(model, size) if gpu else 1
    t = time.time()
    print("Starting the helpers...", flush=True)
    ready = next(data)
    print(f"Ready after {time.time() - t:.0f} s. A progress line follows every 30 seconds.", flush=True)
    rng = np.random.default_rng()
    pieces, avg, waited, began, last, first = split, None, 0.0, time.time(), time.time(), step
    said, said_step, said_wait = time.time(), step, 0.0
    peak, looked, reread, known = a.lr or (4e-4 if a.start else 6e-4 if a.improve else 1e-3), 0.0, time.time(), len(learner.names)
    stay_awake(True)

    def save():
        cpu = lambda d: {k: v.cpu() for k, v in d.items()}
        torch.save(dict(model=cpu(model.state_dict()), average=cpu(average.state_dict()), opt=opt.state_dict(),
                        spent=spent + time.time() - began, step=step, ramp=ramp), ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)

    def radio_state():
        """Seconds since the listener last heard CW, or None once it has been stopped."""
        try:
            with open(os.path.join(a.folder, "last_cw.txt")) as f:
                text = f.read().strip()
            return None if text == "stop" else time.time() - float(text or 0)
        except (OSError, ValueError):
            return radio_state.last              # caught mid-write
    radio_state.last = 0.0

    def wait_for_cw():
        """Stop everything while the band is empty. Returns False when listening has ended."""
        nonlocal began, last, said
        idle = radio_state()
        if idle is None:
            return False
        if idle < Learner.IDLE:
            return True
        paused = time.time()
        print(f"[{time.strftime('%H:%M:%S')} no CW for a minute: training paused]", flush=True)
        if step > first:
            save()
        while (idle := radio_state()) is not None and idle >= Learner.IDLE:
            time.sleep(1)
        gap = time.time() - paused
        began, last, said = began + gap, last + gap, said + gap    # paused time does not count
        if idle is not None:
            print(f"[{time.strftime('%H:%M:%S')} CW heard: training resumed after {gap / 60:.1f} min]", flush=True)
        return idle is not None

    def check():
        """Exam time: save progress, take in new real signals, install if better."""
        nonlocal now, current, air, known
        learner.refresh()
        before = len(learner.tests)
        fresh, known = len(learner.names) - known, len(learner.names)
        if fresh:
            print(f"[{fresh} new clips from your radio: {len(learner.clips) + len(learner.tests)} usable for training, "
                  f"{len(learner.noise)} stretches of static]")
        if len(learner.tests) != before:
            exam.radio(learner)
            now = exam.sit(current)
        res, air_new = exam.sit(average), exam.on_air(average)
        exam.card(now, res, air, air_new)
        save()
        worst = min(b - a_ for a_, b in zip(now[0], res[0]))
        if exam.score(res) <= exam.score(now) + .003 or worst < -.04 or (air and air_new["all"] < air["all"] - .004):
            return False
        got = candidate(average, a.model, "master training", dict(hidden=a.hidden, layers=a.layers, steps=step, hours=round(
            (spent + time.time() - began) / 3600, 2), batch=size, improve=a.improve, start=a.start), dict(kinds=learner.kinds, pseudo_labels=a.pseudo))
        print(f"SAVED a promising network as {got['id']}: training exam {exam.score(now):.1%} -> {exam.score(res):.1%}"
              + (f", real contests {air['all']:.1%} -> {air_new['all']:.1%}" if air else "") + ".\n"
              f"The network in use ({start}) was not changed. To test it properly:  python morse_ai.py models test {got['id']}\n", flush=True)
        current = copy.deepcopy(average).eval()
        now, air = res, air_new
        return True

    try:
        while (el := spent + time.time() - began) < total:
            if a.follow and time.time() - looked > 1:
                looked = time.time()
                if not wait_for_cw():
                    print("Listening has stopped, so training stops too.")
                    break
                continue
            if time.time() - reread > 60:        # what the radio has heard in the last minute
                learner.refresh()
                reread = time.time()
            q = el / total
            grown = 1 if a.improve else min(1, el / ramp)
            level[0] = 4 - 20 * grown            # loud first, then deeper into the noise
            level[1] = .5 * max(0, 2 * grown - 1)
            lr = peak * min(1, (step - first + 1) / 500) * (.5 + .5 * math.cos(math.pi * q)) + 1e-6
            for g in opt.param_groups:
                g["lr"] = lr
            t = time.time()
            x, labels = ready or next(data)
            ready = None
            waited += time.time() - t
            model.train()
            try:
                opt.zero_grad()
                k = math.ceil(len(labels) / pieces)
                loss = 0.0
                for i in range(0, len(labels), k):
                    part = ctc_loss(model, x[i:i + k], labels[i:i + k]) * len(labels[i:i + k]) / len(labels)
                    part.backward()
                    loss += part.item()
                if len(learner.clips) >= Learner.NEED and grown > .4:
                    # Real signals off your radio, in every step. The more there are, the more they count.
                    real = ctc_loss(model, *learner._batch(rng, learner.clips, learner.noise, max(8, min(k, len(labels) // 4))))
                    (min(1.0, .2 + len(learner.clips) / 300) * real).backward()
            except torch.cuda.OutOfMemoryError:  # work through each batch in smaller pieces
                opt.zero_grad()
                torch.cuda.empty_cache()
                pieces *= 2
                if pieces > len(labels):
                    raise
                print(f"[graphics memory full: now working in {pieces} pieces]", flush=True)
                continue
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(loss) or not torch.isfinite(norm):
                continue
            opt.step()
            step += 1
            keep = min(.999, (step - first + 1) / (step - first + 20))
            with torch.no_grad():
                for p, m in zip(average.parameters(), model.parameters()):
                    p.lerp_(m, 1 - keep)
            avg = loss if avg is None else .98 * avg + .02 * loss
            if time.time() - said > 30:
                gap = time.time() - said
                print(f"{el / 3600:6.2f} h  step {step:7d}  {(step - said_step) * size / gap:5.0f} signals/s  "
                      f"weakest {level[0]:5.1f} dB  loss {avg:.3f}  {(total - el) / 3600:.1f} h left  "
                      f"(waiting for practice signals {(waited - said_wait) / gap:.0%})", flush=True)
                said, said_step, said_wait = time.time(), step, waited
            if time.time() - last > a.every * 60:
                check()
                last = said = time.time()
                said_step, said_wait = step, waited
    except KeyboardInterrupt:
        print("\nStopping early...")
    finally:
        stay_awake(False)
    if not check():
        print("No better network since the last one saved. Run the same command again to carry on from here.")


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
            save_model(model, a.model + ".training"); last_save = time.time()
    save_model(model, a.model + ".training")
    if not os.path.exists(a.model):              # the very first network
        os.replace(a.model + ".training", a.model)
        return print("saved", a.model)
    print("Saved as", candidate(model, a.model, "train command", dict(minutes=a.minutes, hidden=a.hidden, resume=a.resume, seed=seed))["id"],
          "for testing. The network in use was not changed.")


# --------------------------------------------------------------- audio decoding
_lp = sps.firwin(513, 115, fs=AUDIO_FS)


def to_baseband(audio, f0):
    t = np.arange(len(audio)) / AUDIO_FS
    y = sps.oaconvolve(audio * np.exp(-2j * np.pi * f0 * t), _lp, mode="same")
    return y[DECIM // 2::DECIM].astype(np.complex64)


def find_tones(audio, lo, hi, count=4, above=1.5, band=None):
    """Likely signal frequencies: narrow peaks standing above the local noise floor."""
    f, p = sps.welch(audio, AUDIO_FS, nperseg=2048, nfft=4096)
    floor = sps.medfilt(p, 201) + 1e-20
    r = np.where((f >= lo) & (f <= hi), p / floor, 0)
    if band is not None:
        r = np.where(band.inside(f, p, lo, hi), r, 0)
    found = []
    for _ in range(count):
        k = int(r.argmax())
        if r[k] < above:
            break
        found.append(float(f[k]))
        r[np.abs(f - f[k]) < 25] = 0
    return found


class PassBand:
    """Learns which pitches the radio's receive filter lets through. Outside it there is no hiss, so
    anything found there was made in the audio path: doubles of a strong signal at twice its pitch,
    or buzz at the difference between two signals."""
    def __init__(self):
        self.shape = None

    def inside(self, f, p, lo, hi):
        level = 10 * np.log10(sps.medfilt(p, 61) + 1e-20)
        self.shape = level if self.shape is None else .97 * self.shape + .03 * level
        want = (f >= lo) & (f <= hi)
        ok = want & (self.shape > np.percentile(self.shape[want], 85) - 15)
        return ok if ok.sum() * (f[1] - f[0]) >= 80 else want


def readable(chars, strict=False, known=False):
    """Is there Morse in this window? On noise the network gives almost no letters at all, so two letters
    with a fair chance between them are enough. strict: the rule used before version 15, which wants the
    average letter to be more likely right than wrong, and so discards weak signals whole."""
    p = [c[2] for c in chars if c[0] != " "]
    if strict:
        return sum(2 * q - 1 for q in p) >= 1.0
    return len(p) >= 2 and sum(p) >= (.6 if known else .9)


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
        self.strict = False      # True: leave out copy the network itself doubts, as before version 15
        self.ahead = []          # newest letters, still guesses: (char, time, confidence, pitch)

    def now(self):
        return self.t0 + len(self.buf) / AUDIO_FS

    def reset(self):
        """Forget the current station, for example after retuning."""
        self.t0 += len(self.buf) / AUDIO_FS
        self.done, self.last, self.last_t = self.t0, " ", self.t0
        self.buf, self.tone, self.ahead = np.zeros(0, np.float32), self.fixed, []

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
        since, self.done, self.ahead = self.done, until, []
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
            elif not readable(res[best], self.strict):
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
            # A word space only shows once the next letter starts, so it may come late.
            if t >= until or t <= self.last_t or (t < since - 0.15 and c != " "):
                continue
            if c == self.last and (c == " " or t - self.last_t < 0.12):
                continue
            out.append((c, t, p))
            self.last, self.last_t = c, t
        self.ahead = [(c, a + t, p, self.tone) for c, t, p in res[best]
                      if a + t >= until and not (c == self.last and a + t - self.last_t < .12)]
        return out


def has_dashes(chars):
    """Real Morse mixes dots and dashes. Pulses and crackle read as nothing but E, I, S, H and 5."""
    return sum(c[0] in "TMOANDUGKRWBCFJLPQVXYZ0123467891/?.,=" for c in chars) >= 2


def tonal(x):
    """Does this baseband clip hold any steady pitch, however weak?"""
    p = np.mean(np.abs(np.fft.fft(x[:len(x) // 256 * 256].reshape(-1, 256) * np.hanning(256), axis=1)) ** 2, axis=0)
    p = np.concatenate([p[-95:], p[:96]])        # inside +/-93 Hz
    return p.max() > 3.0 * np.median(p)


def whole_words(chars, seconds):
    """The part of a window that holds only complete words: (text, start, end), or None. The window
    usually cuts a letter at each end, and the network reads the stump as some other letter."""
    gaps = [t for c, t, _ in chars if c == " "]
    real = [t for c, t, _ in chars if c != " "]
    a = 0.0 if real and real[0] > 2.0 else gaps[0] if gaps else None
    b = seconds if real and real[-1] < seconds - 2.0 else gaps[-1] if gaps else None
    if a is None or b is None or b - a < 2:
        return None
    text = " ".join("".join(c for c, t, _ in chars if a <= t <= b).split())
    return (text, a, b) if len(text.replace(" ", "")) >= 6 else None


def candidate(model, path, origin, config=None, data=None):
    """Put a newly trained network in the registry. The one that decodes is left alone."""
    reg = Registry(path)
    parent = reg.current()["id"] if os.path.exists(path) else None
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), "candidate.tmp")
    save_model(model, tmp)
    try:
        return reg.add(tmp, origin, parent, dict(config or {}, program=VERSION), data)
    finally:
        os.remove(tmp)


class Learner:
    """The practice clips. Each carries a kind that says how far its text can be trusted:

      operator, verified, controlled   somebody or something other than this program says what was sent
      pseudo                           this program's own clear copy, whole words only
      unverified                       this program's own copy from before version 15, never checked
      rejected                         known to be wrong
      noise                            nothing was heard

    Training uses the first line. The program's own copy is never taken for the truth: it is used only
    when an experiment asks for it (pseudo=True), and never in an exam."""
    TRUSTED = {"operator", "verified", "controlled"}
    NEED, KEEP_MAX, NOISE_MAX = 8, 9000, 1000
    FILES, SAME = 10000, 25     # most clip files kept on disk (about 250 MB), and most with the same text
    IDLE = 60           # seconds without CW before all training stops

    def __init__(self, model, path, folder, log=print, train=True, newest=None, pseudo=False):
        self.pseudo, self.kinds, self.session, self.hz, self.mhz = pseudo, {}, time.strftime("%Y%m%d_%H%M%S"), 0.0, 0.0
        self.texts, self.newest, self.saved = {}, newest or self.FILES + 1000, 0
        self.names, self.train, self.last_cw, self.told_file = set(), train, 0.0, 0.0
        self.model, self.path, self.folder, self.log = model, path, folder, log
        self.lock = threading.Lock()
        self.clips, self.tests, self.noise = [], [], []
        self.new, self.next_t, self.next_noise, self.decoder = 0, {}, 0.0, None
        self.stop = threading.Event()
        self.ref, self.model_id = None, ""
        os.makedirs(folder, exist_ok=True)
        self.refresh()

    def refresh(self):
        """Read clips saved since last time, by this or another copy of the program."""
        got = 0
        for f in sorted(glob.glob(os.path.join(self.folder, "*.npz")))[-self.newest:]:
            name = os.path.basename(f)
            if name in self.names:
                continue
            try:
                with np.load(f) as z:
                    kind = str(z["kind"]) if "kind" in z else "noise" if not str(z["text"]) else "unverified"
                    group = str(z["group"]) if "group" in z else name
                    span = tuple(z["span"]) if "span" in z else None
                    self._file(z["x"].astype(np.complex64), str(z["text"]), name, kind, group, span)
                got += 1
            except (OSError, ValueError, KeyError, EOFError):
                pass                             # still being written: next time
        return got

    def _file(self, x, text, name, kind, group="", span=None):
        with self.lock:
            self.names.add(name)
            self.texts[name] = text
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
            if kind == "rejected":
                return
            if span:                             # letters cut by the edges are not in the text, so silence them
                x = x.copy()
                x[:int(span[0] * BB_FS)] = 0
                x[int(span[1] * BB_FS):] = 0
            if not text:
                if tonal(x):                     # a weak signal is in there: it must not be used as static
                    return
                self.noise = (self.noise + [x])[-self.NOISE_MAX:]
                return
            if kind not in self.TRUSTED and not self.pseudo:
                return
            self.new += 1
            # Whole sessions of a station go one way or the other, so no exam question has a twin in practice.
            if kind in self.TRUSTED and zlib.crc32(group.encode()) % 5 == 0:
                self.tests = (self.tests + [(x, text)])[-200:]
            else:
                self.clips = (self.clips + [(x, text)])[-self.KEEP_MAX:]

    def offer(self, x, chars, t, pitch=0):
        heard = [c[1] for c in chars if c[0] != " " and c[2] >= 0.8]
        if len(heard) >= 3 and has_dashes(chars):                     # real Morse, not a chance blip in the noise
            self.last_cw = max(self.last_cw, time.time() - max(0.0, len(x) / BB_FS - heard[-1]))
            if time.time() - self.told_file > 1:
                self.tell(f"{self.last_cw:.0f}")
        n = int(Decoder.WINDOW * BB_FS)
        if len(x) < n:
            return
        x = x[:n] / (np.sqrt(np.mean(np.abs(x[:n]) ** 2)) + 1e-12)
        letters, whole = [c for c in chars if c[0] != " "], None
        if len(letters) >= 8 and min(c[2] for c in chars) >= 0.9 and has_dashes(chars) \
                and t >= self.next_t.get(round(pitch / 25), 0):
            whole = whole_words(chars, Decoder.WINDOW)
            if not whole:
                return
            self.next_t[round(pitch / 25)] = t + Decoder.WINDOW
            text = whole[0]
        elif not letters and t >= self.next_noise and self.active():
            self.next_noise = t + 2 * Decoder.WINDOW
            text = ""
        else:
            return
        name = f"{time.time_ns()}.npz"
        kind = "pseudo" if text else "noise"
        calls = sorted(w for w in text.split() if is_call(w))
        group = f"{self.session}/{calls[0] if calls else round(pitch / 25)}"
        self._file(x, text, name, kind, group, whole and whole[1:])
        path = os.path.join(self.folder, name)
        with open(path + ".tmp", "wb") as f:
            np.savez(f, x=x.astype(np.complex64), text=text, kind=kind, group=group, model=self.model_id or "", hz=pitch, mhz=self.mhz,
                     sure=min((c[2] for c in letters), default=0.0), **({"span": np.array(whole[1:])} if whole else {}))
        os.replace(path + ".tmp", path)
        self.saved += 1
        if self.saved % 100 == 0:
            self.tidy()

    def tidy(self):
        """Keep the folder to a fixed size. Repeats go first, since the fiftieth copy of the same CQ
        teaches nothing, then the oldest. Only clip files made by this program are ever deleted."""
        files = sorted(f for f in os.listdir(self.folder) if re.fullmatch(r"\d{16,}\.npz", f))
        extra = len(files) - self.FILES
        if extra <= 0:
            return 0
        extra += 200                             # make some room, so this is not needed every time
        count, drop = {}, []
        for f in reversed(files):                # newest first
            text = self.texts.get(f)
            if text is not None:
                count[text] = count.get(text, 0) + 1
                if count[text] > (self.SAME if text else self.NOISE_MAX):
                    drop.append(f)
        drop = drop[::-1][:extra]
        gone = set(drop)
        drop += [f for f in files if f not in gone][:extra - len(drop)]
        for f in drop:
            try:
                os.remove(os.path.join(self.folder, f))
            except OSError:
                pass                             # being read by training: next time
        self.log(f"[tidied the practice clips: removed {len(drop)} repeats and old ones, {len(files) - len(drop)} kept]")
        return len(drop)

    def active(self):
        return time.time() - self.last_cw < self.IDLE

    def tell(self, text):
        """Leave word for the master command, which runs as a separate program."""
        self.told_file = time.time()
        try:
            with open(os.path.join(self.folder, "last_cw.txt"), "w") as f:
                f.write(text)
        except OSError:
            pass                                 # being read at this instant: next second will do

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
        if getattr(self, "_mix", (None, 0))[:2] != (id(clips), len(clips)):
            # A station that called CQ two hundred times should not drown out everyone else.
            count = {}
            for _, l in clips:
                count[l] = count.get(l, 0) + 1
            w = np.array([1 / count[l] ** .7 for _, l in clips])
            self._mix = (id(clips), len(clips), w / w.sum())
        pick = [clips[i] for i in rng.choice(len(clips), size=size, p=self._mix[2])]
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
            while not self.active() and not self.stop.is_set():
                self.stop.wait(1)                # no CW for a minute: wait for the next signal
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
            got = candidate(m, self.path, "practice on clips", dict(steps=steps), dict(kinds=self.kinds, pseudo_labels=self.pseudo))
            self.log(f"[practised on {len(clips)} clips: saved as {got['id']} for testing. The network in use was not changed]")
        else:
            self.log(f"[practised on {len(clips)} clips: no improvement, kept the current model]")

    def run(self):
        stamp = lambda: os.path.getmtime(self.path) if os.path.exists(self.path) else 0
        seen, told, asked = stamp(), 0, time.time()
        while not self.stop.wait(1.0):
            if self.train and self.ready() and self.active():
                self.practise()
                seen = stamp()
            if self.train:
                continue
            if stamp() != seen:                  # the master command installed a better one
                try:
                    self.model = load_model(self.path)
                except (OSError, RuntimeError, EOFError):
                    continue
                seen = stamp()
                if self.decoder:
                    self.decoder.model = self.model
                self.log("[the network was changed with the models command: now using it]")
            n = sum(v for k, v in self.kinds.items() if k != "noise")
            if n >= told + 10 or (n > told and time.time() - asked > 600):
                self.log(f"[clips from your radio so far: {n} signals (unverified copy, not used as truth), {len(self.noise)} stretches of static]")
                told, asked = n, time.time()


HAM_WORDS = set(WORDS) | set(
    "POTA SOTA SKCC HNY TKS QRS QRX PSE EE HI NW AL AK AZ AR CA CO CT FL GA IA ID IL IN KS KY LA MA MD ME MI MN MO "
    "MS MT NC ND NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY ON BC AB QC".split())


class WordSplitter:
    """Puts back spaces an operator ran together: CQPOTAKD7LXK -> CQ POTA KD7LX K. It only ever
    adds spaces, and only when every piece is a known word, a report or a callsign."""
    def __init__(self):
        self.calls = {}

    def __call__(self, text):
        out = []
        for tok in text.split():
            up = tok.upper()
            if is_call(up):
                self.calls[up] = self.calls.get(up, 0) + 1
            shape = parse_call(up)
            whole = shape and shape.usual and self.calls.get(up[:-1], 0) < 2 and not re.search(r"^(TU|GL|GA|GE|GM)73|73(K|EE|TU)$", up)
            if len(up) >= 4 and (any(c.isdigit() for c in up) or up.startswith("CQ")) and not whole:
                cuts = self.split(up)
                if cuts:
                    out += [tok[a:b] for a, b in cuts]
                    for a, b in cuts:
                        if is_call(up[a:b]):
                            self.calls[up[a:b]] = self.calls.get(up[a:b], 0) + 1
                    continue
            out.append(tok)
        return " ".join(out)

    def split(self, w):
        best = [(0.0, None)] + [(1e9, None)] * len(w)
        for b in range(1, len(w) + 1):
            for a in range(b):
                p = w[a:b]
                if p in HAM_WORDS and len(p) > 1:
                    cost = 1.0
                elif p in ("K", "R"):
                    cost = 0.8
                elif len(p) >= 4 and (q := parse_call(p)) and q.usual and len(q.digits) < 3 and not re.search(r"5NN|599|CQ|POTA|73", p):
                    cost = 1.0 if self.calls.get(p, 0) > 1 else 2.6 if re.search(r"(K|EE|TU|BK)$", p) else 1.6
                elif re.fullmatch(r"[1-5][1-9N][1-9N]|73|72", p):
                    cost = 1.2
                else:
                    continue
                if best[a][0] + cost < best[b][0]:
                    best[b] = (best[a][0] + cost, a)
        if best[-1][1] is None:
            return None
        cuts, b = [], len(w)
        while b:
            a = best[b][1]
            cuts.append((a, b)); b = a
        return cuts[::-1]


def show(chars, threshold=0.7):
    return "".join(c if p >= threshold else c.lower() for c, _, p in chars)


def read_wav(path):
    if path.lower().endswith(".flac"):
        try:
            x, fs = read_audio(path)
        except OSError as e:
            sys.exit(str(e))
    else:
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
    print(f"Morse AI version {VERSION}")
    print("PyTorch", torch.__version__, "using",
          torch.cuda.get_device_name(0) if DEV.type == "cuda" else "the CPU (PyTorch sees no graphics card it can use)")
    model = load_model(a.model)
    x = torch.zeros(4, 3000, dtype=torch.complex64) + torch.randn(4, 3000)
    for _ in range(12):
        t = time.time()
        with torch.no_grad():
            model(features(x.to(DEV))).cpu()
        ms = (time.time() - t) * 1000
    print(f"One reading takes {ms:.0f} ms; live decoding needs one every {Decoder.STEP * 1000:.0f} ms")


def cmd_study(a):
    if not a.experimental:
        sys.exit("The study command trains the network on its own copy, mistakes included, so it is switched off.\n"
                 "Add --experimental to try it anyway. The result is only saved for testing.")
    lr = Learner(load_model(a.model), a.model, a.folder, pseudo=True)
    for w in a.wav:
        d = Decoder(lr.model, a.tone, a.low, a.high, a.delay, lr)
        lr.next_t, lr.next_noise = {}, 0.0
        d.feed(read_wav(w), final=True)
        print(f"{w}: {len(lr.clips) + len(lr.tests)} clear clips and {len(lr.noise)} noise clips so far")
    lr.tests = lr.clips[::5]
    lr.clips = [c for i, c in enumerate(lr.clips) if i % 5]
    if len(lr.clips) < lr.NEED or not lr.tests:
        sys.exit("Not enough clear copy yet; it needs about 2 minutes of clearly readable Morse.")
    lr.IDLE = math.inf                           # working from recordings, not live
    for _ in range(a.rounds):
        lr.practise()


def get_sounddevice():
    try:
        import sounddevice
        return sounddevice
    except (ImportError, OSError) as e:
        sys.exit(f"Live audio needs the sounddevice package ({e}).\n"
                 "Run: pip install sounddevice   (Linux also: sudo apt install libportaudio2)")


class LoudestChannel:
    """Mono from a multichannel input: follows whichever channel carries the sound."""
    def __init__(self):
        self.power = None

    def __call__(self, x):
        p = np.mean(x.astype(np.float64) ** 2, axis=0)
        self.power = p if self.power is None else .9 * self.power + .1 * p
        return x[:, int(self.power.argmax())].copy()


def input_channels(info):
    return max(1, min(8, int(info.get("max_input_channels", 1))))


NO_SOUND = ("[no sound is arriving on this input. Run  python morse_ai.py levels  to see which input "
            "has the radio on it. With Dante Via, leave this running and drag the radio onto Python in the Dante "
            "Via window]")


def cmd_levels(a):
    """Listen briefly to every input and report the level, pitch and any Morse."""
    sd = get_sounddevice()
    apis = [h["name"] for h in sd.query_hostapis()]
    every = [(i, d, apis[d["hostapi"]]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    # The same inputs repeat under each Windows sound system. MME opens most reliably.
    todo = [e for e in every if a.all or "MME" not in apis or e[2] == "MME"]
    model = load_model(a.model)
    print(f"Checking {len(todo)} inputs, {a.seconds:g} seconds each. Have the radio on a CW signal.\n")
    live = []
    for i, info, api in todo:
        fs = int(info["default_samplerate"])
        n = input_channels(info)
        parts = []
        head = f"{i:4d}  {info['name'][:40]:40}  "
        try:
            with sd.InputStream(device=i, samplerate=fs, channels=n, blocksize=fs // 10,
                                callback=lambda x, n, t, st, parts=parts: parts.append(x.copy())):
                time.sleep(a.seconds)
        except Exception as e:
            print(head + "could not open: " + str(e).splitlines()[0][:60])
            continue
        x = np.concatenate(parts) if parts else np.zeros((1, n), np.float32)
        peaks = np.abs(x).max(0)
        ch = int(peaks.argmax())
        if peaks[ch] < 1e-4:
            print(head + "silent")
            continue
        g = math.gcd(fs, AUDIO_FS)
        y = sps.resample_poly(x[:, ch], AUDIO_FS // g, fs // g).astype(np.float32)
        tones = find_tones(y, 300, 1200, 1, 4) if len(y) > 4096 else []
        text = show(Decoder(model).feed(y, final=True)).strip() if tones else ""
        live.append((len(text), float(peaks[ch]), i, info["name"]))
        print(head + f"SOUND {20 * np.log10(peaks[ch]):4.0f} dB, channel {ch + 1}"
              + (f", tone {tones[0]:.0f} Hz" if tones else "") + (f", Morse: {text}" if text else ""), flush=True)
    if not live:
        print("\nEvery input is silent. Check the routing to this PC, and Windows Settings > Privacy & security > "
              "Microphone > Let desktop apps access your microphone.")
    else:
        best = max(live)
        print(f"\n{'Morse heard on' if best[0] else 'Loudest is'} {best[3]}. Try:  "
              f"python morse_ai.py listen --device {best[2]} --window")


def cmd_devices(a):
    print(get_sounddevice().query_devices())


# CW parts of the ham bands, in MHz. Listening only: check your licence before sending.
CW_BANDS = {
    "160m": (1.800, 1.840), "80m": (3.500, 3.570), "40m": (7.000, 7.060),
    "30m": (10.100, 10.130), "20m": (14.000, 14.069), "17m": (18.068, 18.099),
    "15m": (21.000, 21.069), "12m": (24.890, 24.914), "10m": (28.000, 28.069),
    "6m": (50.080, 50.100),
}
CW_SPOTS = {
    # QRP, slow-speed and club calling frequencies
    "calling": [1.810, 3.560, 7.030, 7.040, 7.055, 10.106, 10.116, 14.050, 14.058, 14.060,
                18.096, 21.050, 21.060, 24.906, 28.050, 28.060],
    # ARRL code practice and bulletins: clean, machine-sent text on a published schedule
    "w1aw": [1.8025, 3.5815, 7.0475, 14.0475, 18.0775, 21.0675, 28.0675],
    # NCDXF/IARU beacons: 18 stations worldwide, taking turns around the clock
    "beacons": [14.100, 18.110, 21.150, 24.930, 28.200],
}
DAY_BANDS = ["20m", "17m", "15m", "12m", "10m", "30m", "40m"]
NIGHT_BANDS = ["40m", "80m", "30m", "160m", "20m"]
ADIF_BANDS = {"160m": (1.8, 2), "80m": (3.5, 4), "60m": (5, 5.5), "40m": (7, 7.3), "30m": (10.1, 10.15),
              "20m": (14, 14.35), "17m": (18.068, 18.168), "15m": (21, 21.45), "12m": (24.89, 24.99),
              "10m": (28, 29.7), "6m": (50, 54), "2m": (144, 148)}


def band_of(mhz):
    return next((b for b, (lo, hi) in ADIF_BANDS.items() if lo <= mhz <= hi), "")


def scan_stops(spec, step, hour=None):
    """Turn "auto", "20m,40m", "w1aw" or "7.000-7.050" into a list of frequencies in Hz."""
    out = []
    for part in spec.lower().replace(" ", "").split(","):
        if part == "auto":
            hour = time.localtime().tm_hour if hour is None else hour
            names = DAY_BANDS if 7 <= hour < 18 else NIGHT_BANDS
        elif part in ("all", "bands"):
            names = list(CW_BANDS)
        else:
            names = [part]
        for n in names:
            if n in CW_SPOTS:
                out += [round(f * 1e6) for f in CW_SPOTS[n]]
                continue
            try:
                lo, hi = CW_BANDS[n] if n in CW_BANDS else [float(v) for v in n.split("-")]
            except ValueError:
                sys.exit(f"Don't know '{n}'. Use auto, all, {', '.join(CW_BANDS)}, "
                         f"{', '.join(CW_SPOTS)}, or MHz ranges like 7.000-7.050")
            out += range(round(lo * 1e6), round(hi * 1e6) + 1, step)
    if not out:
        sys.exit("Nothing to scan: the first frequency in a range must be the lower one.")
    return out


class RigLink:
    """Receive-only radio control through Hamlib's rigctld. It uses only the frequency
    (F, f) and mode (M) commands and has no way to key the transmitter."""
    def __init__(self, address):
        host, _, port = address.partition(":")
        try:
            self.sock = socket.create_connection((host, int(port or 4532)), timeout=5)
        except OSError as e:
            sys.exit(f"Cannot reach rigctld at {address} ({e}). Start it first; see README.md.")

    def ask(self, cmd):
        self.sock.sendall((cmd + "\n").encode())
        reply = b""
        while not reply.endswith(b"\n"):
            got = self.sock.recv(256)
            if not got:
                raise OSError("rigctld closed the connection")
            reply += got
        return reply.decode(errors="replace").strip()

    def tune(self, hz):
        reply = self.ask(f"F {hz}")
        if "RPRT 0" not in reply:
            print(f"\n[radio refused {hz / 1e6:.4f} MHz: {reply}]")

    def mhz(self):
        try:
            return float(self.ask("f").split()[0]) / 1e6
        except (OSError, ValueError, IndexError):
            return 0.0


class Scanner:
    """Sweeps up through the list and back down, and drops in more often on
    frequencies where it has already heard good Morse."""
    PEEK = 3.5                                  # seconds before giving up on an empty spot

    def __init__(self, link, spec, step, dwell, longest, width=500):
        self.link, self.spec, self.step, self.dwell, self.longest = link, spec, step, dwell, longest
        self.stops, self.i, self.dir, self.n = scan_stops(spec, step), -1, 1, 0
        self.hot, self.rng = {}, np.random.default_rng()
        self.freq, self.since, self.heard, self.peeked = 0, 0.0, 0.0, False
        link.ask(f"M CW {width}")
        self.next(0.0)

    def next(self, now):
        self.n += 1
        others = [f for f in self.hot if f != self.freq]
        if self.n % 8 == 0 and others:
            w = np.array([self.hot[f] for f in others], float)
            self.freq = others[self.rng.choice(len(others), p=w / w.sum())]
        else:
            if self.dir > 0 and self.i + 1 >= len(self.stops):
                self.dir = -1                    # reached the top: work back down
            elif self.dir < 0 and self.i <= 0:
                self.dir = 1
                self.stops = scan_stops(self.spec, self.step)   # "auto" follows the clock
            self.i = min(max(self.i + self.dir, 0), len(self.stops) - 1)
            self.freq = self.stops[self.i]
        self.link.tune(self.freq)
        self.since = self.heard = now
        self.peeked = False

    def should_move(self, now, new, audio, lo, hi):
        good = sum(p >= 0.8 for c, _, p in new if c != " ")
        if good:
            self.heard = now
            self.hot[self.freq] = min(self.hot.get(self.freq, 0) + good, 500)
        if not self.peeked and now - self.since >= self.PEEK:
            self.peeked = True
            if not find_tones(audio, lo, hi, 1, 2.5):        # nothing but hiss
                self.hot[self.freq] = self.hot.get(self.freq, 0) // 2
                if not self.hot[self.freq]:
                    del self.hot[self.freq]
                return True
        return now - max(self.since, self.heard) > self.dwell or now - self.since > self.longest


def cmd_bands(a):
    for n, (lo, hi) in CW_BANDS.items():
        print(f"{n:8} {lo:.3f} to {hi:.3f} MHz")
    for n, f in CW_SPOTS.items():
        print(f"{n:8} " + ", ".join(f"{v:.4f}".rstrip("0") for v in f))
    print("auto     by day:", ", ".join(DAY_BANDS), "\n         by night:", ", ".join(NIGHT_BANDS))


# -------------------------------------------------------------------- contest mode
class MultiDecoder(Decoder):
    """Reads every Morse signal in the audio at once: your sidetone and each caller."""
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.tracks, self.band, self.unread, self.cut = [], PassBand(), [], set()

    BACK = 2.5               # seconds to go back when a new signal appears
    KEEP = 240.0             # seconds of letter probabilities kept for each signal, for combining repeats

    def reset(self):
        super().reset()
        self.tracks = []

    def _remember(self, k, lp, a, start, until):
        """Keep the network's letter probabilities, not only its best guesses."""
        first = round((k["post"][-1][0] + k["post"][-1][1].shape[0] * FRAME_S if k["post"] else start) / FRAME_S)
        first = max(first, round(start / FRAME_S))
        i, j = first - round(a / FRAME_S), round(until / FRAME_S) - round(a / FRAME_S)
        if j > max(i, 0):
            i = max(i, 0)
            k["post"].append((round(a / FRAME_S) * FRAME_S + i * FRAME_S, lp[i:j].half()))
        while k["post"] and k["post"][0][0] < until - self.KEEP:
            k["post"].pop(0)

    def _window(self, end, until):
        a = max(self.t0, end - self.WINDOW)
        x = self.buf[round((a - self.t0) * AUDIO_FS):round((end - self.t0) * AUDIO_FS)]
        since, self.done, self.ahead = self.done, until, []
        if len(x) < AUDIO_FS or not np.any(x):
            return []
        self.tracks = [k for k in self.tracks if end - k["seen"] < 10]
        tones = [k["f"] for k in self.tracks]
        for f in find_tones(x, self.lo, self.hi, 8, band=self.band):
            if all(abs(f - g) > 22 for g in tones):
                tones.append(f)
        if not tones:
            return []
        bb = np.stack([to_baseband(x, f) for f in tones])
        with torch.no_grad():
            lp = self.model(features(torch.from_numpy(bb).to(DEV))).cpu()
        res = [ctc_chars(l) for l in lp]
        self.unread = []
        near = np.abs(np.stack([np.convolve(b, np.ones(12) / 12, "same") for b in bb]))
        loud = np.percentile(near, 90, axis=1)
        out, kept = [], []
        strong = [sum(k["n"] for k in self.tracks if k["f"] == f) >= 4 for f in tones]
        for i in sorted(range(len(tones)), key=lambda i: (not strong[i], -loud[i])):
            r = [c for c in res[i] if c[0] != " "]
            if not readable(r, self.strict, any(k["f"] == tones[i] for k in self.tracks)):
                continue
            # A loud signal can be read again a little way off its pitch: drop that echo.
            if any(abs(tones[i] - tones[j]) < 95 and
                   sum(any(c[0] == d[0] and abs(c[1] - d[1]) < .15 for d in res[j]) for c in r) > .5 * len(r)
                   for j in kept):
                continue
            kept.append(i)
            k = next((k for k in self.tracks if k["f"] == tones[i]), None)
            if k is None:
                k = dict(f=tones[i], last=" ", last_t=-1.0, seen=end, n=0, post=[])
                self.tracks.append(k)
            # It takes a letter or two to be sure of a new signal: then go back for its first letters.
            back = self.BACK if not k["n"] else .15
            self._remember(k, lp[i], a, since - (back if back > .15 else 0), until)
            for c, t, p in res[i]:
                t += a
                if t >= until or t <= k["last_t"] or (t < since - back and c != " "):
                    continue
                if c == k["last"] and (c == " " or t - k["last_t"] < .12):
                    continue
                out.append((c, t, p, k["f"]))
                k["last"], k["last_t"], k["seen"], k["n"] = c, t, end, k["n"] + 1
            self.ahead += [(c, a + t, p, k["f"]) for c, t, p in res[i]
                           if a + t >= until and not (c == k["last"] and a + t - k["last_t"] < .12)]
            k["lp"] = (a, lp[i])                 # kept so doubtful words can be re-read
        self.unread = [f for i, f in enumerate(tones) if i not in kept and all(abs(f - tones[j]) > 40 for j in kept)
                       and all(abs(f - k["f"]) > 40 for k in self.tracks)]
        if self.learner:
            for i in kept:
                self.learner.offer(bb[i], res[i], end, tones[i])
            if not kept:
                self.learner.offer(bb[0], [], end)
        return sorted(out, key=lambda c: c[1])


def is_call(t):
    """True if the whole word is built like a callsign: ordinary, special event, 1x1, portable or compound."""
    s = parse_call(t)
    return bool(s and s.full and (s.usual or len(s.suffix) > 4 or s.parts))


ENDERS = {"TU", "K", "KN", "BK", "R", "EE", "73", "DE", "QRZ", "TEST", "CQ", "AR", "SK", "ES", "GL"}


def uncut(tok):
    """Undo cut numbers: TT8 -> 008, 1N -> 19, A4 -> 14. Letters alone are left as sent."""
    if re.fullmatch(r"A[0-9TN]+", tok) and re.search(r"[0-9]", tok):
        tok = "1" + tok[1:]
    if re.fullmatch(r"[0-9TNO]+", tok) and re.search(r"[0-9]|TT", tok):
        return tok.translate(str.maketrans("TNO", "090"))
    return tok


class CallBook:
    """Takes a second look at doubtful callsigns with a list of active stations in mind, the way
    an operator does. Every similar call is scored against the actual signal. The answer is only
    a suggestion beside the decoded word; it never replaces it."""
    LISTED = 5.0        # head start, in nats, for a call known to be active

    def __init__(self, calls):
        self.calls = sorted({c for c in calls if len(c) >= 3 and is_call(c)})
        self.set, self.recent = set(self.calls), {}
        self.wide = max((len(c) for c in self.calls), default=0)
        self.mat = np.zeros((len(self.calls), self.wide), np.uint8)
        for i, c in enumerate(self.calls):
            self.mat[i, :len(c)] = np.frombuffer(c.encode(), np.uint8)
        self.len = np.array([len(c) for c in self.calls], int)

    def near(self, text, most):
        """All listed calls within `most` edits of text."""
        if not self.calls:
            return []
        t = text.encode()
        n = len(self.calls)
        prev = np.tile(np.arange(self.wide + 1), (n, 1))    # distance from "" to each prefix
        for i, ch in enumerate(t, 1):
            cur = np.empty_like(prev)
            cur[:, 0] = i
            for j in range(1, self.wide + 1):
                cur[:, j] = np.minimum(np.minimum(prev[:, j], cur[:, j - 1]) + 1,
                                       prev[:, j - 1] + (self.mat[:, j - 1] != ch))
            prev = cur
        d = prev[np.arange(n), self.len]
        idx = np.nonzero(d <= most)[0]
        return [self.calls[i] for i in idx[np.argsort(d[idx])][:400]]

    def read(self, lp, text):
        """Best callsign for this stretch of signal: (text, confidence, listed)."""
        cands = self.near(text, 1 if len(text) < 4 else 2 if len(text) < 6 else 3)
        cands += [c for c in self.recent if c not in cands and edit_distance(c, text) <= 3]
        if text not in cands:
            cands.append(text)
        cands = [c for c in cands if len(c) < len(lp) and all(q in C2I for q in c)]
        if not cands:
            return text, 0.0, False
        lp = lp.clone()
        lp[:, 0] = torch.logaddexp(lp[:, 0], lp[:, 1])      # ignore where the gaps fell
        tgt = torch.tensor([C2I[c] for w in cands for c in w])
        lens = torch.tensor([len(w) for w in cands])
        cost = F.ctc_loss(lp[:, None].expand(-1, len(cands), -1), tgt, torch.full((len(cands),), len(lp)),
                          lens, reduction="none", zero_infinity=False)
        prior = torch.tensor([self.LISTED * (c in self.set or c in self.recent) + 2.0 * (c in self.recent)
                              for c in cands])
        p = (prior - cost).softmax(0)
        i = int(p.argmax())
        return cands[i], float(p[i]), cands[i] in self.set or cands[i] in self.recent


NUMERIC = [0, 1] + [C2I[c] for c in "0123456789TNA"]


def refine(cs, track, book, numbers):
    """One burst as Words: what was decoded, and beside it any better reading of a call or number."""
    toks, w = [], []                             # each: text, conf, start, end
    prev_end = cs[0][1] - 1.3
    for c, t, p in cs + [(" ", cs[-1][1] + .4, 1.0)]:
        if c != " ":
            w.append((c, p))
        else:
            if w:
                toks.append(["".join(x[0] for x in w), min(x[1] for x in w), prev_end, t])
            prev_end, w = t, []
    if not track or "lp" not in track:
        return [Word(t[0], t[1]) for t in toks]
    a, lp = track["lp"]

    def piece(t0, t1):
        i, j = max(0, int((t0 - a) / FRAME_S)), int((t1 - a) / FRAME_S) + 1
        return lp[i:j] if t0 - a > -.5 and j - i >= 6 else None

    split = []
    for text, conf, t0, t1 in toks:              # 5NN01 with no gap heard
        after = next((q[0] for q in toks if q[2] >= t0 and q[3] > t1), "")
        if conf < .7 and re.fullmatch(r"[A-Z](5NN|599)", text) and re.fullmatch(r"[0-9TNA]{1,4}", after) \
                and not (book and text in book.recent):
            split += [[text[0], conf, t0, t0], [text[1:], conf, t0, t1]]     # "w5nn 19": a scrap of a letter before 5NN 19
            continue
        m = re.fullmatch(r"(5NN|599)([0-9TNA]{1,4})", text)
        split += [[m.group(1), conf, t0, t0], [m.group(2), conf, t0, t0]] if m else [[text, conf, t0, t1]]
    toks = split

    def plain(t):
        return t in ENDERS or t in WORDS or re.fullmatch(r"5NN|599", t) or (
            re.fullmatch(r"[0-9TNA]{1,4}", t) and not is_call(t))     # 9A1A and N1A are callsigns too
    out, i, after_report = [], 0, False
    while i < len(toks):
        text, conf, t0, t1 = toks[i]
        heard, hconf = text, conf
        if len(text) == 3 and conf < .9 and edit_distance(text, "5NN") == 1 and not is_call(text):
            text = "5NN"
        m = re.fullmatch(r"[^N]{0,2}N{1,2}([0-9T]{2,4})", text)
        if m and numbers and conf < .9 and not after_report:         # "nN03" is a clipped 5NN 03
            out.append(Word(text[:-len(m.group(1))], conf, "5NN", conf))
            text = heard = m.group(1)
            after_report = False
        if after_report and numbers and text not in ENDERS and not (is_call(text) and conf > .6):
            x = piece(t0 + .1, t1)               # clear of the last N of 5NN
            if x is not None:
                y = torch.full_like(x, -30.0)
                y[:, NUMERIC] = x[:, NUMERIC]
                got = [c for c in ctc_chars(y.log_softmax(-1)) if c[0] != " "]
                if got:
                    text, conf = "".join(c[0] for c in got), min(c[2] for c in got)
        elif book and not after_report and not plain(text) and len(text) >= 3:
            best = None
            if i + 1 < len(toks) and not plain(toks[i + 1][0]) and 4 <= len(text + toks[i + 1][0]) <= 8 \
                    and not (text in book.set and conf > .9):
                x = piece(t0, toks[i + 1][3])
                if x is not None:                # a call broken in two by static
                    got, p, listed = book.read(x, text + toks[i + 1][0])
                    if listed and p > .8:
                        heard, hconf = text + " " + toks[i + 1][0], min(conf, toks[i + 1][1])
                        best, i = (got, p), i + 1
            if best is None and (re.search(r"[0-9]", text) or conf < .9):
                x = piece(t0, t1)
                if x is not None:
                    got, p, listed = book.read(x, text)
                    if listed:
                        best = (got, p)
                    elif got == text:
                        best = (text, min(conf, p))
                        hconf = min(conf, p)
            if best:
                text, conf = best
        after_report = text in ("5NN", "599") or (after_report and bool(re.search(r"[0-9]", text)))
        out.append(Word(heard, hconf, text, conf) if text != heard else Word(heard, conf))
        i += 1
    return out


class N1MM:
    """Listens to N1MM Logger+ broadcasts: frequency, the call in the entry window, and
    logged contacts. It only receives; nothing is sent to N1MM or the radio."""
    GROUP = "224.0.0.1"

    def __init__(self, port=12060, group=None):
        self.port, self.group, self.began, self.warned = port, group or self.GROUP, time.time(), False
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind(("", port))
        except OSError as e:
            sys.exit(f"Cannot listen on UDP port {port} ({e}). Close the other program using it, or give "
                     "N1MM a second address such as 127.0.0.1:12061 and use --n1mm-port 12061.")
        self.sock.setblocking(False)
        self.freq, self.seen, self.sender = 0.0, False, ""
        # N1MM may send to a multicast group. Join it on every network card: with Dante there are often two,
        # and Windows would pick one by itself.
        try:
            cards = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            cards = []
        self.joined = []
        for ip in dict.fromkeys(["0.0.0.0"] + cards):
            try:
                self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(self.group) + socket.inet_aton(ip))
                self.joined.append(ip)
            except OSError:
                pass                             # already joined through another card, or a card that cannot

    def poll(self):
        """Returns events: ("freq", MHz), ("lookup", call), ("logged", call, band)."""
        ev = []
        while True:
            try:
                data, who = self.sock.recvfrom(65535)
                data = data.decode("utf-8", "replace")
            except (BlockingIOError, ConnectionResetError):
                if not self.seen and not self.warned and time.time() - self.began > 30:
                    self.warned = True
                    print(f"[nothing from N1MM yet on UDP port {self.port}. Decoding goes on without it. "
                          "To check:  python morse_ai.py n1mm]", flush=True)
                return ev
            tag = re.search(r"<(RadioInfo|lookupinfo|contactinfo)\b", data, re.I)
            if not tag:
                continue
            if not self.seen:
                print(f"[N1MM heard from {who[0]}]", flush=True)
            self.seen, self.sender = True, who[0]

            def field(name):
                m = re.search(rf"<{name}>([^<]*)</{name}>", data, re.I)
                return m.group(1).strip() if m else ""
            kind = tag.group(1).lower()
            if kind == "radioinfo":
                act, nr = field("ActiveRadioNr"), field("RadioNr")
                if field("Freq").isdigit() and (not act or act == nr):
                    f = int(field("Freq")) / 1e5            # N1MM counts in tens of hertz
                    if abs(f - self.freq) > 5e-5:
                        self.freq = f
                        ev.append(("freq", f))
            elif field("call"):
                call = field("call").upper()
                ev.append(("lookup", call) if kind == "lookupinfo" else ("logged", call, band_of(self.freq)))


def cmd_n1mm(a):
    """Shows what arrives from N1MM Logger+."""
    radio = N1MM(a.n1mm_port, a.n1mm_group)
    print(f"Listening for N1MM on UDP port {a.n1mm_port}, multicast {radio.group}, for {a.seconds:g} seconds.\n"
          "On the N1MM computer, turn the radio's dial and type a callsign.\n")
    radio.warned, end = True, time.time() + a.seconds
    while time.time() < end:
        for e in radio.poll():
            print({"freq": "Radio frequency: {} MHz", "lookup": "Callsign typed: {}", "logged": "Logged: {}"}[e[0]].format(
                f"{e[1]:.4f}" if e[0] == "freq" else e[1]), flush=True)
        time.sleep(.05)
    print("\nN1MM is getting through." if radio.seen else f"""
Nothing arrived. Things to check:
 1. In N1MM: Config > Configure Ports, Mode Control, Audio, Other > Broadcast Data. Radio and Contacts must be ticked, each
    with the address {radio.group}:{a.n1mm_port}
 2. Windows Firewall on THIS computer: allow Python for private networks, and make sure this network is set to Private.
 3. Both computers must be on the same network: {radio.group} does not cross a router.
 4. If it still fails, put this computer's own address in N1MM instead of {radio.group}. It is one of:
    {', '.join(ip for ip in radio.joined if ip != '0.0.0.0') or 'see the ipconfig command'}""")


def find_call_list():
    """MASTER.SCP from an N1MM installation, if there is one."""
    home = os.path.expanduser("~")
    for docs in ("Documents", os.path.join("OneDrive", "Documents")):
        hits = [f for f in glob.glob(os.path.join(home, docs, "N1MM Logger+", "**", "*"), recursive=True)
                if os.path.basename(f).lower() == "master.scp"]
        if hits:
            return max(hits, key=os.path.getmtime)
    return None


class Contest:
    """Follows the exchange. Whoever is addressed by callsign before a report is
    receiving it, which tells your sending apart from theirs."""
    def __init__(self, mycall, sent="", known=(), worked=(), to_me=False):
        self.to_me = to_me                       # reports with no clear sender are theirs
        self.my, self.sent = mycall.upper(), sent
        self.known, self.worked = set(known), set(worked)
        self.serial = 1 if sent.lower() == "serial" else None
        self.prev, self.saw_me = None, -1e9
        self.reset(None)

    def reset(self, call, conf=0.0):
        self.call, self.conf, self.mine, self.theirs, self.logged = call, conf, None, None, False
        self.last_from, self.pending = None, None

    def settle(self, now, force=False):
        """Log a finished contact, once there has been time for a late exchange."""
        if not self.pending or (now < self.pending[0] + 2.5 and not force):
            return []
        band, conf = self.pending[1:3]
        self.pending, self.logged = None, True
        if not self.theirs:
            conf = 0.0
        elif len(self.theirs) == 1:              # usually a number that lost a digit
            conf = min(conf, 0.7)
        mine = f"{self.serial:03d}" if self.serial else (self.sent or self.mine)
        ev = [("qso", self.call, mine, self.theirs, min(self.conf, conf), (self.call, band) in self.worked)]
        self.worked.add((self.call, band))
        if self.serial:
            self.serial += 1
        return ev

    def is_me(self, tok, conf):
        return tok == self.my or (conf < .9 and len(tok) >= 4 and edit_distance(tok, self.my) == 1
                                  and tok not in self.known)

    def hint(self, call, conf):
        if not self.known or call in self.known:
            return ""
        near = [k for k in self.known if abs(len(k) - len(call)) < 2 and edit_distance(k, call) == 1]
        return "  not in call list" + (f", maybe {' or '.join(sorted(near)[:3])}" if near else "")


# -------------------------------------------------------------------- contest exchanges
STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK "
             "OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())
PROVINCES = set("AB BC MB NB NL NS NT NU ON PE QC SK YT".split())
SECTIONS = set("CT EMA ME NH RI VT WMA ENY NLI NNJ NNY SNJ WNY DE EPA MDC WPA AL GA KY NC NFL SC SFL WCF TN VA PR VI AR LA MS "
               "NM NTX OK STX WTX EB LAX ORG SB SCV SDG SF SJV SV PAC AZ EWA ID MT NV OR UT WWA WY AK MI OH WV IL IN WI CO "
               "IA KS MN MO NE ND SD AB BC GH GTA MB NB NL NS ONE ONN ONS PE QC SK TER DX MX".split())
PREFIXES = set("G GM GW GI F DL I EA CT ON PA LX HB OE OK OM SP HA YO LZ S5 9A YU SV OH SM LA OZ OY TF ES YL LY UA UR EU EI "
               "JA HL BY BV VK ZL PY LU CE CX YV HK OA HC XE KH6 KL7 KP4 KP2 VE ZS 4X VU YB DU HS 9V EA8 CT3 TI HP CO V3 J3".split())
FLUFF = {"TU", "TNX", "TKS", "R", "RR", "UR", "GM", "GA", "GE", "GN", "HNY", "HI", "DE", "BK", "K", "KN", "NR", "ES", "EE", "E", "73", "72",
         "GL", "FB", "QSL", "CFM", "RST", "IS", "OP", "FER", "THE", "QRL?", "QRZ?", "AGN", "AGN?", "?", "PSE", "HW?", "OM", "=", "."}

# name: (title, exchange, words that follow CQ). Pieces: rst nr cqz itu spc st sec name mbr pwr fd prec check age
# grid cty code; "a|b" is either, "?" at the end means it may be missing.
CONTESTS = {
    # every week
    "cwt": ("CWops Test (CWT)", "name mbr|spc", "CWT"),
    "sst": ("K1USN Slow Speed Test (SST)", "name spc", "SST"),
    "mst": ("ICWC Medium Speed Test (MST)", "name nr", "MST"),
    "ncccsprint": ("NCCC Sprint", "nr name spc", "NS"),
    # portable, events and clubs
    "pota": ("Parks on the Air", "rst spc?", "POTA"),
    "sota": ("Summits on the Air", "rst spc?", "SOTA"),
    "w1aw250": ("ARRL America 250, W1AW portable", "rst spc?", "250 WAS250"),
    "skcc": ("SKCC Sprints and Weekend Sprintathon", "rst spc name mbr", "SKCC WES SKS"),
    "fists": ("FISTS Sprints", "rst name mbr spc", "FISTS FT"),
    "naqcc": ("NAQCC Sprint", "rst spc mbr|pwr", "NA NAQCC"),
    "qrparci": ("QRP ARCI contests", "rst spc mbr|pwr", "QRP"),
    "spartan": ("ARS Spartan Sprint", "rst spc pwr", "SP"),
    "4sqrp": ("4 States QRP Second Sunday Sprint", "rst spc mbr|pwr", "SSS"),
    "foxhunt": ("QRP Fox Hunt", "rst spc name pwr", "FOX"),
    "bacon": ("Run or Walk for the Bacon", "rst spc name? mbr|pwr", "FP"),
    "foc": ("FOC contests", "rst name? mbr?", "FOC"),
    "awa": ("Antique Wireless events", "rst name spc? code?", "AWA"),
    # ARRL and North America
    "arrldx": ("ARRL International DX (USA hears power)", "rst spc|pwr", ""),
    "arrl160": ("ARRL 160 Meter", "rst sec?", ""),
    "arrl10": ("ARRL 10 Meter", "rst spc|nr", ""),
    "sweepstakes": ("ARRL Sweepstakes", "nr prec check sec", "SS"),
    "fieldday": ("ARRL Field Day", "fd sec", "FD"),
    "wfd": ("Winter Field Day", "fd sec", "WFD"),
    "rookie": ("ARRL Rookie Roundup", "name check spc", "RR"),
    "iaru": ("IARU HF Championship", "rst itu|code", "IARU"),
    "naqp": ("North American QSO Party", "name spc?", "NA NAQP"),
    "nasprint": ("North American Sprint", "nr name spc", "NA"),
    "rac": ("RAC Canada Day and Winter", "rst spc|nr", "RAC"),
    "stewperry": ("Stew Perry Topband", "grid", "SP"),
    "arrlvhf": ("ARRL VHF and UHF contests", "rst? grid", "VHF"),
    "cqvhf": ("CQ World Wide VHF", "rst? grid", "CQVHF"),
    "euvhf": ("European VHF and UHF contests", "rst nr grid", ""),
    "eme": ("Moonbounce (EME)", "rst grid?", "EME"),
    "satellite": ("Satellite contacts", "rst? grid?", "SAT"),
    "10-10": ("10-10 International", "name mbr spc", ""),
    "classic": ("Classic Exchange", "name rst spc", "CX"),
    # CQ magazine
    "cqww": ("CQ World Wide DX", "rst cqz", "WW"),
    "wpx": ("CQ WPX", "rst nr", "WPX"),
    "cq160": ("CQ World Wide 160 Meter", "rst st|cqz", ""),
    # rest of the world
    "allasian": ("All Asian DX", "rst age", "AA"),
    "jidx": ("JIDX", "rst nr", "JIDX"),
    "aadx": ("Oceania DX", "rst nr", "OC"),
    "wae": ("Worked All Europe", "rst nr", "WAE"),
    "wag": ("Worked All Germany", "rst code|nr", "WAG"),
    "russiandx": ("Russian DX", "rst code|nr", "RDX"),
    "helvetia": ("Helvetia", "rst nr code?", "HB"),
    "ref": ("REF (France)", "rst nr", "REF"),
    "uba": ("UBA (Belgium)", "rst nr code?", "UBA"),
    "ari": ("ARI International DX (Italy)", "rst code|nr", "ARI"),
    "kingofspain": ("King of Spain", "rst code|nr", "EA"),
    "okom": ("OK/OM DX", "rst code|nr", "OK"),
    "spdx": ("SP DX (Poland)", "rst code|nr", "SP"),
    "yodx": ("YO DX (Romania)", "rst code|nr", "YO"),
    "ukrainian": ("Ukrainian DX", "rst code|nr", "U"),
    "lzdx": ("LZ DX (Bulgaria)", "rst code|itu", "LZ"),
    "sac": ("Scandinavian Activity", "rst nr", "SAC"),
    "hadx": ("Hungarian DX", "rst nr code?", "HA"),
    "eudx": ("European Union DX", "rst code|itu", "EU"),
    "undx": ("UN DX (Kazakhstan)", "rst code|nr", "UN"),
    "cqm": ("CQ-M", "rst nr", "M"),
    "beru": ("RSGB Commonwealth", "rst nr", "BERU"),
    "rsgb": ("RSGB club, AFS and field day events", "rst nr", ""),
    "iota": ("RSGB IOTA", "rst nr code?", "IOTA"),
    "marconi": ("Marconi Memorial", "rst nr", ""),
    "hsc": ("High Speed Club", "rst mbr", "HSC"),
    "agcw": ("AGCW QRP and Straight Key parties", "rst nr code name? age?", "HTP AGCW"),
    "sa10": ("South America 10 Meter", "rst cqz", "SA"),
    # most of the 50 or so state QSO parties, New England, 7QP, Canadian Prairies
    "qsoparty": ("State QSO parties, 7QP, New England", "rst cty|spc", "QP"),
    "qsoparty-serial": ("QSO parties with numbers (CA, PA, VA)", "nr cty|spc", ""),
    "qsoparty-name": ("QSO parties with names (CO, MN)", "name cty|spc", ""),
    "rst-serial": ("Anything with report and serial number", "rst nr", ""),
    "ragchew": ("Ordinary conversation", "rst?", ""),
}


def digits(tok, a_is_one=True):
    """A number, with cut letters undone: 3TN6 -> 3096, A47 -> 147. None if it is not one."""
    if not re.fullmatch(r"[0-9TNOA]{1,5}", tok) or not (re.search(r"[0-9]", tok) or tok in ("TT", "NN", "TN", "NT", "TA", "AT")):
        return None
    return tok.translate(str.maketrans("TNOA", "0901"))


def fits(kind, t):
    """The value of token t read as this piece of an exchange, or None."""
    n = digits(t)
    v = int(n) if n else None
    if kind == "rst":
        return "599" if re.fullmatch(r"5NN|599|5N9|59N", t) else t.replace("N", "9") if re.fullmatch(r"[2-5][1-9N][1-9N]", t) else None
    if kind == "nr":
        return n if n and len(n) <= 4 else None
    if kind == "cqz":
        return f"{v:02d}" if v and v <= 40 and len(n) <= 2 else None
    if kind == "itu":
        return f"{v:02d}" if v and v <= 90 and len(n) <= 2 else None
    if kind in ("check", "age"):
        return n if n and len(n) == 2 else None
    if kind == "st":
        return t if t in STATES or t in PROVINCES else None
    if kind == "spc":
        return t if t in STATES or t in PROVINCES or t in PREFIXES or t == "DX" else None
    if kind == "sec":
        return t if t in SECTIONS else None
    if kind == "name":
        return t if re.fullmatch(r"[A-Z]{2,10}", t) and t not in FLUFF and t not in ENDERS else None
    if kind == "mbr":
        return n if n else t if t in ("CWA", "NM", "NONE") or re.fullmatch(r"[0-9]{1,5}[CTS]", t) else None
    if kind == "pwr":
        return t if re.fullmatch(r"[0-9TNA]{1,4}W?|KW|K|[0-9]*MW", t) else None
    if kind == "fd":
        return t if re.fullmatch(r"[0-9]{1,2}[A-FHIMO]", t) else None
    if kind == "prec":
        return t if t in ("Q", "A", "B", "U", "M", "S") else None
    if kind == "grid":
        return parse_grid(t)
    if kind == "cty":
        return t if re.fullmatch(r"[A-Z]{3,5}", t) and t not in FLUFF and t not in ENDERS else None
    if kind == "code":
        return t if re.fullmatch(r"[A-Z0-9]{1,6}", t) and t not in FLUFF else None
    return None


class Format:
    def __init__(self, key):
        self.key = key
        self.title, self.spec, self.tags = CONTESTS[key]
        self.parts = [(p.rstrip("?").split("|"), p.endswith("?")) for p in self.spec.split()]
        self.need = sum(not o for _, o in self.parts)
        self.kinds = {k for ks, _ in self.parts for k in ks}

    def take(self, toks):
        """Read one exchange from the front of toks [(text, conf)]. Returns (fields, conf, missing, used)."""
        left, got, conf, missing, used = list(range(len(toks))), [], 1.0, [], set()
        for kinds, optional in self.parts:
            hit = None
            for i in left[:6]:
                for k in kinds:
                    v = fits(k, toks[i][0])
                    # a state is not a name when a state is still to come; a name beats a two-letter state
                    if v is not None and k == "name" and len(v) == 2 and any(len(toks[j][0]) > 2 and fits("name", toks[j][0])
                                                                            for j in left[:3]):
                        v = None
                    if v is not None:
                        hit = (i, k, v)
                        break
                if hit:
                    break
            if hit:
                left.remove(hit[0]); used.add(hit[0])
                got.append((hit[1], hit[2]))
                conf = min(conf, toks[hit[0]][1])
                while left and toks[left[0]][0] == toks[hit[0]][0]:      # sent twice: "MD MD"
                    used.add(left.pop(0))
            elif not optional and (kinds != ["rst"] or len(self.parts) == 1):    # a missed 5NN hardly matters
                missing.append(kinds[0])
        return got, conf, missing, (max(used) + 1 if used else 0)


PIECES = dict(rst="report", nr="number", cqz="zone", itu="zone", spc="state", st="state", sec="section", name="name", mbr="number",
              pwr="power", fd="class", prec="class letter", check="year", age="age", grid="grid", cty="county", code="code")


def show_fields(got):
    return " ".join(v for k, v in got if k != "rst") or ("599" if got else "")


class ContestX(Contest):
    """Follows any contest in the table, and whoever else is working on the frequency. Someone
    addressed by callsign is being sent the exchange; the next exchange is their reply."""
    def __init__(self, mycall, key="auto", sent="", known=(), worked=(), to_me=False, history=None, engine=None):
        super().__init__(mycall, sent, known, worked, to_me)
        self.auto = key == "auto"
        self.fmt = Format("ragchew" if self.auto else key)
        if engine is None:
            engine = Classifier()
            engine.db.calls |= self.known
        self.engine = engine                     # decides which words are callsigns
        engine.db.watch.add(self.my)
        engine.expect = self.fmt.kinds
        self.by_tag = {}
        for k, (_, _, tags) in CONTESTS.items():
            for t in tags.split():
                if len(t) > 2:
                    self.by_tag.setdefault(t, k)
        self.runner, self.runner_at, self.partner, self.by_me, self.running = None, -1e9, None, False, False
        self.seen, self.history, self.heard = {}, history or {}, {}
        self.advice, self.advised = ("WAIT", "Listening for a callsign.", "wait"), 0.0

    def say(self, now, head, detail, level):
        self.advice, self.advised = (head, detail, level), now

    def coach(self, now):
        """What to do next: (headline, detail, wait/go/check). Old advice expires."""
        if now - self.advised > (25 if self.advice[2] != "wait" else 1e9):
            self.say(now, "WAIT", "Listening for a callsign.", "wait")
        return self.advice

    def told(self, call, got, conf):
        """Compare with what this station sent before, or a call history file."""
        text = show_fields(got)
        if not text:
            return conf, ""
        past = self.heard.setdefault(call, {})
        usual = self.history.get(call) or max((t for t in past if past[t] >= 2), key=past.get, default=None)
        past[text] = past.get(text, 0) + (2 if conf >= .9 else 1)
        if usual == text:
            return max(conf, .95), ""
        if usual:
            return min(conf, .7), f"usually {usual}"
        return conf, ""

    def over(self, tokens, now, band="", pitch=0):
        ev, seen = [], self.engine.feed(tokens, now, pitch)
        toks = [self.best(x) for x in seen]
        words = [t for t, _ in toks]
        if self.auto:
            for i, w in enumerate(words):
                key = self.by_tag.get(w) if "CQ" in words or w in ("POTA", "SOTA", "SKCC") else None
                if i and words[i - 1] == "CQ":
                    key = key or {"WW": "cqww", "FD": "fieldday", "SS": "sweepstakes"}.get(w)
                if not key and w == "TEST" and self.fmt.key == "ragchew":
                    key = "rst-serial"
                if (not key and self.fmt.key == "ragchew" and i and words[i - 1] in ("5NN", "599")
                        and digits(w) is not None and w not in ("5NN", "599", "73", "88")):
                    key = "rst-serial"       # a report and a number: some contest, even if nobody has sent CQ yet
                if key and key != self.fmt.key:
                    self.fmt = Format(key)
                    ev.append(("contest", self.fmt.title))
                    self.engine.expect = self.fmt.kinds
                    for tr in self.engine.tracks:        # words already heard, seen in a new light
                        self.engine.judge(tr)
        if now - self.runner_at > 180:
            self.runner = self.partner = None
        tags = set(self.fmt.tags.split()) | {"TEST", "CQ", "QRZ", "CWT", "SST", "MST"}
        ev += self.chat(toks)
        # cut the burst into: callsign (or none), then what was said after it
        segs, cq, tu, sender = [[None, 1.0, [], False, False]], False, False, None
        inside = any(k == "check" for ks, _ in self.fmt.parts for k in ks)      # Sweepstakes: their call is in it
        for i, (t, c) in enumerate(toks):
            if t in ("CQ", "QRZ", "TEST"):
                cq = True
            elif t in ("TU", "R", "TNX"):
                tu = True
            if self.is_station(seen[i]):
                if t not in (self.runner, self.my) and c < .9 and not self.engine.known(t):
                    same = next((k for k in (self.runner, self.my) if k and edit_distance(t, k) == 1), None)
                    if same:                     # a worse copy of a call we already have
                        ev.append(("note", f"{t} taken as {same}"))
                        t = same
                if i and toks[i - 1][0] == "DE" and segs[-1][0] and not cq:
                    sender = t                   # "KD2HE DE W3MWR ...": W3MWR is talking to KD2HE
                elif inside and segs[-1][0] and t != segs[-1][0] and len(segs[-1][2]) >= 2:
                    sender = t
                elif segs[-1][0] == t:
                    segs[-1][1] = max(segs[-1][1], c)
                else:
                    segs.append([t, c, [], cq, tu])
                cq = tu = False
            elif t not in tags and t not in FLUFF:
                segs[-1][2].append((t, c))
        # "CQ T5T K9SAT K9SAT TEST": the call sent twice is the one calling; the other was a word misread
        k = next((k for k, q in enumerate(segs) if q[0] and q[3]), None)
        if k is not None and k + 1 < len(segs):
            times = [t for t, _ in toks]
            other = segs[k + 1]
            if times.count(segs[k][0]) == 1 and (times.count(other[0]) > 1 or other[0] == self.my) and not segs[k][2]:
                other[3] = True
                del segs[k]
        for call, conf, rest, after_cq, after_tu in segs:
            me = call is not None and self.is_me(call, conf)
            if call and after_cq:
                self.calling(ev, self.my if me else call, conf, me, now, band)
                rest = []                        # a CQ carries no exchange
            got, xc, missing, used = self.fmt.take(rest)
            real = got and len(missing) == 0 and (self.fmt.need or len(got) > 0) and any(
                k not in ("code", "cty") or len(got) > 1 for k, _ in got)
            part = got and not real and (me or len(got) >= 2 or any(k in ("rst", "fd", "sec") for k, _ in got))
            if call and not after_cq:
                if sender and sender != self.my and call in (self.my, self.runner, self.partner) and me:
                    self.runner, self.runner_at = sender, now
                    if self.call != sender:
                        self.reset(sender, conf)
                if sender and not me:            # somebody else's conversation, with both calls given
                    if sender == self.my:
                        self.saw_me = now
                    elif got and not missing:
                        ev.append(("heard", sender, show_fields(got), xc, ""))
                        self.partner = call
                    if sender != self.my:
                        if call == self.my or not self.running:
                            self.say(now, "WAIT", f"{sender} is talking to {call}.", "wait")
                        else:
                            self.caller(ev, sender, conf, now, band)
                elif real or part:                 # "KA1ZE STEVE 3096": the runner answering KA1ZE
                    self.answered(ev, call, conf, me, got, xc, missing, now, band)
                    more, mc, miss2, _ = self.fmt.take(rest[used:])
                    if more and not miss2:
                        self.reply(ev, more, mc, [], now, band)
                elif me:
                    self.saw_me = now
                elif after_tu and (call == self.runner or self.partner):
                    self.finished(ev, call, now)
                elif call != self.runner:
                    self.caller(ev, call, conf, now, band)
            elif not call and (real or part):
                self.reply(ev, got, xc, missing, now, band)
        return ev

    def best(self, x):
        """The word to follow the contact by: the decoded one, or the second look at it. A call
        that has never been decoded letter for letter stays marked as unsure."""
        if not x.reading:
            return x.text, x.conf
        exact = x.reading in self.engine.earlier or any(q.text == x.reading for tr in self.engine.tracks for q in tr["seen"])
        return x.reading, x.rconf if exact or not is_call(x.reading) else min(x.rconf, .85)

    def sure(self, call):
        r = self.engine.result(call)
        return bool(r and r.level == "confirmed")

    def is_station(self, x):
        if x.reading:
            return is_call(x.reading)
        return x.label == "call" and x.shape.full and x.call_p >= .2

    def is_me(self, tok, conf):
        return super().is_me(tok, conf) and (tok == self.my or tok not in self.engine.earlier)

    def reset(self, call, conf=0.0):
        super().reset(call, conf)
        if call is None and hasattr(self, "fmt"):       # retuned, or logged in N1MM
            self.runner = self.partner = None
            self.seen = {}
            self.advice = ("WAIT", "Listening for a callsign.", "wait")

    def calling(self, ev, call, conf, me, now, band):
        self.running, self.partner = me, None
        self.runner, self.runner_at = call, now
        if me:
            self.say(now, "YOU ARE CALLING CQ", "Wait for a callsign.", "wait")
            return
        self.seen[call] = self.seen.get(call, 0) + 1
        dupe = (call, band) in self.worked
        if call != self.call:
            self.reset(call, conf)
            ev.append(("call", call, conf, dupe, self.hint(call, conf)))
        self.conf = max(conf, self.conf, .95 if self.seen[call] >= 3 else 0)
        if dupe:
            self.say(now, "ALREADY WORKED", f"{call} is in your log. Find another station.", "wait")
        elif self.sure(call) or (self.conf >= .9 and self.seen[call] >= 2):
            self.say(now, "SEND YOUR CALL", f"{call} is calling CQ. Check that N1MM shows {call}, then press F4.", "go")
        else:
            self.say(now, "WAIT", f"Probably {call}. Waiting to hear it again to be sure.", "check")

    def caller(self, ev, call, conf, now, band):
        """A callsign on its own: somebody answering the station that called CQ."""
        self.partner = call
        if self.running:
            self.reset(call, conf)
            ev.append(("call", call, conf, (call, band) in self.worked, self.hint(call, conf)))
            if conf >= .9:
                self.say(now, "ANSWER THEM", f"{call} is calling you. Type {call}, then press F5 and F2.", "go")
            else:
                self.say(now, "NOT SURE", f"Someone is calling, maybe {call}. Press F8 to ask again.", "check")

    def answered(self, ev, call, conf, me, got, xc, missing, now, band):
        """An exchange sent to a named station."""
        if me:                                   # the station I called is answering me
            self.saw_me, self.running = now, False
            self.theirs_now(ev, self.call or self.runner, got, xc, missing, now, band, "press F2 to send yours, then log it")
            return
        self.partner, self.by_me = call, self.running
        if self.running:
            self.mine = show_fields(got)
            if call != self.call:
                self.reset(call, conf); self.mine = show_fields(got)
                ev.append(("call", call, conf, (call, band) in self.worked, self.hint(call, conf)))
            self.say(now, "WAIT", f"You answered {call}. Waiting for their exchange.", "wait")
        else:
            if self.runner and not missing:
                xc, note = self.told(self.runner, got, xc)
                ev.append(("heard", self.runner, show_fields(got), xc, note))
            who = self.runner or "They"
            self.say(now, "WAIT", f"{who} answered {call}, not you.", "wait")

    def reply(self, ev, got, xc, missing, now, band):
        """An exchange with no callsign in front: the reply of whoever was just addressed."""
        if self.running or (self.to_me and self.call and self.runner in (None, self.my)):
            self.theirs_now(ev, self.call or self.partner, got, xc, missing, now, band, "press F3 to thank them and log it")
        elif self.partner and not missing:
            xc, note = self.told(self.partner, got, xc)
            ev.append(("heard", self.partner, show_fields(got), xc, note))
            self.partner = None

    def theirs_now(self, ev, call, got, xc, missing, now, band, then):
        if not call:
            return
        if call != self.call:
            self.reset(call, .9)
        if not missing:
            xc, note = self.told(call, got, xc)
        else:
            xc, note = 0.0, ""
        text = show_fields(got)
        self.theirs = text
        ev.append(("exchange", call, text, xc))
        what = ", ".join(f"{PIECES[k]} {v}" for k, v in got if k != "rst") or "report 599"
        if missing:
            self.say(now, "ASK AGAIN", f"Missed their {' and '.join(PIECES[k] for k in missing)}. Press F8.", "check")
        elif xc < .8:
            self.say(now, "CHECK IT", f"{call} sent {what}{' (' + note + ')' if note else ''}. Not sure: press F8 to hear it again.", "check")
        else:
            self.say(now, "THEY ANSWERED YOU" if not self.running else "GOT IT", f"{call} sent {what}. Type it in, {then}.", "go")
        if not missing and not self.logged and not self.pending:
            self.pending = (now, band, xc, 0)
            self.mine = self.mine or self.sent

    def finished(self, ev, call, now):
        self.runner, self.runner_at, self.partner = call, now, None
        self.seen[call] = self.seen.get(call, 0) + 1
        if self.running or self.advice[2] != "wait":
            return
        if self.seen[call] >= 3 and call != self.my and (self.call, self.logged) != (call, True):
            if self.call != call:
                self.reset(call, .95)
            self.say(now, "SEND YOUR CALL", f"{call} is ready for the next caller. Check that N1MM shows {call}, then press F4.", "go")
        else:
            self.say(now, "WAIT", f"{call} is ready for the next caller. Waiting to hear the call again to be sure.", "wait")

    def chat(self, toks):
        """Pick out the facts people give in ordinary conversations."""
        out, w = [], [t.strip("=.,") for t, _ in toks]
        ends = {"", "ES", "HW", "HW?", "BK", "K", "KN", "RST", "UR", "NAME", "OP", "QTH", "RIG", "ANT", "WX", "PWR", "TU", "TNX", "MY", "HR", "SO"}
        for i, t in enumerate(w):
            if t in ("NAME", "OP", "QTH", "RIG", "ANT", "WX") and i + 1 < len(w):
                j = i + 1
                while j < len(w) and w[j] in ("IS", "HR", "HERE", t):
                    j += 1
                val = []
                while j < len(w) and w[j] not in ends and len(val) < (1 if t in ("NAME", "OP") else 3):
                    val.append(w[j]); j += 1
                    if toks[j - 1][0][-1:] in "=.,":
                        break
                if val and re.search(r"[A-Z]{2}", val[0]) and "?" not in val[0] and val[0] != "5NN":
                    out.append(("fact", {"OP": "name"}.get(t, t.lower() if t in ("NAME", "RIG", "ANT") else t), " ".join(val)))
        return out


def load_history(path):
    """An N1MM call history file: a line '!!Order!!,Call,Name,Exch1' names the columns."""
    out, cols = {}, ["Call", "Name", "Exch1"]
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            q = [v.strip() for v in line.strip().split(",")]
            if q[0].lower().startswith("!!order!!"):
                cols = [c for c in q[1:]]
            elif q[0] and q[0][0] not in "#!":
                d = {c.lower(): v.upper() for c, v in zip(cols, q)}
                vals = [d.get(c, "") for c in ("name", "exch1", "state", "sect", "cqzone") if d.get(c)]
                if d.get("call") and vals:
                    out[d["call"]] = " ".join(vals[:2])
    return out


def cmd_contests(a):
    print("Give the name on the left to --contest. Without it, the program goes by what follows CQ.\n")
    for k, (title, spec, _) in CONTESTS.items():
        print(f"{k:16} {title:46} " + ", ".join("/".join(PIECES[p] for p in q.rstrip('?').split('|')) + (" (sometimes)" if q.endswith('?') else "")
                                                for q in spec.split()))


class Overs:
    """Groups letters into bursts of sending, one group per signal."""
    def __init__(self, longest=None):
        self.open, self.longest = {}, longest    # longest: report a long passage in pieces

    def add(self, chars, frontier):
        for c, t, p, f in chars:
            if c != " " or f in self.open:
                self.open.setdefault(f, []).append((c, t, p))
        done = []
        for f, cs in list(self.open.items()):
            ts = [t for _, t, _ in cs]
            # Dot length from the letter timing; the longest letter plus a word gap is 26 dots.
            real = [(c, t) for c, t, _ in cs if c != " "]
            dits = [(t - u) / (DITS[c] + 3) for (_, u), (c, t) in zip(real, real[1:])]
            wait = 27 * float(np.median(dits)) + .1 if len(dits) > 1 else 1.5
            if frontier - ts[-1] > min(max(wait, .9), 2.2) or (
                    self.longest and len(cs) > self.longest and cs[-1][0] == " "):
                done.append((ts[-1], f, self.open.pop(f)))
        return [(f, cs, show(cs).strip()) for _, f, cs in sorted(done, key=lambda d: d[0]) if cs]


def last_words(d, overs):
    """Read out what is still in the decoder before it is cleared: a retune must not cost what was already heard."""
    if not overs.open and not any(k["n"] for k in d.tracks) and d.now() - d.t0 < 3:
        return []                                # the dial is still moving: only scraps
    end = d.now()
    got = overs.add(d.feed(np.zeros(0, np.float32), final=True), 1e9)
    d.cut = {f for f, cs, _ in got if end - cs[-1][1] < .6}      # broken off in mid word
    return got


def whole(toks, d, f):
    """The words fit to be judged as callsigns: not the stump of one that the dial cut short."""
    return toks[:-1] if f in d.cut else toks


class ContestLog:
    def __init__(self, base, mycall):
        self.csv, self.adi, self.my = base + ".csv", base + ".adi", mycall.upper()
        self.worked = set()
        if os.path.exists(self.csv):
            with open(self.csv, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))
            self.worked = {(q["call"], q["band"]) for q in self.rows}
        else:
            self.rows = []
            with open(self.csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["utc", "band", "mhz", "call", "sent", "received", "confidence", "dupe"])
            with open(self.adi, "w", encoding="utf-8") as f:
                f.write("Contest log from morse_ai\n<ADIF_VER:5>3.1.0 <PROGRAMID:8>morse_ai <EOH>\n")

    def add(self, call, sent, got, conf, dupe, band, mhz):
        now = time.gmtime()
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S", now), band, f"{mhz:.4f}" if mhz else "",
                                    call, sent, got, f"{conf:.0%}",
                                    "yes" if dupe else ""])
        q = dict(CALL=call, QSO_DATE=time.strftime("%Y%m%d", now), TIME_ON=time.strftime("%H%M%S", now),
                 MODE="CW", BAND=band, FREQ=f"{mhz:.5f}" if mhz else "", RST_SENT="599", RST_RCVD="599",
                 STX_STRING=sent, SRX_STRING=got, STATION_CALLSIGN=self.my)
        with open(self.adi, "a", encoding="utf-8") as f:
            f.write(" ".join(f"<{k}:{len(v)}>{v}" for k, v in q.items() if v) + " <EOR>\n")


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Morse AI live</title><link rel="icon" href="data:,">
<style>
:root{--bg:#0d1117;--panel:#151b23;--line:#2a323d;--text:#e8edf2;--dim:#8a96a3;--me:#f2b84b;--call:#6fd3a8;--warn:#ff8a70}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 "Segoe UI",system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:20px;align-items:center;padding:8px 16px;flex-wrap:wrap}
#freq{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
#status{color:var(--dim)}#status.bad{color:var(--warn);font-weight:600}
#lev{margin-left:auto;display:flex;gap:8px;align-items:center;color:var(--dim)}
#bar{width:120px;height:8px;background:var(--line)}#fill{height:100%;width:0;background:var(--call)}
#fall{position:relative;height:42vh;min-height:220px;border-block:1px solid var(--line)}
canvas{position:absolute;inset:0;width:100%;height:100%}
#do{display:flex;gap:18px;align-items:baseline;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
#do[hidden]{display:none}#dh{font-size:30px;line-height:1.2}#dd{font-size:20px}
#do.go{background:#14532d}#do.check{background:#5b3a06}#do.wait #dh{color:var(--dim)}
main{flex:1;min-height:0;display:grid;grid-template-columns:3fr 2fr}
main.multi #card{display:none}main.solo{grid-template-columns:1fr}main.solo #right{display:none}
section{padding:12px 16px;overflow:auto;min-height:0}
#right{border-left:1px solid var(--line);background:var(--panel)}
h2{font-size:13px;font-weight:600;color:var(--dim);margin:0 0 6px}
.sig{display:grid;grid-template-columns:70px 1fr;gap:12px;padding:5px 0;border-bottom:1px solid var(--line);align-items:baseline}
.hz{color:var(--dim);font-variant-numeric:tabular-nums}
.txt{font:20px/1.4 Consolas,"DejaVu Sans Mono",monospace;overflow-wrap:anywhere;min-height:1.4em}
.txt .lo{color:#d9b96c}.txt .un{color:#b98a7c;border-bottom:1px dotted #b98a7c}.txt .g{color:#7c8896}
#key{color:var(--dim);font-size:13px;margin:0 0 6px}#key .lo{color:#d9b96c}#key .un{color:#b98a7c;border-bottom:1px dotted #b98a7c}#key b{color:var(--text);font-weight:400}
main.solo .txt{font-size:26px}
#card{min-height:104px;padding-bottom:10px;margin-bottom:10px;border-bottom:1px solid var(--line)}
#who{font:600 40px/1.15 Consolas,"DejaVu Sans Mono",monospace;color:var(--call)}
#sent{font:24px/1.3 Consolas,"DejaVu Sans Mono",monospace}
#note{color:var(--dim)}#note.warn{color:var(--warn);font-weight:600}
#hist div{padding:3px 0;overflow-wrap:anywhere}#hist .hz{margin-right:10px}
#board{margin-bottom:14px}#board h3{font-size:13px;font-weight:600;margin:10px 0 4px}#board h3 i{font-style:normal;color:var(--dim);font-weight:400}
#board details{border-left:3px solid var(--k);padding:2px 0 2px 22px;margin:3px 0}#board summary{cursor:pointer;list-style-position:outside}
#board summary b{font:600 18px/1.3 Consolas,"DejaVu Sans Mono",monospace;color:var(--k);margin-right:10px}#board summary span{color:var(--dim)}
#board .confirmed{--k:#6fd3a8}#board .probable{--k:#f2b84b}#board .candidate{--k:#a9b4bf}#board .grid{--k:#7db7ff}
#board .candidate b{font-weight:400}#board table{border-spacing:0;font-size:14px;margin:4px 0 6px}#board td{padding:1px 12px 1px 0;vertical-align:top}
#board td:first-child{text-align:right;font-variant-numeric:tabular-nums}#board caption{text-align:left;color:var(--dim);padding-top:4px}
#sens{color:var(--dim)}#sens[hidden]{display:none}select{background:var(--panel);color:var(--text);border:1px solid var(--line);font:inherit;padding:3px 6px}
#hist .heard{color:var(--dim)}#hist .fix{text-decoration:underline dotted;text-underline-offset:4px;color:var(--call)}#hist .asheard{display:block;color:var(--dim);font-size:.85em}#hist .ev{color:var(--call)}#hist .info{color:var(--dim)}
</style></head><body>
<header><span id="freq"></span><span id="status">Connecting</span>
<label id="sens" hidden>Callsign sensitivity <select id="sel"><option value="aggressive">Aggressive</option><option value="balanced">Balanced</option><option value="strict">Strict</option></select></label>
<span id="lev">Audio level <span id="bar"><span id="fill" style="display:block"></span></span><span id="lvtxt"></span></span></header>
<div id="fall"><canvas id="w"></canvas><canvas id="o"></canvas></div>
<div id="do" hidden><b id="dh"></b><span id="dd"></span></div>
<main id="m"><section><h2>Copying now</h2><p id="key"><b>CLEAR</b> &nbsp;<span class="lo">probable</span> &nbsp;<span class="un">uncertain</span></p><div id="sigs"></div></section>
<section id="right"><div id="card"><h2>Station</h2><div id="who">&nbsp;</div><div id="sent"></div><div id="note"></div></div>
<div id="board" hidden><h2>Callsigns and grids. Select one to see why.</h2>
<div class="confirmed"><h3>Confirmed <i></i></h3><div id="b_confirmed"></div></div>
<div class="probable"><h3>Probable <i></i></h3><div id="b_probable"></div></div>
<div class="candidate"><h3>Unconfirmed <i></i></h3><div id="b_candidate"></div></div>
<div class="grid"><h3>Grid locators <i></i></h3><div id="b_grid"></div></div></div>
<h2>Finished lines</h2><div id="hist"></div></section></main>
<script>
const $=i=>document.getElementById(i),W=$('w'),O=$('o'),wc=W.getContext('2d'),oc=O.getContext('2d');
const PX=2,ROW=250/8000;let lo=300,hi=1200,bins=1,me='',rows=[],letters=[],ahead=[],sigs=[],tEnd=0,drawn=0,dpr=1;
// colour map: background, blue, teal, warm white
const map=[];for(let i=0;i<256;i++){const s=[[13,17,23],[24,52,92],[38,128,140],[240,214,150],[255,255,245]],x=i/255*4,k=Math.min(3,x|0),f=x-k;map.push(s[k].map((a,j)=>a+(s[k+1][j]-a)*f))}
function size(){dpr=devicePixelRatio||1;for(const c of [W,O]){c.width=c.clientWidth*dpr;c.height=c.clientHeight*dpr}wc.fillStyle='#0d1117';wc.fillRect(0,0,W.width,W.height)}
addEventListener('resize',size);size();
const y=f=>O.clientHeight*(1-(f-lo)/(hi-lo));
let tmp=document.createElement('canvas');tmp.width=1;
function paint(row){const w=PX*dpr|0;wc.drawImage(W,-w,0);if(tmp.height!=bins)tmp.height=bins;
 const c=tmp.getContext('2d'),im=c.createImageData(1,bins);
 for(let i=0;i<bins;i++){const m=map[row[bins-1-i]],k=i*4;im.data[k]=m[0];im.data[k+1]=m[1];im.data[k+2]=m[2];im.data[k+3]=255}
 c.putImageData(im,0,0);wc.imageSmoothingEnabled=true;wc.drawImage(tmp,0,0,1,bins,W.width-w,0,w,W.height)}
function overlay(){oc.setTransform(dpr,0,0,dpr,0,0);const w=O.clientWidth,h=O.clientHeight;oc.clearRect(0,0,w,h);
 oc.font='12px "Segoe UI",system-ui,sans-serif';oc.textBaseline='middle';oc.textAlign='left';
 for(let f=Math.ceil(lo/100)*100;f<hi;f+=100){if(f==lo)continue;oc.fillStyle='rgba(255,255,255,.06)';oc.fillRect(0,y(f),w,1);oc.fillStyle='#9aa6b2';oc.fillText(f+' Hz',6,y(f)-8)}
 oc.font='600 17px Consolas,"DejaVu Sans Mono",monospace';oc.textAlign='center';oc.lineWidth=4;oc.strokeStyle='rgba(8,11,15,.85)';
 const put=(l,g)=>{const x=w-(drawn-l[1])/ROW*PX-6;if(x<0||x>w)return;const yy=y(l[3])<34?y(l[3])+20:y(l[3])-20;oc.strokeText(l[0],x,yy);oc.fillStyle=g?'#8a96a3':l[2]<.7?'#c9b27c':'#fff';oc.fillText(l[0],x,yy)};
 letters=letters.filter(l=>w-(drawn-l[1])/ROW*PX>-20);letters.forEach(l=>put(l,false));ahead.forEach(l=>put(l,true))}
function frame(){let n=rows.length>40?rows.length:Math.min(rows.length,rows.length>12?4:2);for(;n--;){paint(rows.shift());drawn=tEnd-rows.length*ROW}
 overlay();requestAnimationFrame(frame)}
requestAnimationFrame(frame);
function sig(f){let s=sigs.find(s=>Math.abs(s.f-f)<=20);if(!s){s={f,chars:[],g:[],seen:0};s.el=document.createElement('div');s.el.className='sig';
 s.hz=document.createElement('span');s.hz.className='hz';s.tx=document.createElement('span');s.tx.className='txt';s.el.append(s.hz,s.tx);$('sigs').append(s.el);sigs.push(s)}return s}
function span(p,t,c){const e=document.createElement('span');e.textContent=t;if(c)e.className=c;p.append(e);return e}
function live(m){for(const l of m.chars){const s=sig(l[3]);const last=s.chars[s.chars.length-1];if(last&&l[1]-last[1]>2.5&&last[0]!=' ')s.chars.push([' ',l[1],1]);s.chars.push(l);s.seen=m.t}
 sigs.forEach(s=>s.g=[]);for(const l of ahead){const s=sig(l[3]);s.g.push(l[0]);s.seen=m.t}
 const solo=$('m').className=='solo',cap=solo?600:$('m').className?220:90;
 sigs=sigs.filter(s=>{if(m.t-s.seen>(solo?120:$('m').className?45:20)){s.el.remove();return false}return true});
 for(const s of sigs){s.chars=s.chars.slice(-cap);s.hz.textContent=Math.round(s.f)+' Hz';s.tx.textContent='';let run='',cl=null;
  for(const l of s.chars){const c=l[0]==' '||l[2]>=.7?'':l[2]>=.4?'lo':'un';if(c!==cl&&run){span(s.tx,run,cl);run=''}cl=c;run+=c?l[0].toLowerCase():l[0]}
  if(run)span(s.tx,run,cl);if(s.g.length)span(s.tx,s.g.join(''),'g')}}
function hist(cls,parts){const d=document.createElement('div');if(cls)d.className=cls;parts.forEach(p=>span(d,p[0],p[1]));$('hist').prepend(d);while($('hist').children.length>200)$('hist').lastChild.remove()}
function note(t,w){$('note').textContent=t;$('note').className=w?'warn':''}
const items=new Map();
function table(d,cap,rows){const t=document.createElement('table'),c=t.createCaption();c.textContent=cap;for(const [v,w] of rows){const r=t.insertRow();r.insertCell().textContent=(v>0?'+':v<0?'\u2212':'')+Math.abs(v).toFixed(1);r.insertCell().textContent=w}d.append(t)}
function tally(){for(const k of ['confirmed','probable','candidate','grid']){const b=$('b_'+k);b.parentNode.hidden=!b.children.length;b.previousElementSibling.querySelector('i').textContent=b.children.length}$('board').hidden=!items.size}
function verdict(m){const key=m.what+m.text,old=items.get(key);if(m.level=='withdrawn'||!m.shown){if(old){old.remove();items.delete(key)}return tally()}
 const d=old||document.createElement('details'),box=$('b_'+(m.what=='grid'?'grid':m.level));d.textContent='';
 const s=document.createElement('summary'),pc=Math.min(99,Math.round(m.p*100))+'%';span(s,m.text).outerHTML='<b></b>';s.firstChild.textContent=m.text;
 let t=pc+(m.what=='grid'?(m.level=='candidate'?', unconfirmed':''):(m.role?', '+m.role:'')+', heard '+m.count+(m.count==1?' time':' times'));
 if(m.partial)t+=', incomplete';if(m.part_of)t+=', maybe '+m.part_of;if(m.ambiguous)t+=', call or grid';span(s,t);d.append(s);
 table(d,'As a '+(m.what=='grid'?'grid locator ':'callsign ')+pc,m.evidence);if(m.rival.length)table(d,'As a '+(m.what=='grid'?'callsign ':'grid locator ')+Math.round(m.other*100)+'%',m.rival);
 if(m.copies)table(d,'Put together from '+m.copies+' copies',[]);if(m.raw!=m.text)table(d,'Decoded as '+m.raw,[]);
 if(!old||old.parentNode!=box)box.prepend(d);items.set(key,d);while(box.children.length>40){const z=box.lastChild;for(const [k,v] of items)if(v==z)items.delete(k);z.remove()}tally()}
$('sel').onchange=e=>fetch('/sensitivity',{method:'POST',headers:{'Content-Type':'text/plain'},body:e.target.value}).catch(()=>{});
const on={
 verdict,sensitivity(m){$('sel').value=m.level},
 hello(m){items.forEach(d=>d.remove());items.clear();tally();$('sens').hidden=!m.sensitivity;if(m.sensitivity)$('sel').value=m.sensitivity;lo=m.lo;hi=m.hi;bins=m.bins;me=m.call;$('m').className=m.contest?'':m.single?'solo':'multi';$('hist').textContent='';$('sigs').textContent='';sigs=[];letters=[];ahead=[];$('status').textContent=m.source;$('status').className=''},
 block(m){tEnd=m.t;const b=atob(m.rows);for(let i=0;i<b.length;i+=bins)rows.push(Uint8Array.from(b.slice(i,i+bins),c=>c.charCodeAt(0)));
  if(!drawn||drawn>m.t)drawn=m.t;ahead=m.ahead;letters.push(...m.chars.filter(c=>c[0]!=' '));live(m);
  $('fill').style.width=Math.max(0,Math.min(100,(m.level+60)/60*100))+'%';const clip=m.level>-1,none=m.level<-75;
  $('fill').style.background=clip?'var(--warn)':'';$('lvtxt').textContent=clip?'too loud':none?'no sound':''},
 line(m){hist('',[[m.time,'hz'],[m.hz+' Hz','hz'],...(m.words?m.words.flatMap((w,i)=>[...(i?[[' ']]:[]),w[1]?[w[0],'fix']:[w[0]]]):[[m.text]]),...(m.heard?[['   '+m.heard,'heard']]:[]),...(m.words?[['heard: '+m.text,'asheard']]:[])])},
 call(m){$('who').textContent=m.call;$('sent').textContent='';note(Math.round(m.conf*100)+'% sure'+(m.dupe?', worked before':'')+(m.hint?', '+m.hint:''),m.dupe||m.conf<.9)},
 exchange(m){$('who').textContent=m.call;$('sent').textContent=m.got||'?';note(m.got?Math.round(m.conf*100)+'% sure':'exchange missed',!m.got||m.conf<.9)},
 clear(){$('who').textContent='\u00a0';$('sent').textContent='';note('')},
 logged(m){hist('ev',[[m.text]])},info(m){hist('info',[[m.text]])},
 do(m){$('do').hidden=false;$('do').className=m.level;$('dh').textContent=m.head;$('dd').textContent=m.detail},
 freq(m){$('freq').textContent=m.mhz.toFixed(4)+' MHz'},
 retune(){for(const [k,d] of items)if(d.parentNode.id!='b_confirmed'){d.remove();items.delete(k)}tally();sigs.forEach(s=>s.el.remove());sigs=[];ahead=[];letters=[]}};
const es=new EventSource('/events');es.onmessage=e=>{const m=JSON.parse(e.data);on[m.kind](m)};
es.onerror=()=>{$('status').textContent='Decoder stopped. This page reconnects when it runs again.';$('status').className='bad'};
</script></body></html>
'''


class LiveView:
    """The --window display: a page in your browser, served to this computer only."""
    NFFT, HOP = 1024, 250

    def __init__(self, a, source, contest=False, single=False):
        import http.server, webbrowser
        self.lo, self.hi = a.low, a.high
        f = np.fft.rfftfreq(self.NFFT, 1 / AUDIO_FS)
        self.pick = np.nonzero((f >= a.low) & (f <= a.high))[0]
        self.tail, self.floor = np.zeros(512, np.float32), None
        self.win = np.hanning(512)
        self.lock, self.clients, self.past = threading.Lock(), [], []
        self.hello = dict(kind="hello", lo=a.low, hi=a.high, bins=len(self.pick), source=source,
                          contest=contest, single=single, call=getattr(a, "call", "").upper())
        self.mhz, self.want, self.board = None, None, {}
        self.hello["sensitivity"] = a.engine.set.name if getattr(a, "engine", None) else ""
        view = self

        share = getattr(a, "share_window", False)

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def welcome(self):
                """This computer always; with --share-window also others on the home network, by number only."""
                host = self.headers.get("Host", "").rsplit(":", 1)[0]
                if host in ("127.0.0.1", "localhost"):
                    return True
                try:
                    ipaddress.IPv4Address(host)
                    return share and ipaddress.ip_address(self.client_address[0]).is_private
                except ValueError:
                    return False

            def log_message(self, *args):
                pass

            def do_GET(self):
                if not self.welcome() or self.path not in ("/", "/events"):
                    return self.send_error(404)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                if self.path == "/":
                    body = PAGE.encode()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                q = queue.Queue(1000)
                with view.lock:
                    for m in [view.hello] + ([view.mhz] if view.mhz else []) + view.past + list(view.board.values()):
                        q.put_nowait(json.dumps(m))
                    view.clients.append(q)
                try:
                    while True:
                        m = q.get()
                        if m is None:
                            return
                        self.wfile.write(f"data: {m}\n\n".encode())
                        self.wfile.flush()
                except OSError:                  # the page was closed
                    pass
                finally:
                    with view.lock:
                        if q in view.clients:
                            view.clients.remove(q)

            def do_POST(self):
                """The sensitivity menu. Only this page may use it."""
                host = self.headers.get("Host", "")
                self.close_connection = True
                n = self.headers.get("Content-Length", "")
                if not self.welcome() or self.path != "/sensitivity" \
                        or self.headers.get("Origin") != f"http://{host}" or not n.isdigit() or int(n) > 100:
                    return self.send_error(404)
                level = self.rfile.read(int(n)).decode("ascii", "ignore")
                if level not in SENSITIVITY:
                    return self.send_error(400)
                view.want = level                # taken up by the main loop
                self.send_response(204)
                self.end_headers()

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = os.name != "nt"

        for port in (a.window_port, 0):
            try:
                self.server = Server(("0.0.0.0" if share else "127.0.0.1", port), Handler)
                break
            except OSError:
                if not port:
                    raise
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        print(f"Live window: {self.url}")
        if share:
            try:
                cards = socket.gethostbyname_ex(socket.gethostname())[2]
            except OSError:
                cards = []
            port = self.server.server_address[1]
            cards = [ip for ip in cards if not ip.startswith("127.")] or ["(this computer's IPv4 address, from ipconfig)"]
            print("From another computer on your network:  " + "  or  ".join(f"http://{ip}:{port}/" for ip in cards)
                  + "\nIf it does not open there, allow Python through Windows Firewall on this computer.")
        try:
            webbrowser.open(self.url)
        except Exception:
            pass                                 # no browser: the address is printed above

    def send(self, kind, keep=True, **m):
        m["kind"] = kind
        text = json.dumps(m)
        with self.lock:
            if kind == "freq":
                self.mhz = m
            elif kind == "verdict":
                self.board.pop((m["what"], m["text"]), None)
                if m["level"] != "withdrawn":
                    self.board[m["what"], m["text"]] = m
                while len(self.board) > 200:
                    self.board.pop(next(iter(self.board)))
            elif kind == "retune":
                self.board = {k: v for k, v in self.board.items() if v["level"] == "confirmed" and v["what"] == "call"}
            elif keep:
                self.past = (self.past + [m])[-60:]
            for q in list(self.clients):
                try:
                    q.put_nowait(text)
                except queue.Full:               # page asleep in the background: drop it, it reconnects
                    self.clients.remove(q)
                    while not q.empty():
                        q.get_nowait()
                    q.put_nowait(None)

    def block(self, x, d, chars):
        """One block of audio with whatever has just been decoded."""
        y = np.concatenate([self.tail, x])
        n = (len(y) - 512) // self.HOP
        fr = np.lib.stride_tricks.sliding_window_view(y, 512)[self.HOP:self.HOP * n + 1:self.HOP] * self.win
        self.tail = y[self.HOP * n:]
        db = 10 * np.log10(np.abs(np.fft.rfft(fr, self.NFFT)[:, self.pick]) ** 2 + 1e-9)
        level = float(20 * np.log10(np.abs(x).max() + 1e-9)) if len(x) else -99.0
        if len(db):
            mid = float(np.percentile(db, 65))      # part of the picture may be outside the radio's filter
            self.floor = mid if self.floor is None else .95 * self.floor + .05 * mid
            db = np.clip((db - self.floor + 1) * 8, 0, 255).astype(np.uint8)
        tidy = lambda cs: [[c, round(t, 2), round(p, 2), round(f, 1)] for c, t, p, f in cs]
        self.send("block", False, t=round(d.now(), 3), rows=base64.b64encode(db.tobytes()).decode(),
                  level=round(level, 1), chars=tidy(chars), ahead=tidy(d.ahead))

    def close(self):
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
        time.sleep(.2)
        self.server.shutdown()


def open_input(a):
    """The sound card, with the original audio going to the archive unless --no-archive was given."""
    sd = get_sounddevice()
    inp = AudioInput(sd, a.device, AUDIO_FS, LoudestChannel(), input_channels)
    if not a.no_archive:
        reg = Registry(a.model).adopt()
        try:
            inp.archive = Archive(a.archive, a.archive_gb, dict(
                inp.describe(), receiver=getattr(a, "radio", "") or "not stated", receiver_filter_hz=getattr(a, "filter", 500), program=VERSION,
                network=reg["id"], network_sha256=reg["sha256"][:12],
                settings=dict(delay=a.delay, low=a.low, high=a.high, show=a.show)), say=lambda m: print(m, flush=True))
        except OSError as e:
            print(f"Not recording: {e}")
        else:
            print(f"Recording the original audio in {a.archive}: {inp.archive.used / 1e9:.1f} of at most {a.archive_gb:g} GB used."
                  + ("" if soundfile_ready() else "  For files a quarter of the size:  pip install soundfile"))
    if inp.api == "MME":
        print("Note: this input goes through Windows' oldest sound system (MME), which may alter the audio slightly. The devices\n"
              "command also lists the same input under WASAPI; its number is the better choice if it works for you.")
    return inp


def soundfile_ready():
    import recorder
    return recorder.soundfile is not None


def audio_source(a, inp, what):
    """Yield audio at AUDIO_FS from the sound card until Ctrl+C."""
    print(f"{what} {inp.name} on {DEV}. Ctrl+C stops.\n")
    quiet = 0.0
    with inp:
        for x in inp.blocks():
            was, quiet = quiet, quiet + len(x) / AUDIO_FS if np.abs(x).max() < 1e-4 else 0.0
            if was < 10 <= quiet:
                print(NO_SOUND)
            yield x


def closing_report(inp):
    if inp.archive:
        ppm = inp.clock_error()
        if ppm is not None:
            inp.archive.event("clock", None, error_ppm=ppm)
        inp.archive.close()
        print(f"Original audio saved: {inp.archive.used / 1e9:.2f} GB in {inp.archive.folder}")
    if inp.gaps or inp.reopened or inp.clipped:
        print(f"Audio problems: {inp.gaps} interruptions, {inp.reopened} reconnections, {inp.clipped} overloaded samples")


def make_engine(a, calls=()):
    """The callsign judge, with every list that can be found."""
    try:
        engine = Classifier(Settings(a.sensitivity, a.config))
        db = engine.db
        if os.path.isdir(a.lists):
            db.add_folder(a.lists)
        for p in calls:
            if os.path.exists(p):
                db.add_calls(p)
            else:                                # helpful, but no reason not to start
                print(f"{p} was not found, so it is not used. Put it in {a.lists} and it is picked up by itself.")
        for p in a.patterns or ():
            db.add_patterns(p)
        for p in a.watch or ():
            db.add_watch(p)
    except (OSError, ValueError, sqlite3.DatabaseError) as e:
        sys.exit(f"Callsign lists: {e}")
    print(f"Callsign sensitivity: {engine.set.name}. Lists: {'; '.join(db.sources) or 'none, so calls are judged by context and repeats'}")
    return engine


def keying(text):
    """Units of key-down time and of all time in this text."""
    on = sum(1 if e == "." else 3 for c in text if c != " " for e in MORSE.get(c, ""))
    whole = sum(DITS[c] + 3 for c in text if c in DITS and c != " ") + 4 * text.strip().count(" ") - 3
    return on, max(1, whole)


def measure(d, cs, hz):
    """Speed and signal-to-noise of one burst: wpm, and dB in 2500 Hz and in 500 Hz. What cannot be measured is left out."""
    text = "".join(c for c, _, _ in cs).strip()
    real, out = [(c, t) for c, t, _ in cs if c != " "], {}
    gaps = [(t - u) / (DITS[c] + 3) for (_, u), (c, t) in zip(real, real[1:]) if t > u]
    if len(gaps) >= 4:
        out["wpm"] = round(1.2 / float(np.median(gaps)))
    x = d.buf[max(0, int((cs[0][1] - d.t0 - .2) * AUDIO_FS)):max(0, int((cs[-1][1] - d.t0 + .2) * AUDIO_FS))]
    on, whole = keying(text)
    got = measure_snr(x, AUDIO_FS, hz, on / whole) if len(real) >= 5 else None
    if got:
        out["snr_2500"], out["snr_500"] = got
    return out


def trouble(what):
    """A fault in understanding one line must not stop reception: note it and carry on."""
    import traceback
    if trouble.count < 20:
        with open(os.path.join(HERE, "errors.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} version {VERSION}: {what}\n{traceback.format_exc()}")
        print("[a fault was noted in errors.txt and that line skipped. Decoding goes on. Please send that file along.]", flush=True)
    trouble.count += 1


trouble.count = 0


class Repeats:
    """Runs the combiner on each finished burst and puts what it finds beside the decoded words."""
    def __init__(self, on=True):
        self.on, self.all, self.found = on, combine.Repeats(C2I, FRAME_S), []

    def reset(self):
        self.all.reset()

    def __call__(self, words, cs, hz, track):
        self.found = []
        if not (self.on and track and track.get("post")):
            return words
        try:
            self.found = [q for q in self.all.add(hz, cs, track["post"]) if q[2] != q[3] and q[4] >= .6]
            return combine.attach(words, self.found, lambda t, c, best, p, n: Word(t, c, best, p, n))
        except Exception:
            trouble("combining repeats")
            return words


def say_readings(words):
    return ", ".join(f"{w.text} is {w.reading} from {w.copies} copies" if w.copies else f"{w.text} maybe {w.reading}" for w in words if w.reading)


class Judge:
    """Shows the callsign verdicts, and keeps the untouched text and the spots on file."""
    def __init__(self, a, engine, view=None, d=None):
        self.engine, self.view, self.why, self.a, self.d, self.unread = engine, view, a.explain, a, d, {}
        self.raw = open(a.raw, "a", encoding="utf-8") if a.raw else None
        self.spot = open(a.spots, "a", encoding="utf-8") if a.spots else None
        self.spotted = {}

    def heard(self, cs, hz, mhz=0.0, note="", found=()):
        """Every burst exactly as decoded, including those left off the screen."""
        if self.raw:
            self.raw.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), hz=round(hz), mhz=round(mhz, 5),
                                           text="".join(c for c, _, _ in cs), sure=[round(float(p), 2) for _, _, p in cs],
                                           **({"note": note} if note else {}))) + "\n")
            self.raw.flush()
        try:
            self.keep(cs, hz, note, found)
        except Exception:
            trouble("notes for the recording")

    def keep(self, cs, hz, note, found=()):
        inp = getattr(self.a, "input", None)
        if inp and inp.archive:
            shift = inp.end - self.d.now()       # from the decoder's clock to the recording's
            info = measure(self.d, cs, hz)
            real = [p for c, _, p in cs if c != " "]
            inp.archive.signal(cs[0][1] + shift, cs[-1][1] + shift, hz=round(hz), text="".join(c for c, _, _ in cs).strip(),
                               sure=[round(float(p), 2) for _, _, p in cs], doubtful=bool(real) and min(real) < .7, **info,
                               **({"combined": [dict(decoded=q[2], combined=q[3], sure=round(q[4], 2), copies=q[5]) for q in found]} if found else {}),
                               **({"note": note} if note else {}))

    def missed(self):
        """Notes in the recording where a steady tone is present that nothing could be read from."""
        inp = getattr(self.a, "input", None)
        if not (inp and inp.archive):
            return
        for f in self.d.unread:
            k = next((k for k in self.unread if abs(k - f) < 15), round(f))
            n, last, _ = self.unread.get(k, (0, 0, 0))
            now = self.d.now()
            if now - last > 60:
                n = 0
            self.unread[k] = (n + 1, now, f)
            if n + 1 == 16:                      # some eight seconds of it
                inp.archive.event("unread tone", inp.end - 8, hz=round(f))

    def show(self, mhz=0.0):
        self.missed()
        if self.view and self.view.want:
            self.engine.choose(self.view.want)
            self.view.send("sensitivity", False, level=self.view.want)
            self.view.hello["sensitivity"], self.view.want = self.view.want, None
            print(f"      Callsign sensitivity: {self.engine.set.name}")
        for r in self.engine.changes():
            if self.view:
                best = self.engine.result(r.text, r.kind)        # the strongest copy, if heard on two pitches
                d = (best or r).as_dict()
                d["what"] = d.pop("kind")
                self.view.send("verdict", False, **d)
            if r.quiet or not r.shown or (r.level == "withdrawn" and r.was == "candidate"):
                continue
            print(f"      {headline(r)}", flush=True)
            if self.why:
                print(explain(r, "        "))
        for r in self.engine.spots() if self.spot else ():
            key = r.text, round(mhz * 1000)      # once per station and frequency in ten minutes, as skimmers do
            if time.time() - self.spotted.get(key, -1e9) > 600:
                self.spotted[key] = time.time()
                self.spot.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z,{r.text},{mhz * 1000:.1f},{r.pitch:.0f},{r.p:.3f}\n")
                self.spot.flush()

    def close(self):
        for f in (self.raw, self.spot):
            if f:
                f.close()


def cmd_classify(a):
    """Try the callsign rules on typed text. Each part in quotes is one burst of sending."""
    if a.contest and a.contest not in CONTESTS:
        sys.exit(f"Don't know '{a.contest}'. Run  python morse_ai.py contests  to see the list.")
    engine = make_engine(a, a.calls or ())
    engine.expect = Format(a.contest).kinds if a.contest else set()
    for i, text in enumerate(a.text):
        engine.feed([(w.upper(), .5 if re.search(r"[a-z]", w) else .95) for w in text.split()], i * 4.0)
        print(f"\nDecoded: {text}")
    for r in sorted(engine.results.values(), key=lambda r: (r.kind, -RANK[r.level], -r.p)):
        print(f"{headline(r)}\n{explain(r)}")


def cmd_models(a):
    """List the networks, test them, and choose which one decodes."""
    reg = Registry(a.model)
    here = reg.adopt()
    try:
        if a.action == "list":
            for m in reg.data["models"]:
                best = m["scores"][-1] if m["scores"] else None
                print(f"{'>' if m['id'] == here['id'] else ' '} {m['id']:5} {m['added']}  {m['origin']}"
                      + (f", from {m['parent']}" if m["parent"] else "")
                      + (f"\n        {best['set']}: {best['summary']}" if best else "\n        not tested yet"))
            print("\n> marks the one in use.")
        elif a.action == "test":
            import bench
            bench.compare(reg, here["id"], a.names[0] if a.names else here["id"], quick=a.quick)
        elif a.action == "air":                  # every network, or those named, on real contests
            exam = airtest.AirExam()
            print(f"{len(exam.text)} pieces of real contests, {exam.length.sum()} letters\n          all   clear   weak or crowded   no mistake")
            for m in [reg.find(n) for n in a.names] or reg.data["models"]:
                net = load_model(reg.file(m))
                r = exam.summary(exam.errors(lambda x: read_batch(net, x)))
                print(f"{'>' if m['id'] == here['id'] else ' '} {m['id']:5}{r['all']:7.1%}{r['clear']:8.1%}{r['hard']:12.1%}{r['perfect']:16.0%}", flush=True)
        elif a.action == "shadow":               # both read the same recordings; only the difference is shown
            if len(a.names) < 2:
                sys.exit("Usage: models shadow m2 recording.flac [more recordings]")
            shadow(reg, here, reg.find(a.names[0]), a.names[1:], a)
        elif a.action == "use":
            m = reg.find(a.names[0]) if a.names else sys.exit("Which one? For example: models use m2")
            import bench
            ok, why = bench.verdict(reg, here["id"], m["id"])
            if not ok and not a.force:
                sys.exit(f"Not changed: {why}\nAdd --force to use it anyway.")
            old, new = reg.use(m["id"], "forced" if not ok else why)
            print(f"Now using {new['id']} instead of {old['id']}. To go back:  python morse_ai.py models rollback")
        elif a.action == "rollback":
            old, new = reg.rollback()
            print(f"Back to {new['id']} (was {old['id']}).")
    except ValueError as e:
        sys.exit(str(e))


def shadow(reg, here, other, files, a):
    nets = [(m["id"], load_model(reg.file(m))) for m in (here, other)]
    for path in files:
        x = read_wav(path)
        print(f"\n{os.path.basename(path)}, {len(x) / AUDIO_FS:.0f} seconds. There is no known text, so a difference is only a difference.")
        for name, net in nets:
            d, overs = MultiDecoder(net, None, a.low, a.high, 2.0), Overs(45)
            for i in range(0, len(x) + 2000, 2000):
                last = i >= len(x)
                new = d.feed(x[i:i + 2000] if not last else np.zeros(0), final=last)
                for f, cs, text in overs.add(new, 1e9 if last else d.done):
                    if len(text) > 1:
                        print(f"  {name:5} {cs[0][1]:7.1f} s {f:5.0f} Hz  {text}")


def cmd_contest(a):
    if not is_call(a.call.upper()):
        sys.exit(f"'{a.call}' does not look like a callsign.")
    known, path = (), a.calls or find_call_list()
    if path:
        known = path if isinstance(path, list) else [path]
    a.engine = engine = make_engine(a, known)
    known = engine.db.calls
    book = CallBook(known | engine.db.watch) if known else None
    if not book:
        print("No call list found. Accuracy on weak callsigns is much better with one: use --calls MASTER.SCP")
    log = None if a.n1mm else ContestLog(a.log, a.call)      # N1MM keeps the log itself
    if a.contest != "auto" and a.contest not in CONTESTS:
        sys.exit(f"Don't know '{a.contest}'. Run  python morse_ai.py contests  to see the list.")
    c = ContestX(a.call, a.contest, a.sent, known, log.worked if log else (), a.n1mm,
                 load_history(a.history) if a.history else None, engine)
    print(f"Exchange: {c.fmt.title if a.contest != 'auto' else 'chosen by what follows CQ (or use --contest)'}"
          + (f", {len(c.history)} stations in the call history" if a.history else ""))
    if book:
        book.recent[a.call.upper()] = 1
    radio = N1MM(a.n1mm_port, a.n1mm_group) if a.n1mm else None
    if c.serial and log:
        c.serial = len(log.rows) + 1
        print(f"Your next number: {c.serial:03d}")
    link = RigLink(a.rig) if a.rig else None
    total = len(log.rows) if log else 0
    d, overs = MultiDecoder(load_model(a.model), None, a.low, a.high, a.delay), Overs()
    mhz, said, clear, a.input, repeats = 0.0, None, {}, None, Repeats(not a.no_combine)
    view = LiveView(a, f"{a.call.upper()} contest mode" + (f", replaying {os.path.basename(a.wav)}" if a.wav else ""),
                    True) if a.window else None
    judge, d.strict = Judge(a, engine, view, d), a.show == "probable"
    if view and DEV.type == "cuda":
        d.STEP = 0.25

    def tell(kind, **m):
        if view:
            view.send(kind, **m)

    def watch():
        """Follow N1MM: a retune clears the old station, a typed call becomes the one we expect."""
        for e in radio.poll():
            if e[0] == "freq":
                finish()
                if a.input and a.input.archive:
                    a.input.archive.event("frequency", a.input.end, mhz=e[1], source="N1MM")
                print(f"--- {e[1]:.4f} MHz")
                tell("freq", mhz=e[1])
                tell("retune")
                tell("clear")
                d.reset()
                d.tracks, overs.open = [], {}
                c.reset(None)
                engine.retune()
                repeats.reset()
            elif e[0] == "lookup" and is_call(e[1]):
                engine.enter(e[1])
                if book:
                    book.recent[e[1]] = 1
                if c.call != e[1]:
                    c.reset(e[1], 1.0)
                    tell("call", call=e[1], conf=1.0, dupe=(e[1], band_of(radio.freq)) in c.worked, hint="from N1MM")
            elif e[0] == "logged":
                c.worked.add((e[1], e[2]))
                c.reset(None)
                tell("logged", text=f"Logged in N1MM: {e[1]}")
                tell("clear")

    def report(events, mhz):
        nonlocal total
        for e in events:
            if e[0] == "note":
                print(f"      ... {e[1]}")
                tell("info", text=e[1])
                continue
            if e[0] == "contest":
                print(f"      === {e[1]}")
                tell("info", text=f"Now reading: {e[1]}")
                continue
            if e[0] in ("heard", "fact"):        # what other people are telling each other
                text = f"{e[1]} sends {e[2]}" + (f"  ({e[4]})" if e[4] else "" if e[3] >= .8 else "  (unsure)") \
                    if e[0] == "heard" else f"{e[1]}: {e[2]}"
                print(f"      ... {text}")
                tell("info", text=text)
                continue
            if e[0] == "call":
                tell("call", call=e[1], conf=e[2], dupe=bool(e[3]), hint=e[4].strip())
                print(f"      >>> {e[1]}  ({e[2]:.0%})" + ("  WORKED BEFORE" if e[3] else "") + e[4])
            elif e[0] == "exchange":
                tell("exchange", call=e[1], got=e[2], conf=e[3])
                print(f"      >>> {e[1]} sent you: {e[2] or '(exchange missed)'}  ({e[3]:.0%})")
            elif log:
                log.add(*e[1:], band_of(mhz) or a.band, mhz)
                total += 1
                tell("logged", text=f"Logged {total}: {e[1]}  sent {e[2]}  received {e[3] or '?'}"
                     + ("  (check this one)" if e[4] < .9 else ""))
                print(f"      *** LOGGED {total}: {e[1]}  sent {e[2]}  received {e[3] or '?'}"
                      + ("  CHECK THIS ONE" if e[4] < .9 else "") + ("  DUPE" if e[5] else "")
                      + (f"   next number {c.serial:03d}" if c.serial else ""), flush=True)
    def hear(heard):
        """Everything done with finished bursts of sending."""
        nonlocal mhz
        for f, cs, text in heard:
            track = next((k for k in d.tracks if k["f"] == f), None)
            repeats([], cs, f, track)
            judge.heard(cs, f, mhz, found=repeats.found)
            if len(text) < 2 and not c.pending:
                continue
            if book:                         # confirmed on the air: it is real, listed or not
                book.recent.update({w: 1 for w in engine.earlier})
                for word in text.split():
                    if is_call(word) and word == word.upper():      # lowercase letters are doubtful
                        clear[word] = clear.get(word, 0) + 1
                        if clear[word] >= 2:
                            book.recent[word] = 1
            try:
                toks = refine(cs, track, book, a.numbers)
            except Exception:
                trouble(f"second look at {text!r}")
                toks = [Word(w.upper(), .5) for w in text.split()]
            if repeats.found:
                toks = combine.attach(toks, repeats.found, lambda t, c, best, p, n: Word(t, c, best, p, n))
            again = say_readings(toks)
            print(f"{time.strftime('%H:%M:%S')} {f:5.0f} Hz  {text}" + (f"      ({again})" if again else ""), flush=True)
            tell("line", time=time.strftime("%H:%M:%S"), hz=round(f), text=text, heard=again)
            mhz = link.mhz() if link else mhz    # when finishing, still the old frequency
            if link and mhz:
                tell("freq", mhz=mhz)
            try:
                report(c.over(whole(toks, d, f), d.done, band_of(mhz) or a.band, f), mhz)
            except Exception:
                trouble(f"contest logic on {[tuple(w) for w in toks]}")

    def finish():
        """Before a retune or at the end: read and show what is still in the buffer."""
        try:
            left = last_words(d, overs)
            if left:
                hear(left)
                judge.show(mhz)
        except Exception:
            trouble("finishing the last words")
        d.cut = set()

    if a.wav:
        w = read_wav(a.wav)

        def replay():
            start = time.time()
            for i in range(0, len(w), 2000):
                if view:                         # at the speed it was recorded, to watch
                    time.sleep(max(0, start + (i + 2000) / AUDIO_FS - time.time()))
                yield w[i:i + 2000]
        source = replay()
    else:
        a.input = open_input(a)
        source = audio_source(a, a.input, "Contest mode, listening to")
    try:
        for x in source:
            if radio:
                watch()
                mhz = radio.freq
            new = d.feed(x)
            if view:
                view.block(x, d, new)
            heard = overs.add(new, d.done)
            hear(heard)
            try:
                judge.show(mhz)
            except Exception:
                trouble("showing callsigns")
            report(c.settle(d.done), mhz)
            now_do = c.coach(d.done)
            if now_do != said:
                said = now_do
                print(f"      [{now_do[0]}] {now_do[1]}", flush=True)
                tell("do", head=now_do[0], detail=now_do[1], level=now_do[2])
    except KeyboardInterrupt:
        pass
    finally:
        finish()
        judge.close()
        if a.input:
            closing_report(a.input)
    report(c.settle(d.done, True), mhz)
    if view:
        view.close()
    if log:
        print(f"\n{total} contacts in {log.csv} and {log.adi}")


def cmd_eartest(a):
    """Same weak signals for you and for the decoder. Scores both."""
    rng = np.random.default_rng(a.seed)
    sd = get_sounddevice()
    d_model = load_model(a.model)
    L, D = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
    levels = [float(v) for v in a.snr.split(",")]
    res = {v: [0, 0, 0] for v in levels}
    print(f"{a.count} signals at {a.wpm:g} WPM. Listen, type what you hear, press Enter. "
          "Type ? to hear one again (once).\n")
    pick = lambda s, k: "".join(s[i] for i in rng.integers(len(s), size=k))
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    for n in range(a.count):
        snr = levels[n % len(levels)]
        if a.groups:
            text = pick(L, 5) + " " + pick(L, 5)
        else:
            text = f"{pick('KNWGF', 1)}{pick(D, 1)}{pick(L, 3)} 5NN {rng.integers(1, 100):02d}"
        x = simulate_audio(text, snr, a.wpm, a.tone or 600, int(rng.integers(1 << 30)))
        x = sps.sosfilt(sps.butter(4, [350, 850], "band", fs=AUDIO_FS, output="sos"), x)
        x = (x / np.abs(x).max() * .5).astype(np.float32)
        for again in (True, False):
            sd.play(x, AUDIO_FS, device=dev)
            sd.wait()
            you = input(f"{n + 1:2d}. you heard: ")
            if you.strip() != "?" or not again:
                break
        ai = "".join(c[0] for c in Decoder(d_model, a.tone, a.low, a.high).feed(x, final=True))
        key = text.replace(" ", "")
        flat = lambda t: clean(t).replace(" ", "")
        r = res[snr]
        r[0] += len(key)
        r[1] += min(len(key), edit_distance(flat(you), key))
        r[2] += min(len(key), edit_distance(flat(ai), key))
        print(f"    sent {text}   decoder {ai.strip() or '(nothing)'}   ({snr:g} dB)")
    print("\n   SNR    you   decoder   (share of characters right)")
    for v, (n, y, m) in res.items():
        if n:
            print(f"{v:6g}   {1 - y / n:4.0%}   {1 - m / n:4.0%}")


def cmd_listen(a):
    single = a.single or a.tone
    d, _ = make_decoder(a) if single else MultiDecoder(load_model(a.model), None, a.low, a.high, a.delay), None
    overs, spaced = Overs(45), WordSplitter()
    a.engine = engine = None if single else make_engine(a, a.calls or [p for p in [find_call_list()] if p])
    learner = None
    if a.learn:
        print("--learn no longer trains while you listen: that taught the network its own mistakes. The clips are still\n"
              "saved, marked as unverified. For training use --master, which works from signals whose text is known.")
    a.collect = a.collect or a.master or a.learn
    trainer = None
    if a.collect:
        learner = Learner(d.model, a.model, a.folder, lambda m: print(f"\n{m}", flush=True), train=False)
        learner.decoder, d.learner = d, learner
        learner.model_id = Registry(a.model).adopt()["id"]
        learner.tell("0")
        threading.Thread(target=learner.run, daemon=True).start()
    if a.master:
        import subprocess
        cmd = [sys.executable, os.path.abspath(__file__), "master", "--follow", "--hours", str(a.hours),
               "--model", os.path.abspath(a.model), "--folder", os.path.abspath(a.folder)] + ["--improve"] * a.improve
        if os.name == "nt":                      # its own window, so it does not write over the copy
            trainer = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
            print("Training is running in the second window.")
        else:
            out = open(os.path.join(a.folder, "master.log"), "a")
            trainer = subprocess.Popen(cmd, stdout=out, stderr=out, start_new_session=True)
            print(f"Training is running; its report is in {out.name}")
    if a.rig and not a.scan:
        sys.exit("--rig also needs --scan, for example --scan auto")
    rig, now, skip = None, 0.0, 0
    a.input = inp = open_input(a)
    log = open(a.log, "a", encoding="utf-8") if a.log else None
    if log:
        log.write(time.strftime("\n--- %Y-%m-%d %H:%M:%S ---\n"))
    name = inp.name
    print(f"Listening to {name} on {DEV}, about {a.delay + .5:.1f} seconds behind. Ctrl+C stops.\n")
    quiet = 0.0
    if a.rig:
        rig = Scanner(RigLink(a.rig), a.scan, a.scan_step, a.dwell, a.stay, a.filter)
        print(f"Sweeping up and down {len(rig.stops)} stops: {a.scan}")
    view = LiveView(a, f"Listening to {name}", single=bool(single)) if a.window else None
    if view and DEV.type == "cuda":
        d.STEP = 0.25
    judge, d.strict = None if single else Judge(a, engine, view, d), a.show == "probable"
    radio, repeats = N1MM(a.n1mm_port, a.n1mm_group) if a.n1mm else None, Repeats(not a.no_combine)
    if view and rig:
        view.send("freq", mhz=rig.freq / 1e6)
    senses = None if a.no_repair else sense.Sense()
    if senses and not senses.ready:
        print("words.txt is missing, so doubtful words will not be repaired. Unzip the program again to get it back.")
        senses = None
    tape, taped = None, 0.0
    if a.record:
        import wave
        if os.path.exists(a.record):
            sys.exit(f"{a.record} already exists. Choose another name.")
        tape = wave.open(a.record, "wb")
        tape.setparams((1, 2, AUDIO_FS, 0, "NONE", ""))
        print(f"Also saving the first {a.record_minutes:g} minutes to {a.record}, at the decoder's 8000 samples a second")
    if not single:
        print("Reading every CW signal in the receive filter. Each line is one station.\n")
    shown, col, mhz = None, 0, 0.0

    def hear(heard):
        """Everything done with finished bursts of sending."""
        for f, cs, text in heard:
            on, dots = rig.freq / 1e6 if rig else mhz, len(text) < 2 or not has_dashes(cs)
            track = next((k for k in d.tracks if k["f"] == f), None)
            if not dots:
                repeats([], cs, f, track)
            judge.heard(cs, f, on, "not shown: dots only" if dots else "", repeats.found if not dots else ())
            if dots:
                continue             # nothing but dots: pulses or crackle
            decoded, text = text, spaced(text)
            sure, words = iter([p for ch, _, p in cs if ch != " "]), []
            for w in text.split():   # the splitter only adds spaces, so letters still line up
                words.append(Word(w.upper(), min(next(sure) for _ in w)))
            words = combine.attach(words, repeats.found, lambda t, c, best, p, n: Word(t, c, best, p, n))
            fixed = say_readings(words)
            try:
                engine.feed(whole(words, d, f), d.done, f)
            except Exception:
                trouble(f"callsign rules on {[tuple(w) for w in words]}")
            second = None
            if senses:                           # a second reading, by the sense of the words
                try:
                    second = sense.second_reading(senses, cs, track["post"] if track else [], C2I, FRAME_S)
                except Exception:
                    trouble("repairing words")
            if second:                           # below it goes the copy before any space was moved
                second, text = [(w if changed else spaced(w), changed) for w, changed in second], decoded
            stamp = time.strftime("%H:%M:%S")
            line = f"{stamp}  " + (f"{rig.freq / 1e6:.4f} MHz  " if rig else "") + f"{f:4.0f} Hz  {text}" + (f"      ({fixed})" if fixed else "")
            if second:
                line += "\n" + " " * (18 + 13 * bool(rig)) + "likely: " + " ".join(w for w, _ in second)
            print(line, flush=True)
            if view:
                view.send("line", time=stamp, hz=round(f), text=text, words=second,
                          heard=fixed or (f"decoded without spaces as {decoded}" if decoded != text and not second else ""))
            if log:
                log.write(line + "\n"); log.flush()

    def finish():
        """Before a retune or at the end: read and show what is still in the buffer."""
        try:
            left = [] if single else last_words(d, overs)
            if left:
                hear(left)
                judge.show(mhz)
        except Exception:
            trouble("finishing the last words")
        d.cut = set()

    try:
        with inp:
            for x in inp.blocks():
                was, quiet = quiet, quiet + len(x) / AUDIO_FS if np.abs(x).max() < 1e-4 else 0.0
                if was < 10 <= quiet:
                    print("\n" + NO_SOUND)
                now += len(x) / AUDIO_FS
                for e in radio.poll() if radio else ():
                    if e[0] == "freq":           # the radio was tuned: what was heard belongs to the old frequency
                        finish()
                        mhz = e[1]
                        print(f"--- {e[1]:.4f} MHz")
                        d.reset()
                        overs.open = {}
                        repeats.reset()
                        if senses:
                            senses.reset()
                        if engine:
                            engine.retune()
                        if learner:
                            learner.mhz = e[1]
                        if view:
                            view.send("freq", mhz=e[1])
                            view.send("retune", False)
                        if inp.archive:
                            inp.archive.event("frequency", inp.end, mhz=e[1], source="N1MM")
                if skip:                         # let the radio settle after tuning
                    skip -= 1
                    continue
                if tape:
                    tape.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                    taped += len(x) / AUDIO_FS
                    if taped >= a.record_minutes * 60:
                        tape.close()
                        tape = None
                        print(f"\n[recording finished: {a.record}]")
                new = d.feed(x)
                if view:
                    view.block(x, d, [(*c, d.tone) for c in new] if single else new)
                if rig and rig.should_move(now, [c[:3] for c in new], d.buf, a.low, a.high):
                    rig.next(now)
                    d.reset()
                    overs.open = {}
                    repeats.reset()
                    if senses:
                        senses.reset()
                    if engine:
                        engine.retune()
                    shown, skip = None, 2
                    if inp.archive:
                        inp.archive.event("frequency", inp.end, mhz=rig.freq / 1e6, source="scan")
                    if view:
                        view.send("freq", mhz=rig.freq / 1e6)
                        view.send("retune", False)
                    inp.drop()                   # audio from the old frequency
                    continue
                if not single:
                    hear(overs.add(new, d.done))
                    try:
                        judge.show(rig.freq / 1e6 if rig else radio.freq if radio else 0.0)
                    except Exception:
                        trouble("showing callsigns")
                    continue
                if not new:
                    continue
                if shown is None or abs(d.tone - shown) > 20:
                    where = f"{rig.freq / 1e6:.4f} MHz, " if rig else ""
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
        finish()
        if judge:
            judge.close()
        closing_report(inp)
        if learner:
            learner.stop.set()
            learner.tell("stop")
        if tape:
            tape.close()
            print(f"Recording saved: {a.record}")
        if trainer and trainer.poll() is None:
            print("The training window is saving its progress. Press Enter there when it has finished.")
        if view:
            view.close()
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
    got = candidate(model, a.model, "learn command", dict(steps=a.steps, clip=os.path.basename(a.wav)), dict(kinds=dict(operator=1)))
    print(f"Saved as {got['id']}. The network in use was not changed. To test it:  python morse_ai.py models test {got['id']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"Morse AI version {VERSION}")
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

    def window(s):
        s.add_argument("--window", action="store_true", help="live waterfall and letters in your browser")
        s.add_argument("--window-port", type=int, default=8073)
        s.add_argument("--share-window", action="store_true", help="let other computers on your home network open the window too")

    def judging(s):
        s.add_argument("--sensitivity", choices=list(SENSITIVITY), help="how readily callsigns are accepted (default balanced)")
        s.add_argument("--lists", default=os.path.join(HERE, "callsigns"),
                       help="folder of callsign lists: MASTER.SCP, SCP.DB, patt3ch.lst, watch.lst")
        s.add_argument("--calls", action="append", help="callsign list, such as MASTER.SCP (found by itself if N1MM is installed)")
        s.add_argument("--patterns", action="append", help="callsign pattern list, patt3ch.lst")
        s.add_argument("--watch", action="append", help="calls to watch for: a file, or K1ABC,W1AW")
        s.add_argument("--config", help="JSON file with your own thresholds and weights")

    def keeping(s):
        judging(s)
        s.add_argument("--archive", default=os.path.join(HERE, "archive"), help="folder for recordings of the original audio")
        s.add_argument("--radio", default="", help='your radio, noted in the recordings, such as "Icom IC-7300"')
        s.add_argument("--archive-gb", type=float, default=40, help="most space the recordings may take")
        s.add_argument("--no-combine", action="store_true", help="do not combine repeats of the same thing from one station")
        s.add_argument("--no-archive", action="store_true", help="do not record the original audio")
        s.add_argument("--show", choices=["probable", "uncertain"], default="uncertain",
                       help="weakest copy to display: uncertain (default) or probable")
        s.add_argument("--explain", action="store_true", help="print the evidence behind each verdict")
        s.add_argument("--raw", help="also save every decoded character, exactly as decoded, to this file")
        s.add_argument("--spots", help="also save confirmed stations to this file")
    add("devices", cmd_devices)
    s = add("levels", cmd_levels)
    s.add_argument("--seconds", type=float, default=4)
    s.add_argument("--all", action="store_true", help="try every Windows sound system, not just MME")
    add("gpu", cmd_gpu)
    add("bands", cmd_bands)
    add("contests", cmd_contests)
    s = add("n1mm", cmd_n1mm)
    s.add_argument("--n1mm-port", type=int, default=12060)
    s.add_argument("--n1mm-group", default=N1MM.GROUP, help="multicast address N1MM sends to")
    s.add_argument("--seconds", type=float, default=30)
    s = add("models", cmd_models, True)
    s.add_argument("action", nargs="?", default="list", choices=["list", "test", "air", "shadow", "use", "rollback"])
    s.add_argument("names", nargs="*", help="model, such as m2; for shadow also the recordings")
    s.add_argument("--quick", action="store_true", help="a short test, not enough to approve a model")
    s.add_argument("--force", action="store_true", help="use a model that has not passed the test")
    s = add("contest", cmd_contest, True)
    s.set_defaults(delay=1.0)
    s.add_argument("--call", required=True, help="your callsign")
    s.add_argument("--sent", default="", help='the exchange you send, such as 05 or "DAVE AZ", or "serial"')
    s.add_argument("--contest", default="auto", help="which exchange to expect; the contests command lists them")
    s.add_argument("--history", help="N1MM call history file, to check exchanges against")
    s.add_argument("--device", help="input number or name from the devices command")
    s.add_argument("--band", default="", help="band for the log when no --rig, such as 20m")
    s.add_argument("--rig", help="rigctld address, only to read the frequency for the log")
    keeping(s)
    s.add_argument("--numbers", action="store_true", help="exchanges in this contest are always numbers")
    s.add_argument("--n1mm", action="store_true", help="follow N1MM Logger+, which does the sending and logging")
    s.add_argument("--n1mm-port", type=int, default=12060)
    s.add_argument("--n1mm-group", default=N1MM.GROUP, help="multicast address N1MM sends to")
    s.add_argument("--filter", type=int, default=500, help="the radio's receive filter in Hz, noted in the recordings")
    s.add_argument("--log", default="contest_log", help="log name, without extension")
    s.add_argument("--wav", help="practise on a recording instead of live audio")
    window(s)
    s = add("study", cmd_study, True)
    s.add_argument("wav", nargs="+")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--experimental", action="store_true", help="train on unverified copy, for testing only")
    s.add_argument("--folder", default=os.path.join(HERE, "heard"))
    s = add("classify", cmd_classify)
    s.add_argument("text", nargs="+", help='decoded text to judge, one burst in each pair of quotes')
    s.add_argument("--contest", help="judge it as part of this contest")
    judging(s)
    s = add("listen", cmd_listen, True)
    window(s)
    keeping(s)
    s.add_argument("--device", help="input number or name from the devices command")
    s.add_argument("--record", help="also save the audio to this .wav file")
    s.add_argument("--record-minutes", type=float, default=10)
    s.add_argument("--n1mm", action="store_true", help="take the radio's frequency from N1MM Logger+")
    s.add_argument("--n1mm-port", type=int, default=12060)
    s.add_argument("--n1mm-group", default=N1MM.GROUP, help="multicast address N1MM sends to")
    s.add_argument("--single", action="store_true", help="follow one station instead of reading them all")
    s.add_argument("--no-repair", action="store_true", help="show only what was heard, without likely words for doubtful ones")
    s.add_argument("--learn", action="store_true", help="same as --collect; it no longer trains on its own copy")
    s.add_argument("--master", action="store_true",
                   help="also train at full power, only while CW is being received")
    s.add_argument("--hours", type=float, default=10, help="training time for --master; pauses do not count")
    s.add_argument("--improve", action="store_true", help="with --master: improve the current network, not a bigger one")
    s.add_argument("--collect", action="store_true",
                   help="save what it hears for the master command, which can run at the same time")
    s.add_argument("--folder", default=os.path.join(HERE, "heard"), help="where learning clips are kept")
    s.add_argument("--rig", help="address of Hamlib rigctld, usually localhost:4532")
    s.add_argument("--scan", help="auto, all, band names (40m,20m), calling, w1aw, beacons, or MHz ranges")
    s.add_argument("--scan-step", type=int, default=400, help="Hz between stops")
    s.add_argument("--filter", type=int, default=500, help="the radio's receive filter in Hz")
    s.add_argument("--stay", type=float, default=180, help="longest time on one station, seconds")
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
    s = add("eartest", cmd_eartest, True)
    s.add_argument("--snr", default="-4,-7,-10,-12", help="signal levels to test")
    s.add_argument("--wpm", type=float, default=22)
    s.add_argument("--count", type=int, default=20)
    s.add_argument("--groups", action="store_true", help="random letter groups instead of contest calls")
    s.add_argument("--device", help="output device for the sound")
    s.add_argument("--seed", type=int)
    s = add("learn", cmd_learn, True)
    s.add_argument("wav"); s.add_argument("text")
    s.add_argument("--steps", type=int, default=100)
    s = add("master", cmd_master)
    s.add_argument("--from", dest="start", metavar="NAME", help="carry on from this network, for example m11 (see: models)")
    s.add_argument("--hours", type=float, default=10)
    s.add_argument("--hidden", type=int, default=384, help="network width")
    s.add_argument("--layers", type=int, default=3, help="network depth")
    s.add_argument("--improve", action="store_true", help="keep training the current network, not a new bigger one")
    s.add_argument("--follow", action="store_true",
                   help="train only while 'listen --collect' is receiving CW; pause after a minute without it")
    s.add_argument("--pseudo", action="store_true", help="experiment: also train on the program's own unverified copy")
    s.add_argument("--fresh", action="store_true", help="ignore earlier master progress")
    s.add_argument("--batch", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--lr", type=float)
    s.add_argument("--every", type=float, default=20, help="minutes between exams")
    s.add_argument("--questions", type=int, default=64, help=argparse.SUPPRESS)
    s.add_argument("--folder", default=os.path.join(HERE, "heard"))
    s = add("train", train)
    s.add_argument("--minutes", type=float, default=60)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--lr", type=float)
    s.add_argument("--batch", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--hidden", type=int, default=144, help="network size for a fresh model; try 256 on a GPU")
    s.add_argument("--seed", type=int)
    a = p.parse_args()
    if getattr(a, "share_window", False):
        a.window = True
    if a.fn not in (train, cmd_master, cmd_learn, cmd_study):
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))    # leave room for the logger
    a.fn(a)


if __name__ == "__main__":
    main()
