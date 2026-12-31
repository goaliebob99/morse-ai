"""The fixed test for networks and program versions.

Nothing in here is used for training. Two sets, made from different seeds:
  validation  for choosing between candidate networks (models test, models use)
  benchmark   the frozen one, for reporting only:  python bench.py benchmark
SNR is key-down signal power against white noise in 2500 Hz, set before a simulated 500 Hz receive
filter; in the filter itself the figure is 7 dB higher. The text is random, so it cannot be guessed.
"""
import collections, hashlib, json, math, os, sys, time
import numpy as np
from scipy import signal as sps

SETS = dict(validation=5001, benchmark=7001)
WPM = (10, 15, 20, 25, 30, 40, 60)
SNR = (20, 0, -5, -8, -10, -12, -15, -18)
HARD = [("fading 4 dB", dict(fade=4.0)), ("deep fading 8 dB", dict(fade=8.0)), ("rough sending", dict(sloppy=.2)), ("station 80 Hz away", dict(qrm=True)),
        ("static crashes", dict(crash=1)), ("drift 1 Hz/s", dict(drift=1.0))]
FS, FILTER = 8000, (400, 900)
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
# Made once from the frozen set. A different figure means the test signals changed, and old scores no longer compare.
FINGERPRINT = dict(validation="338546805b35336f", benchmark="3b8a1ece75de5734")


def words(rng, kind, count):
    pick = lambda s, k: "".join(rng.choice(list(s), k))
    call = lambda: str(rng.choice([pick("KNW", 1) + pick(DIGITS, 1) + pick(LETTERS, 3), pick("AKNW", 1) + pick("ABCDEFG", 1) + pick(DIGITS, 1) + pick(LETTERS, 2),
                                   pick("DGFIOSEP", 1) + pick("AFKLMZ", 1) + pick(DIGITS, 1) + pick(LETTERS, 3), pick("239", 1) + pick("AEV", 1) + pick(DIGITS, 1) + pick(LETTERS, 2),
                                   pick("KNW", 1) + pick(DIGITS, 1) + pick(LETTERS, 1), pick("DPOH", 1) + pick("ABEL", 1) + pick(DIGITS, 2) + pick(LETTERS, 2),
                                   pick("KNW", 1) + pick(DIGITS, 1) + pick(LETTERS, 2) + "/" + pick(DIGITS + "PM", 1)]))
    if kind == "groups":
        return " ".join(pick(LETTERS + DIGITS, 5) for _ in range(count // 5)), []
    if kind == "punctuation":
        return " ".join(pick(LETTERS, 3) + pick("?/=.,", 1) + pick(DIGITS, 1) for _ in range(count // 5)), []
    if kind == "calls":
        c = call()
        return f"CQ CQ DE {c} {c} K", [c]
    if kind == "exchange":
        a, b = call(), call()
        return f"{a} DE {b} 5NN {rng.integers(1, 2000)} {pick(LETTERS, 2)} {pick(DIGITS, 2)}", [a, b]
    names = "BOB JIM TOM ANN DAVE KEN SUE HANS PAUL MIKE".split()
    towns = "TUCSON MESA BOSTON TULSA OSLO KIEL PERTH DAYTON".split()
    return (f"UR RST {rng.integers(3, 6)}{rng.integers(3, 10)}9 NAME {rng.choice(names)} QTH {rng.choice(towns)} "
            f"WX {rng.choice(['RAIN', 'SUNNY', 'COLD', 'WINDY'])} {rng.integers(2, 40)}C HW?"), []


KINDS = ("groups", "punctuation", "calls", "exchange", "talk")


def clip(which, wpm, snr, i, **hard):
    """Test signal number i of a cell: (audio, text, calls, pitch, times of the letters)."""
    import morse_ai as m
    rng = np.random.default_rng([SETS[which], wpm, snr + 100, i, len(hard) and sum(map(ord, str(sorted(hard))))])
    text, calls = words(rng, KINDS[i % 5], 30)
    iv, spans = m.key_text(rng, text, wpm, sloppy=hard.get("sloppy", .05))
    n = int((spans[-1][2] + 3.5) * FS)
    t = np.arange(n) / FS
    env = np.convolve(m.envelope(iv, -1.0, n, FS), np.hanning(42) / np.hanning(42).sum(), "same")
    if "fade" in hard:
        env *= np.minimum(10 ** (hard["fade"] * m.slow_noise(rng, n, FS, .4) / 20), 2)
    f = float(rng.uniform(520, 780))
    x = env * np.sin(2 * np.pi * (f * t + hard.get("drift", 0) * t ** 2 / 2))
    if hard.get("qrm"):
        iv2, _ = m.key_text(rng, words(rng, "groups", 200)[0], rng.uniform(15, 28))
        x += m.envelope(iv2, 3, n, FS) * np.sin(2 * np.pi * (f + 80) * t)
    noise = rng.standard_normal(n) * math.sqrt(.5 / 10 ** (snr / 10) * (FS / 2) / 2500)
    if hard.get("crash"):
        crackle(rng, noise)
    x = receiver(x + noise)
    return x, text, calls, f, [(c, 1 + b) for c, _, b in spans if c != " "]


def crackle(rng, x):
    for _ in range(rng.poisson(len(x) / FS)):
        a = rng.integers(len(x)); k = min(len(x) - a, int(rng.uniform(.004, .2) * FS))
        x[a:a + k] *= 1 + 6 * np.exp(-3 * np.arange(k) / k)


def receiver(x):
    y = sps.sosfilt(sps.butter(6, FILTER, "band", fs=FS, output="sos"), x)
    return (y / (np.abs(y).max() + 1e-9) * .5).astype(np.float32)


def fingerprint(which):
    h = hashlib.sha256()
    for i in range(5):
        h.update(np.round(clip(which, 20, -5, i)[0] * 1000).astype(np.int16).tobytes())
    return h.hexdigest()[:16]


def align(a, b):
    """Right, wrong, missing and extra letters when a was sent and b was shown."""
    n, k = len(a), len(b)
    d = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(k + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            d[i][j] = min(d[i - 1][j - 1] + (a[i - 1] != b[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, k, collections.Counter()
    hit = [False] * k
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out["right" if a[i - 1] == b[j - 1] else "wrong"] += 1
            hit[j - 1] = a[i - 1] == b[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out["missing"] += 1; i -= 1
        else:
            out["extra"] += 1; j -= 1
    return out, hit


def run(net, x, strict=False, lag=2.0):
    """The whole program on one clip: letters with the moment each was shown, and the callsign verdicts."""
    import morse_ai as m
    from callsigns import Classifier, Word
    d, overs, eng = m.MultiDecoder(net, None, 300, 1200, lag), m.Overs(), Classifier()
    d.strict = strict
    out = []
    for i in range(0, len(x) + 2000, 2000):
        last = i >= len(x)
        new = d.feed(x[i:i + 2000] if not last else np.zeros(0), final=last)
        out += [(*c, d.now()) for c in new]
        for f, cs, _ in overs.add(new, 1e9 if last else d.done):
            ws, w = [], []
            for c, _, p in cs + [(" ", 0, 1)]:
                if c != " ":
                    w.append((c, p))
                elif w:
                    ws.append(Word("".join(q[0] for q in w), min(q[1] for q in w))); w = []
            eng.feed(ws, d.done, f)
    return out, eng


def cell(net, which, wpm, snr, count, strict=False, hard=None, only=None):
    r, trust, late = collections.Counter(), collections.defaultdict(lambda: [0, 0]), []
    for i in range(count):
        if only is not None and i not in only:
            continue
        x, text, calls, f, times = clip(which, wpm, snr, i, **(hard or {}))
        out, eng = run(net, x, strict)
        mine = [c for c in out if abs(c[3] - f) < 25 and c[0] != " "]
        sent = text.replace(" ", "")
        got, hit = align(sent, "".join(c[0] for c in mine))
        r += got
        r["sent"] += len(sent); r["clips"] += 1; r["found"] += got["right"] >= 3
        r["elsewhere"] += sum(abs(c[3] - f) >= 25 and c[0] != " " and not (hard or {}).get("qrm") for c in out)
        for c, h in zip(mine, hit):
            b = min(9, int(c[2] * 10)); trust[b][0] += 1; trust[b][1] += h
            r["sure_right"] += h and c[2] >= .7; r["sure_wrong"] += not h and c[2] >= .7
            late.append(c[4] - c[1])
        if KINDS[i % 5] in ("groups", "punctuation"):
            continue                             # random letters often look exactly like a callsign, so they prove nothing
        for q in {q.text: q for q in eng.results.values() if q.kind == "call"}.values():
            for lv in ("confirmed", "probable"):
                if q.level == "confirmed" or q.level == lv:
                    r[f"{lv}_{'right' if q.text in calls else 'wrong'}"] += 1
        r["calls"] += len(set(calls)); r["repeated"] += KINDS[i % 5] == "calls"
    return r, trust, late


def noise(net, which, minutes, strict=False):
    n = 0
    for s in range(minutes):
        rng = np.random.default_rng([SETS[which], 9, s])
        x = rng.standard_normal(FS * 60)
        if s % 2:
            crackle(rng, x)
        n += sum(c[0] != " " for c in run(net, receiver(x), strict)[0])
    return n * 60 / minutes


def job(a):
    """One cell, for a pool of helpers."""
    import torch, morse_ai as m
    global NET
    path, which, kind, wpm, snr, count, strict = a
    if globals().get("NET", (None,))[0] != path:
        torch.set_num_threads(1)
        NET = (path, m.load_model(path))
    if kind == "noise":
        return a, noise(NET[1], which, count, strict)
    r, trust, late = cell(NET[1], which, wpm, snr, count, strict, dict(HARD).get(kind))
    return a, (dict(r), {k: v for k, v in trust.items()}, late)


def full(path, which, quick=False, strict=False, say=print, helpers=None):
    """The whole test. Returns a plain dictionary."""
    import multiprocessing as mp
    if FINGERPRINT[which] and fingerprint(which) != FINGERPRINT[which]:
        raise SystemExit("The test signals are not the ones earlier scores were made with (a different numpy version?). Nothing was scored.")
    n = 5 if quick else 25
    jobs = [(path, which, "plain", w, s, n, strict) for w in ((20,) if quick else WPM) for s in SNR]
    jobs += [(path, which, k, 20, -5, n, strict) for k, _ in HARD] + [(path, which, "noise", 0, 0, 5 if quick else 40, strict)]
    jobs.sort(key=lambda j: -j[5] / max(j[3], 1))
    res, trust, late, t = {}, collections.defaultdict(lambda: [0, 0]), [], time.time()
    import torch
    helpers = helpers or (3 if torch.cuda.is_available() else max(1, min(8, os.cpu_count() or 2)))
    with mp.get_context("spawn").Pool(helpers) as pool:
        for k, (a, got) in enumerate(pool.imap_unordered(job, jobs), 1):
            if a[2] == "noise":
                res["noise"] = got
            else:
                res[f"{a[2]}|{a[3]}|{a[4]}"] = got[0]
                for b, v in got[1].items():
                    trust[b][0] += v[0]; trust[b][1] += v[1]
                late += got[2]
            if say and (k % 10 == 0 or k == len(jobs)):
                say(f"  {k} of {len(jobs)} parts, {(time.time() - t) / 60:.0f} min", flush=True)
    return dict(set=which + (" (quick)" if quick else ""), when=time.strftime("%Y-%m-%d %H:%M"), cells=res, trust={str(k): v for k, v in sorted(trust.items())},
                delay=round(float(np.median(late)), 2) if late else None, strict=strict, minutes=round((time.time() - t) / 60, 1))


def share(rs, key):
    return sum(r.get(key, 0) for r in rs) / max(1, sum(r["sent"] for r in rs))


def report(d):
    c = d["cells"]
    get = lambda **k: [r for n, r in c.items() if n != "noise" and (lambda q: q[0] == k.get("kind", "plain") and ("wpm" not in k or int(q[1]) == k["wpm"])
                                                                    and ("snr" not in k or int(q[2]) == k["snr"]))(n.split("|"))]
    speeds = [w for w in WPM if get(wpm=w)]
    out = [f"Set: {d['set']}, {d['when']}. SNR in 2500 Hz, key down; add 7 dB for the 500 Hz filter.", "",
           "Letters right, by speed", "| SNR | " + " | ".join(f"{w} WPM" for w in speeds) + " | all |", "|---" * (len(speeds) + 2) + "|"]
    for s in SNR:
        out.append(f"| {s} dB | " + " | ".join(f"{share(get(wpm=w, snr=s), 'right'):.1%}" for w in speeds) + f" | {share(get(snr=s), 'right'):.1%} |")
    out += ["", "All speeds together", "| SNR | right | not shown | wrong | extra | sure and wrong | signals found | calls sent twice: confirmed | all calls: probable or better |", "|---" * 9 + "|"]
    for s in SNR:
        r = get(snr=s); q = sum((collections.Counter(x) for x in r), collections.Counter())
        pr = lambda lv, of: f"{q[lv + '_right'] / max(1, q[of]):.0%} ({q[lv + '_wrong']} false)"
        out.append(f"| {s} dB | {share(r, 'right'):.1%} | {share(r, 'missing'):.1%} | {share(r, 'wrong'):.1%} | {share(r, 'extra'):.1%} | {share(r, 'sure_wrong'):.1%} | "
                   f"{q['found'] / max(1, q['clips']):.0%} | {pr('confirmed', 'repeated')} | {pr('probable', 'calls')} |")
    out += ["", "20 WPM at -5 dB with trouble added: " + "; ".join(f"{k} {share(get(kind=k), 'right'):.1%}" for k, _ in HARD)]
    out += [f"Noise only: {c['noise']:.1f} false letters an hour. Letters appear {d['delay']} s after they are sent (middle value)."]
    out += ["How far the confidence can be trusted (stated: actually right): " + "; ".join(
        f"{int(k) * 10}-{int(k) * 10 + 10}%: {v[1] / v[0]:.0%} of {v[0]}" for k, v in d["trust"].items() if v[0] >= 20)]
    out += [f"Letters in the test: {sum(r['sent'] for n, r in c.items() if n != 'noise')}."]
    return "\n".join(out)


def overall(d):
    """One figure: letters right less letters wrong or invented, from 0 to -15 dB, and at each speed alike."""
    v = [(r.get("right", 0) - r.get("wrong", 0) - r.get("extra", 0)) / r["sent"] for n, r in d["cells"].items()
         if n != "noise" and (n.split("|")[0] != "plain" or -15 <= int(n.split("|")[2]) <= 0)]
    return float(np.mean(v))


def judge(old, new):
    """May the new network replace the old one? (yes or no, why)."""
    a, b = overall(old), overall(new)
    if new["cells"]["noise"] > old["cells"]["noise"] + 5:
        return False, f"it makes up more letters from noise ({new['cells']['noise']:.0f} an hour against {old['cells']['noise']:.0f})"
    for n, r in old["cells"].items():
        if n != "noise" and (n.split("|")[0] != "plain" or int(n.split("|")[2]) >= -12):
            x, y = r.get("right", 0) / r["sent"], new["cells"][n].get("right", 0) / new["cells"][n]["sent"]
            if y < x - .03:
                return False, f"it is worse at {n.replace('|', ', ')} ({x:.1%} to {y:.1%})"
    if b < a + .005:
        return False, f"it is not clearly better ({a:.1%} to {b:.1%})"
    return True, f"validation score {a:.1%} to {b:.1%}, nothing worse"


def compare(reg, here, other, quick=False):
    for name in dict.fromkeys((here, other)):
        m = reg.find(name)
        if quick or not any(s["set"] == "validation" for s in m["scores"]):
            print(f"Testing {name}. {'About a minute.' if quick else 'This takes a while.'}")
            d = full(reg.file(m), "validation", quick)
            reg.score(name, dict(set=d["set"], summary=f"score {overall(d):.1%}, {d['cells']['noise']:.0f} false letters an hour in noise", result=d))
            print(report(d) + "\n")
    if other != here:
        ok, why = verdict(reg, here, other, quick)
        print(f"{other} against {here}: {'PASSED' if ok else 'not good enough'}: {why}"
              + (f"\nTo use it:  python morse_ai.py models use {other}" if ok and not quick else ""))


def verdict(reg, here, other, quick=False):
    want = "validation (quick)" if quick else "validation"
    got = [next((s["result"] for s in reversed(reg.find(n)["scores"]) if s["set"] == want), None) for n in (here, other)]
    if not all(got):
        return False, f"it has not been tested yet. Run:  python morse_ai.py models test {other}"
    return judge(*got)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "morse_model.pt")
    d = full(path, which, "--quick" in sys.argv, "--strict" in sys.argv)
    print(report(d))
    if "--save" in sys.argv:
        with open(sys.argv[sys.argv.index("--save") + 1], "w") as f:
            json.dump(d, f)
