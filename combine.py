"""Combines repeats of the same thing from the same station.

Three copies such as K9?AT, ?9SA? and K?SAT each hold part of the answer. What is added up here is the
network's letter probabilities for each copy, not the letters it settled on. A copy only joins in if its
own sound allows the combined reading, so two stations with similar calls are not blended into one.
Callsign lists play no part. The result is always reported beside the decoded text, never instead of it.
"""
import re
import torch
import torch.nn.functional as F

LEAD = ("CQ", "CWT", "SST", "MST", "TEST", "TU", "DE", "QRZ", "POTA", "SOTA", "WW", "NA")      # what comes before a station's own call
SKIP = set(LEAD) | {"5NN", "599", "UR", "NAME", "RST"}


def fuzzy(p, s, most):
    """Places in s that resemble p: (errors, start, end), best first, not overlapping."""
    D, S, out = list(range(len(p) + 1)), [0] * (len(p) + 1), []
    for j, c in enumerate(s, 1):
        N, B = [0], [j]
        for i in range(1, len(p) + 1):
            v = min((D[i - 1] + (p[i - 1] != c), S[i - 1]), (D[i] + 1, S[i]), (N[i - 1] + 1, B[i - 1]))
            N.append(v[0]); B.append(v[1])
        D, S = N, B
        out.append((D[-1], S[-1], j))
    got = []
    for e, a, b in sorted(out, key=lambda q: (q[0], -q[2])):
        if e <= most and b > a and all(b <= x or a >= y for _, x, y in got):
            got.append((e, a, b))
    return got


class Burst:
    """One stretch of sending: its letters, their times, and the probabilities behind them."""
    def __init__(self, letters, post, frame):
        self.c = [(c, t, p) for c, t, p in letters if c != " "]
        self.s = "".join(c for c, _, _ in self.c)
        self.words, i = [], 0                    # (first letter, one past the last)
        for w in "".join(c for c, _, _ in letters).split():
            self.words.append((i, i + len(w))); i += len(w)
        self.t0, self.t1, self.frame = letters[0][1], letters[-1][1], frame
        self.post = [(a, x) for a, x in post if a < self.t1 + 1 and a + x.shape[0] * frame > self.t0 - 1.5]
        self.cache = {}

    def piece(self, i, j):
        """The probabilities under letters i to j, up to halfway to the letters beside them."""
        if (i, j) in self.cache:
            return self.cache[i, j]
        t = [q[1] for q in self.c]
        a = (t[i - 1] + t[i]) / 2 if i and t[i] - t[i - 1] < 1.2 else t[i] - .6
        b = (t[j - 1] + t[j]) / 2 if j < len(t) and t[j] - t[j - 1] < 1.2 else t[j - 1] + .3
        got = [x[max(0, round((a - s) / self.frame)):max(0, round((b - s) / self.frame))] for s, x in self.post]
        got = [g for g in got if len(g)]
        x = torch.cat(got).float() if got else None
        if x is not None:
            x = x.clone()
            x[:, 0] = torch.logaddexp(x[:, 0], x[:, 1])      # where the word gaps fell does not matter
            x[:, 1] = -30.0
        self.cache[i, j] = x
        return x


def scores(piece, texts, index):
    """How well each text explains this piece of signal, as log-likelihood."""
    if piece is None or not len(piece):
        return torch.full((len(texts),), -1e4)
    tgt = torch.tensor([index[c] for w in texts for c in w])
    n = torch.tensor([len(w) for w in texts])
    v = -F.ctc_loss(piece[:, None].expand(-1, len(texts), -1), tgt, torch.full((len(texts),), len(piece)), n, reduction="none")
    return torch.where(torch.isfinite(v), v, torch.tensor(-1e4))


class Repeats:
    """The recent bursts of each signal, searched for things sent more than once."""
    ALLOW = 5.0          # a copy may explain the combined reading this much worse (in nats) than its own best reading
    SPAN = 240.0         # seconds

    def __init__(self, index, frame, near_hz=13):
        self.index, self.frame, self.near, self.sig = index, frame, near_hz, []
        self.letters = [c for c in index if c.isalnum() or c == "/"]

    def reset(self):
        self.sig = []

    def add(self, hz, letters, post):
        """A finished burst. Returns [(first letter, last, decoded, combined, probability, copies)]."""
        if len([1 for q in letters if q[0] != " "]) < 2:
            return []
        b = Burst(letters, post, self.frame)
        g = min((g for g in self.sig if abs(g["hz"] - hz) <= self.near), key=lambda g: abs(g["hz"] - hz), default=None)
        if g is None:
            g = dict(hz=hz, bursts=[])
            self.sig.append(g)
        g["hz"] = .8 * g["hz"] + .2 * hz
        g["bursts"] = [q for q in g["bursts"] if b.t1 - q.t1 < self.SPAN] + [b]
        return self.look(g["bursts"], b)

    # what may be combined: a station's own call after CQ, TU and the like, and its name and number
    def own(self, b):
        """Spans in a burst that hold a sender's own call or exchange: (start, end, kind)."""
        out = []
        W = [(b.s[i:j], i, j) for i, j in b.words]
        for k, (w, i, j) in enumerate(W):
            if k and W[k - 1][0] in LEAD and w not in SKIP and 3 <= len(w) <= 12 and re.search(r"[0-9]", w):
                out.append((i, j, "call"))
            if k + 1 < len(W) and re.fullmatch(r"[A-Z]{2,8}", w) and w not in SKIP and re.fullmatch(r"[0-9TNA]{2,5}", W[k + 1][0]):
                out.append((i, W[k + 1][2], "exchange"))
        return out

    def places(self, text, kind, bursts):
        """Where this text, or something like it, was sent."""
        out = []
        for b in bursts:
            for e, i, j in fuzzy(text, b.s, max(1, int(.45 * len(text)))):
                before = b.s[max(0, i - 4):i]
                led = any(before.endswith(w) for w in LEAD) or (len(before) >= 3 and any(
                    len(w) >= 3 and fuzzy(w, before[-len(w) - 1:], 1) for w in LEAD))
                if kind == "call" and e and not led:
                    continue
                out.append((b, i, j, e))
        return out

    def look(self, bursts, now):
        seen, found = {}, []
        for b in bursts:
            for i, j, kind in self.own(b):
                seen.setdefault((b.s[i:j], kind), []).append((b, i, j))
        done, calls = [], {t: len(v) for (t, kind), v in seen.items() if kind == "call"}
        # start from the readings heard most often
        for (text, kind), at in sorted(seen.items(), key=lambda q: (-len(q[1]), -len(q[0][0]))):
            if kind == "call" and (text[-1] == "/" or text[-3:] in ("5NN", "599") or any(
                    n >= 2 and len(t) > len(text) and (t.startswith(text) or t.endswith(text)) for t, n in calls.items())):
                continue                         # W1W, when W1WEF has been heard: a call cut short
            here = [q for q in self.places(text, kind, [now]) if not any(q[1] < y and q[2] > x for x, y in done)]
            if not here:
                continue
            spots = self.places(text, kind, bursts)
            if len(spots) < 2:
                continue
            got = self.settle(text, spots)
            if got and got[0] != text:           # the better reading may resemble copies that the first one did not
                more = self.places(got[0], kind, bursts)
                if len(more) > len(spots):
                    got = self.settle(got[0], more) or got
            if not got:
                continue
            best, p, used = got
            for b, i, j, _ in here:
                if any(u[0] is now and u[1] == i for u in used):
                    done.append((i, j))
                    found.append((i, j, b.s[i:j], best, p, len(used)))
        return found

    def settle(self, text, spots):
        """The reading that best explains all copies together, the chance it is right, and the copies that agree."""
        spots = spots[-10:]
        parts = [b.piece(i, j) for b, i, j, _ in spots]
        own = [b.s[i:j] for b, i, j, _ in spots]
        free = [float(scores(x, list({o, text}), self.index).max()) for x, o in zip(parts, own)]
        best, table = text, {}

        def total(texts):
            new = [t for t in texts if t not in table]
            if new:
                m = torch.stack([scores(x, new, self.index) for x in parts])
                for k, t in enumerate(new):
                    table[t] = m[:, k]
            return texts

        def worth(t):
            """Sum over the copies; one that contradicts the text counts only so much, being another station or a collision."""
            return float((table[t] - torch.tensor(free)).clamp(min=-self.ALLOW - 3).sum())
        pool = total(list(dict.fromkeys([text] + own)))
        best = max(pool, key=worth)
        for _ in range(6):                       # improve it one letter at a time
            near = [best[:i] + c + best[i + 1:] for i in range(len(best)) for c in self.letters if c != best[i]]
            near += [best[:i] + best[i + 1:] for i in range(len(best))] if len(best) > 3 else []
            near += [best[:i] + c + best[i:] for i in range(len(best) + 1) for c in self.letters]
            top = max(total(list(dict.fromkeys(near))), key=worth)
            if worth(top) <= worth(best) + .01:
                break
            best = top
        used = [s for s, f, v in zip(spots, free, table[best]) if float(v) >= f - self.ALLOW]
        if len(used) < 2:
            return None
        w = torch.tensor([worth(t) for t in table])
        p = float((.5 * (w - w.max())).softmax(0)[list(table).index(best)])      # halved: errors in repeats are partly alike
        return best, p, used


def attach(words, found, make):
    """Put the combined readings beside the words they belong to. words: Word tuples; make: builds one."""
    out = list(words)
    for _, _, was, best, p, n in found:
        if best == was or p < .6:
            continue
        for i in range(len(out)):
            for j in range(i + 1, min(len(out), i + 3) + 1):
                if "".join(w.text.replace(" ", "").upper() for w in out[i:j]) != was:
                    continue
                conf = min(w.conf for w in out[i:j])
                m = re.fullmatch(r"([A-Z]{2,8}?)([0-9TNA]{2,5})", best)
                if j == i + 2 and re.fullmatch(r"[A-Z]+", out[i].text.upper()) and m:       # a name and a number
                    k = len(out[i].text)
                    name, nr = (best[:k], best[k:]) if len(best) == len(was) else m.groups()
                    for at, t in ((i, name), (i + 1, nr)):
                        if out[at].text.upper() != t:
                            out[at] = make(out[at].text, out[at].conf, t, p, n)
                else:
                    out[i:j] = [make(" ".join(w.text for w in out[i:j]), conf, best, p, n)]
                break
            else:
                continue
            break
    return out
