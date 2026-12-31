"""The real-air exam: pieces of two contests recorded at K9SAT (30 and 31 December 2026, UTC) whose text is known because the
stations repeated it. It is only ever used to test, never to practise on. Everything else this program is scored on is simulated."""
import os
import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "air_exam.npz")


def fuzzy(p, s):
    """Fewest errors with which p can be found somewhere in s."""
    d = np.zeros(len(s) + 1, int)
    for i, a in enumerate(p, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(s, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return min(int(d.min()), len(p))


class AirExam:
    def __init__(self, path=FILE):
        z = np.load(path)
        x = z["iq"].astype(np.float32) * z["scale"][:, None, None]
        self.x = x[..., 0] + 1j * x[..., 1]
        self.text, self.a, self.b, self.hard = [str(t) for t in z["text"]], z["a"], z["b"], z["hard"]
        self.length = np.array([len(t) for t in self.text])

    def errors(self, read):
        """read: a batch of baseband clips -> for each, [(character, time, confidence)]"""
        out = []
        for i in range(0, len(self.x), 16):
            for k, cs in enumerate(read(self.x[i:i + 16]), i):
                out.append(fuzzy(self.text[k], "".join(c for c, t, _ in cs if c != " " and self.a[k] <= t <= self.b[k])))
        return np.array(out)

    def summary(self, e):
        share = lambda w: 1 - e[w].sum() / self.length[w].sum()
        return dict(all=share(e >= 0), clear=share(~self.hard), hard=share(self.hard), perfect=float(np.mean(e == 0)))
