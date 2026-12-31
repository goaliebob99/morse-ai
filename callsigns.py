"""Decides which decoded words are callsigns, grid locators, numbers or plain text.

Decoding and deciding are separate. The decoder's words are never changed or dropped here;
each one is kept with the evidence for and against every reading, and may be judged again
when more is heard. Nothing in this file needs PyTorch.

The method follows what the Reverse Beacon Network documents for CW Skimmer: a rolling
sample of 256 characters for each signal, a list of callsign patterns, a watch list, and
more repeats demanded of a call the less familiar its pattern is.
"""
import collections, copy, glob, json, math, os, re, sqlite3

# ---------------------------------------------------------------------- settings
# Points are log-odds: +3 makes something about 20 times likelier, -3 about 20 times less.
WEIGHTS = dict(
    call_start=0.3, prefix_ok=0.7, prefix_bad=-2.5, long_digits=-0.4, long_suffix=-0.5, digit_in_suffix=-1.5,
    short_call=-0.4, no_separate_digit=-0.4, incomplete=-2.5,
    after_de=3.0, after_cq=2.6, before_de=2.5, before_report=1.2, before_ender=0.8, after_tu=0.6,
    call_after_grid_word=-4.0, call_after_qth=-2.5, named_grid=2.0, named_call=2.5, call_after_report=-1.0, call_in_grid_slot=-1.2, after_rig=-3.5, after_name=-1.0,
    repeat=1.3, repeat_most=3.0, earlier=1.0,
    watch=3.0, listed=2.0, pattern_common=1.2, pattern_seen=0.6, miscopy=-2.5, fragment=-2.0, joined=-0.8, reread=0.3, combined=1.0,
    grid4=0.2, grid6=-0.8, grid8=0.8, grid_cut=-0.8, grid_after_word=4.0, grid_after_qth=2.0, grid_after_report=1.8,
    grid_after_call=1.3, grid_expected=2.0, grid_repeat=0.6, grid_after_de=-4.0, grid_after_cq=-3.0, grid_before_report=-1.5,
    number=-1.8, number_after_report=3.0, number_expected=1.5, number_after_cq=-4.0,
    clear=0.7, shaky=-0.8, poor=-1.8)

# confirm/probable/show: probabilities. repeats: times a call must be decoded to be confirmed, by how
# familiar it is. context: repeats forgiven for a call sent right after DE or CQ (never below 2).
SENSITIVITY = dict(
    aggressive=dict(confirm=.90, probable=.70, show=.20, context=1, repeats=dict(watch=1, listed=1, common=2, seen=2, unknown=2)),
    balanced=dict(confirm=.95, probable=.80, show=.35, context=1, repeats=dict(watch=1, listed=2, common=2, seen=3, unknown=3)),
    strict=dict(confirm=.98, probable=.90, show=.60, context=0, repeats=dict(watch=2, listed=2, common=3, seen=4, unknown=5)))


class Settings:
    def __init__(self, sensitivity="balanced", path=None):
        self.weights, self.table = dict(WEIGHTS), copy.deepcopy(SENSITIVITY)
        self.window = 256                        # characters remembered for each signal
        self.near_hz = 25                        # tones this close are one signal
        self.minutes = 15                        # and nothing older than this is counted
        given = {}
        if path:
            with open(path, encoding="utf-8") as f:
                given = json.load(f)
            for k in given:
                if k not in ("sensitivity", "weights", "levels", "window", "near_hz", "minutes"):
                    raise ValueError(f"{path}: unknown setting '{k}'")
            for k, v in given.get("weights", {}).items():
                if k not in self.weights:
                    raise ValueError(f"{path}: unknown weight '{k}'")
                self.weights[k] = float(v)
            for name, v in given.get("levels", {}).items():
                if name not in self.table or set(v) - set(self.table[name]):
                    raise ValueError(f"{path}: unknown level setting in '{name}'")
                rep = {**self.table[name]["repeats"], **v.get("repeats", {})}
                self.table[name].update({**v, "repeats": rep})
            self.window = int(given.get("window", self.window))
            self.near_hz = float(given.get("near_hz", self.near_hz))
            self.minutes = float(given.get("minutes", self.minutes))
        self.choose(sensitivity or given.get("sensitivity", "balanced"))

    def choose(self, name):
        if name not in self.table:
            raise ValueError(f"sensitivity must be one of {', '.join(self.table)}")
        self.name = name
        for k, v in self.table[name].items():
            setattr(self, k, v)


# ---------------------------------------------------------------------- what a word could be
CQ_WORDS = {"CQ", "QRZ", "TEST", "CQCQ", "QRZ?"}
CQ_TARGETS = set("DX NA SA EU AS AF OC WW JA UK USA NW QRP POTA SOTA WWFF IOTA CWT SST MST FD SS SKCC FISTS BUG KEY UP SPRINT "
                 "CONTEST ALL ES EVENT SES VHF EME SAT AO DE".split())
GRID_WORDS = {"GRID", "GRIDS", "GRD", "GRIDSQUARE", "LOC", "LOCATOR", "LCTR", "SQUARE", "SQ", "WWL"}
LINKS = {"IS", "MY", "UR", "HR", "HERE", "IN", "NR", "=", "ES", "FROM"}
RIG_WORDS = {"RIG", "TRX", "XCVR", "RADIO", "AMP", "ANT"}
ENDINGS = {"K", "KN", "AR", "SK", "BK", "TEST", "CQ", "UP", "QRZ", "PSE", "CL", "OOO", "RO", "+"}
REPORT = re.compile(r"5NN|599|5N9|59N|[1-5][1-9N][1-9N]")
WORDS = set("CQ DE TEST QRZ TU TNX TKS THANKS UR RST QTH NAME OP IS ES HR HW CPY BK KN SK AR K R RR GM GA GE GN OM FB DX "
            "GRID LOC LOCATOR SQUARE MY WX RIG ANT PWR WATTS UP DWN AGN PSE QSL QSO QRL QSB QRM QRN QRP CFM NR INFO BCNU HNY "
            "GL HI YL XYL LID SOTA POTA CWT SST MST NA EU AS SA AF OC WW THE AND FER FOR FROM VY SRI ABT EE V VVV RO RRR OOO "
            "SAT EME BCN BEACON SES YES NO OK TEMP SUN CLEAR HERE RIG".split())
GLUE_FRONT = ("CQ", "TEST", "QRZ", "DE", "TU", "5NN", "599")
GLUE_BACK = ("5NN", "599", "TEST", "CQ", "DE", "UP", "BK", "KN")

# First two characters of every international series (ITU Radio Regulations, Appendix 42), plus a few in common use
# without one. A single letter counts where the whole letter belongs to one country.
ONE = set("BFGIKMNRW")
LETTER_DIGIT = set("A2 A3 A4 A5 A6 A7 A8 A9 C2 C3 C4 C5 C6 C7 C8 C9 D2 D3 D4 D5 D6 D7 D8 D9 E2 E3 E4 E5 E6 E7 H2 H3 H4 H6 H7 "
                   "H8 H9 J2 J3 J4 J5 J6 J7 J8 L2 L3 L4 L5 L6 L7 L8 L9 P2 P3 P4 P5 P6 P7 P8 P9 S0 S2 S3 S5 S6 S7 S8 S9 T2 T3 T4 "
                   "T5 T6 T7 T8 V2 V3 V4 V5 V6 V7 V8 Y2 Y3 Y4 Y5 Y6 Y7 Y8 Y9 Z2 Z3 Z6 Z8 Z9".split())


def itu_prefix(t):
    """True if a callsign starting this way can have been issued."""
    if len(t) < 2:
        return t in ONE
    a, b = t[0], t[1]
    if a.isalpha() and b.isalpha():
        return a not in "QX" or (a == "X" and "A" <= b <= "Z")
    if a.isdigit():
        return b.isalpha() and (a in "23456789" or t[:2] == "1A")
    return a in ONE or t[:2] in LETTER_DIGIT


class Shape:
    """How a complete word reads as a callsign. full: nothing is missing."""
    def __init__(self, text, full, base, prefix="", digits="", suffix="", parts=(), notes=()):
        self.text, self.full, self.base, self.prefix, self.digits, self.suffix = text, full, base, prefix, digits, suffix
        self.parts, self.notes = list(parts), list(notes)      # notes: names of weights that apply

    @property
    def usual(self):
        """The ordinary build: no figures inside the suffix, at most four letters after the figures."""
        return self.full and not {"digit_in_suffix", "long_suffix"} & set(self.notes)


def _base(t):
    """The least unusual way to read t as prefix + figures + suffix, with no limit on length."""
    best = None
    for n in (1, 2, 3):
        pre = t[:n]
        if not re.fullmatch(r"[A-Z]{1,2}|[0-9][A-Z]{1,2}|[A-Z][0-9]", pre):
            continue
        num = re.match(r"[0-9]*", t[n:]).group()
        suf = t[n + len(num):]
        if not suf or not suf[-1].isalpha() or (not num and not pre[-1].isdigit()):
            continue
        notes = []
        if not num:
            notes.append("no_separate_digit")
        if len(num) > 1:
            notes.append("long_digits")
        if re.search(r"[0-9]", suf):
            notes.append("digit_in_suffix")
        if len(suf) > 4:
            notes.append("long_suffix")
        if len(pre) + len(num) + len(suf) == 3:
            notes.append("short_call")
        cost = sum(-WEIGHTS[k] for k in notes)
        if best is None or cost < best[0]:
            best = (cost, pre, num, suf, notes)
    return best


def parse_call(text):
    """Read a whole word as a callsign: ordinary, special event, 1x1, portable or compound.
    Returns a Shape, with full=False when a piece is missing, or None if it cannot be one."""
    t = text.upper()
    if not re.fullmatch(r"[A-Z0-9/?]+", t) or not re.search(r"[A-Z]", t) or not re.search(r"[0-9]", t):
        return None
    if "?" in t:
        return Shape(t, False, t, notes=["incomplete"])
    parts = t.split("/")
    found = [(i, _base(p)) for i, p in enumerate(parts) if p]
    found = [(i, b) for i, b in found if b]
    if found:
        # the home call is the longest full one: VP2E/K9SAT, K9SAT/VE3, 4X/K1ABC/P
        i, b = max(found, key=lambda q: (len(parts[q[0]]) - 2 * b_cost(q[1]), q[0] == 0))
        rest = [p for j, p in enumerate(parts) if j != i]
        whole = all(re.fullmatch(r"[A-Z0-9]{1,5}", p) for p in rest)
        return Shape(t, whole, parts[i], b[1], b[2], b[3], rest, b[4] + ([] if whole else ["incomplete"]))
    core = max(parts, key=len)
    if REPORT.fullmatch(core) or not re.search(r"[A-Z]", core) or not re.search(r"[0-9]", core):
        return None
    return Shape(t, False, core, core[:2], notes=["incomplete"])


def b_cost(b):
    return b[0]


GRID = re.compile(r"([A-R]{2})([0-9]{2})(?:([A-X]{2})(?:([0-9]{2})([A-X]{2})?)?)?")


def parse_grid(text):
    """The locator a whole word gives (4, 6, 8 or 10 characters), undoing cut figures, or None."""
    t = text.upper()
    if GRID.fullmatch(t):
        return t
    m = re.fullmatch(r"([A-R]{2})([0-9TN]{2})([A-X]{2})?", t)
    if m and re.search(r"[0-9]", m.group(2)):
        return m.group(1) + m.group(2).translate(str.maketrans("TN", "09")) + (m.group(3) or "")
    return None


def cut_number(t):
    """3TN6 -> 3096. None if the word cannot be a number with cut figures."""
    if re.fullmatch(r"[0-9TNOA]{1,6}", t) and re.search(r"[0-9]", t):
        return t.translate(str.maketrans("TNOA", "0901"))
    return None


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


# ---------------------------------------------------------------------- lists of known calls
def pattern_of(call):
    """The patt3ch.lst pattern: K9SAT -> K9@@@, VE3NEA -> VE3@@@, 3DA0RU -> 3DA0@@."""
    keep = 2 if re.match(r"[A-Z][0-9][A-Z]", call) else 4 if re.match(r"[0-9][A-Z]{2}", call) else 3
    return call[:keep] + re.sub(r"[0-9]", "#", re.sub(r"[A-Z]", "@", call[keep:]))


class Databases:
    """Lists that support a reading. Not being listed never counts against a call."""
    def __init__(self):
        self.calls, self.patterns, self.watch, self.sources = set(), {}, set(), []

    @staticmethod
    def read_calls(path):
        """Calls in MASTER.SCP, a SQLite SCP.DB, or any file that holds calls as plain characters."""
        with open(path, "rb") as f:
            data = f.read()
        out = set()
        if data.startswith(b"SQLite format 3\0"):
            db = sqlite3.connect("file:" + os.path.abspath(path).replace("\\", "/").replace("?", "%3f").replace("#", "%23")
                                 + "?mode=ro", uri=True)
            try:
                for (table,) in db.execute("select name from sqlite_master where type='table'").fetchall():
                    for row in db.execute('select * from "' + table.replace('"', '""') + '"'):
                        out |= {str(v).strip().upper() for v in row if isinstance(v, (str, bytes))}
            finally:
                db.close()
        elif b"\0" in data:
            out = {w.decode() for w in re.findall(rb"[A-Z0-9/]{3,16}", data)}
        else:
            for line in data.decode("utf-8", "ignore").splitlines():
                if line.strip() and line.strip()[0] not in "#!;":
                    out.add(re.split(r"[\s,;]", line.strip().upper())[0])
        return {c for c in out if (s := parse_call(c)) and s.full}

    def add_calls(self, path):
        got = self.read_calls(path)
        self.calls |= got
        self.sources.append(f"{len(got)} calls from {os.path.basename(path)}")

    def add_patterns(self, path):
        n = 0
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = re.fullmatch(r"\s*(\+?)\s*([A-Z0-9@#/]+)\s*", line.upper())
                if m:
                    self.patterns[m.group(2)] = bool(m.group(1)) or self.patterns.get(m.group(2), False)
                    n += 1
        self.sources.append(f"{n} patterns from {os.path.basename(path)}")

    def add_watch(self, given):
        """A file with one call to a line, or calls separated by commas."""
        if os.path.exists(given):
            with open(given, encoding="utf-8", errors="ignore") as f:
                words = [re.split(r"[\s,;]", l.strip())[0] for l in f if l.strip() and l.strip()[0] not in "#!;"]
        else:
            words = re.split(r"[\s,;]+", given)
        words = {w.upper() for w in words if re.search(r"[0-9]", w) and re.search(r"[A-Za-z]", w)}
        if not words:
            raise ValueError(f"No callsigns found in the watch list '{given}'")
        self.watch |= words
        self.sources.append(f"{len(words)} on the watch list")

    def add_folder(self, folder):
        """Everything usable in the local folder of lists."""
        for p in sorted(glob.glob(os.path.join(folder, "*"))):
            name = os.path.basename(p).lower()
            if name.startswith("patt") and name.endswith(".lst"):
                self.add_patterns(p)
            elif name.startswith("watch"):
                self.add_watch(p)
            elif name.endswith((".scp", ".db", ".dta")):
                self.add_calls(p)

    def standing(self, s):
        """How familiar this callsign is: watch, listed, common, seen or unknown."""
        if s.text in self.watch or s.base in self.watch:
            return "watch"
        if s.text in self.calls or s.base in self.calls:
            return "listed"
        if self.patterns and s.full:
            hit = self.patterns.get(pattern_of(s.base))
            if hit is not None:
                return "common" if hit else "seen"
        return "unknown"


# ---------------------------------------------------------------------- the judge
Word = collections.namedtuple("Word", "text conf reading rconf copies", defaults=(None, 0.0, 0))
# text: exactly what was decoded. reading: a different reading suggested by a second look at the signal, or, with
# copies set, by adding up that many repeats of it.

RANK = dict(candidate=0, probable=1, confirmed=2)


def chance(points):
    return 1 / (1 + math.exp(-max(-30, min(30, points))))


class Seen:
    """One decoded word and everything held for and against each reading of it."""
    def __init__(self, text, conf, raw, t, burst):
        self.text, self.conf, self.raw, self.t, self.burst = text, conf, raw, t, burst
        self.reading, self.rconf, self.joined, self.copies = None, 0.0, False, 0
        self.shape, self.grid, self.num = parse_call(text), parse_grid(text), cut_number(text)
        self.ctx, self.for_call, self.for_grid, self.for_number = set(), [], [], []
        self.call_p = self.grid_p = self.number_p = 0.0
        self.label, self.role, self.ambiguous, self.part_of, self.direct, self.twin = "text", "", False, None, False, None


class Result:
    """The present verdict on one callsign or locator on one signal."""
    def __init__(self, kind, text):
        self.kind, self.text = kind, text        # kind: call or grid
        self.level, self.p, self.other_p, self.count, self.role = "candidate", 0.0, 0.0, 0, ""
        self.evidence, self.against, self.raw, self.t, self.pitch = [], [], text, 0.0, 0.0
        self.ambiguous, self.part_of, self.need, self.partial, self.was, self.shown, self.quiet, self.copies = False, None, 0, False, None, True, False, 0

    def as_dict(self):
        d = {k: getattr(self, k) for k in "kind text level count role raw ambiguous part_of need partial was shown copies".split()}
        return dict(d, p=round(self.p, 3), other=round(self.other_p, 3), hz=round(self.pitch), t=round(self.t, 1),
                    evidence=[[round(v, 1), w] for v, w in self.evidence], rival=[[round(v, 1), w] for v, w in self.against])


class Classifier:
    """Follows every signal in the passband and keeps a verdict on each callsign and locator."""
    def __init__(self, settings=None, db=None, expect=()):
        self.set, self.db = settings or Settings(), db or Databases()
        self.expect = set(expect)                # pieces of the contest exchange: grid, nr, ...
        self.tracks, self.results, self.earlier, self.burst, self.changed = [], {}, {}, 0, []
        self.made, self.typed = 0, set()         # typed: calls the operator has entered

    def enter(self, call):
        """A call the operator typed into the logger."""
        self.typed.add(call)
        self.earlier.setdefault(call, .95)

    # -- input
    def feed(self, words, t=0.0, pitch=0.0):
        """One burst of sending: (text, confidence) pairs or Words. Returns a Seen for each piece, in
        order. Verdicts, including changed ones on older words, are in changes()."""
        tr = next((k for k in self.tracks if abs(k["pitch"] - pitch) <= self.set.near_hz), None)
        if tr is None:
            tr = dict(pitch=pitch, seen=[], id=self.made)
            self.made += 1
            self.tracks.append(tr)
        self.burst += 1
        words, new = [w if isinstance(w, Word) else Word(*w) for w in words], []
        for i, w in enumerate(words):
            follow = words[i + 1].text.upper() if i + 1 < len(words) else ""
            text = w.text.upper()
            joined = " " in text
            text = text.replace(" ", "")
            if len(text) > 1:
                text = text.strip(".,=") or text
            pieces = [text] if w.reading or joined else self.pieces(text, tr, follow, new, w.conf)
            for p in pieces:
                s = Seen(p, w.conf, w.text, t, self.burst)
                s.joined = joined
                if w.reading:
                    s.reading, s.rconf, s.copies = w.reading.upper(), w.rconf, w.copies
                new.append(s)
        tr["seen"] += new
        for k in self.tracks:
            while k["seen"] and t - k["seen"][0].t > self.set.minutes * 60:
                k["seen"].pop(0)
        while len(tr["seen"]) > 1 and sum(len(s.text) + 1 for s in tr["seen"]) > self.set.window:
            tr["seen"].pop(0)
        if len(self.results) > 3000:             # a long night: forget the oldest
            for key in sorted(self.results, key=lambda q: self.results[q].t)[:1000]:
                del self.results[key]
        self.judge(tr)
        return new

    def known(self, text, tr=None):
        s = parse_call(text)
        return bool(s and (self.db.standing(s) in ("watch", "listed") or text in self.earlier
                           or (tr and sum(q.text == text for q in tr["seen"]) >= 2)))

    def pieces(self, t, tr, follow="", new=(), conf=1.0):
        """Undo missing spaces, K1ABC5NN or DEK9SAT. A word that reads well whole stays whole."""
        if t in WORDS or len(t) < 4 or self.known(t):
            return [t]
        s = parse_call(t)
        m = re.fullmatch(r"(R|TU|DE|BK)(5NN|599)", t)
        if m and (m.group(1) != "R" or cut_number(follow)):
            return list(m.groups())
        if conf < .7 and re.fullmatch(r"[A-Z](5NN|599)", t) and cut_number(follow) and not self.known(t, tr):
            return [t[0], t[1:]]                 # a doubtful scrap of a letter before 5NN 19
        if t[-1] == "K" and s and s.usual and (self.known(t[:-1], tr) or any(q.text == t[:-1] for q in list(new) + tr["seen"][-12:])):
            return [t[:-1], "K"]
        m = re.fullmatch(r"(.+/[0-9])([A-Z]{2})", t)
        if m and s and self.db.standing(s) == "unknown" and t[-3:] != "3DA" and (h := parse_call(m.group(1))) and h.usual:
            return list(m.groups())              # W1AW/9IN: Indiana follows W1AW/9
        if (s and s.usual) or REPORT.fullmatch(t):
            return [t]
        if len(t) % 2 == 0 and t[:len(t) // 2] == t[len(t) // 2:]:
            half = t[:len(t) // 2]
            if parse_grid(half) or ((h := parse_call(half)) and h.usual):
                return [half, half]
        fits = lambda q: q in WORDS or REPORT.fullmatch(q) or parse_grid(q) or cut_number(q) or (
            (h := parse_call(q)) and h.usual) or q.isdigit()
        for g in GLUE_FRONT:
            if t.startswith(g) and len(t) > len(g):
                rest = self.pieces(t[len(g):], tr, follow)
                if all(fits(q) for q in rest):
                    return [g] + rest
        for g in GLUE_BACK:
            if t.endswith(g) and len(t) > len(g):
                rest = self.pieces(t[:-len(g)], tr, g)
                if all(fits(q) for q in rest):
                    return rest + [g]
        m = re.fullmatch(r"(.{3,}?)(5NN|599)(.{2,})", t)
        if m:
            a, b = self.pieces(m.group(1), tr, m.group(2)), self.pieces(m.group(3), tr, follow)
            if all(fits(q) for q in a + b):
                return a + [m.group(2)] + b
        return [t]

    def retune(self):
        """The radio moved: these signals are gone. Calls already confirmed stay familiar."""
        self.tracks, self.results = [], {}

    def choose(self, name):
        """Change the sensitivity and judge everything again."""
        self.set.choose(name)
        self.earlier = {t: .95 for t in self.typed}      # the rest must pass again
        for tr in self.tracks:
            self.judge(tr)

    # -- judging
    def context(self, seen, i):
        """What stands before and after word i: a set of short names used below."""
        me, c = seen[i], set()
        near = lambda q: q.burst == me.burst or abs(q.t - me.t) < 6
        back = [q for q in seen[max(0, i - 8):i] if near(q)][::-1]
        ahead = [q for q in seen[i + 1:i + 5] if near(q)]
        while back and back[0].text == me.text:
            back.pop(0)
        after = [q for q in ahead if q.text != me.text]
        if back:
            p = back[0].text
            if p == "DE":
                c.add("after_de")
            k = 0
            while k < min(4, len(back)) and back[k].text not in CQ_WORDS and (
                    back[k].text in CQ_TARGETS or back[k].text.isdigit() and len(back[k].text) <= 3 and k < 2
                    # one word nobody has listed, such as a new contest's name: CQ XYZ K9SAT
                    or k == 0 and back[k].text.isalpha() and 1 < len(back[k].text) <= 8 and back[k].text not in WORDS | LINKS | GRID_WORDS):
                k += 1
            if k < min(5, len(back)) and back[k].text in CQ_WORDS:
                c.add("after_cq")
            k = 0
            while k < min(3, len(back)) and back[k].text in LINKS:
                k += 1
            if k < len(back):
                if back[k].text in GRID_WORDS:
                    c.add("after_grid_word")
                elif back[k].text == "QTH":
                    c.add("after_qth")
                elif back[k].text in RIG_WORDS:
                    c.add("after_rig")
                elif back[k].text in ("NAME", "OP"):
                    c.add("after_name")
            for q in back[:3]:
                if REPORT.fullmatch(q.text) or q.text == "RST":
                    c.add("after_report")
                    break
                if not (q.num or q.text in LINKS or q.text == "R"):
                    break
            if back[0].burst == me.burst and back[0].shape and back[0].shape.full and not parse_grid(back[0].text):
                c.add("after_call")
            if p in ("TU", "R", "73"):
                c.add("after_tu")
        if after and after[0].burst == me.burst:
            n = after[0].text
            if n == "DE":
                c.add("before_de")
            elif REPORT.fullmatch(n) or n in ("UR", "RST"):
                c.add("before_report")
            elif n in ENDINGS:
                c.add("before_ender")
        return c

    WHY = dict(
        prefix_ok="starts with an issued country prefix", prefix_bad="no country uses this prefix",
        long_digits="several figures in a row, as special-event calls have", long_suffix="long suffix",
        digit_in_suffix="figures inside the suffix", short_call="very short call", no_separate_digit="figure belongs to the prefix",
        incomplete="part of the call is missing", after_de="sent right after DE", after_cq="sent after CQ, TEST or QRZ",
        before_de="followed by DE: the station being called", before_report="followed by a report",
        before_ender="followed by K, UP, TEST or similar", after_tu="sent after TU or R",
        call_after_grid_word="sent after GRID or LOC", call_after_report="sent after a report",
        call_in_grid_slot="this contest sends a grid here", call_after_qth="sent after QTH", after_rig="sent after RIG or ANT", after_name="sent after NAME or OP",
        joined="two pieces put together", reread="a second look at the signal fits this better",
        grid4="has the form of a 4-character locator", grid6="has the form of a 6-character locator",
        grid8="has the form of a long locator", grid_cut="figures were cut", grid_after_word="sent after GRID or LOC",
        grid_after_qth="sent after QTH", grid_after_report="sent after a report", grid_after_call="sent after a callsign",
        grid_expected="this contest sends a grid", grid_after_de="DE is followed by a callsign",
        grid_after_cq="CQ is followed by a callsign", grid_before_report="reports follow callsigns",
        number="figures and cut letters only", number_after_report="sent after a report", number_expected="this contest sends a number",
        number_after_cq="CQ and DE are followed by a callsign")

    def add(self, to, key, why=None):
        to.append((self.set.weights[key], why or self.WHY[key]))

    def copy_quality(self, to, conf):
        k = "clear" if conf >= .9 else "shaky" if conf >= .4 else "poor"
        if conf >= .9 or conf < .7:
            to.append((self.set.weights[k], f"weakest letter {conf:.0%} sure"))

    def call_points(self, s, shape, ctx):
        e = [(self.set.weights["call_start"], "has the form of a callsign" if shape.full else "has a letter and a figure")]
        for n in shape.notes:
            self.add(e, n)
        self.add(e, "prefix_ok" if itu_prefix(shape.base) else "prefix_bad")
        for k in ("after_de", "after_cq"):
            if k in ctx:
                self.add(e, k)
                break
        for k in ("before_de", "before_report", "before_ender"):
            if k in ctx:
                self.add(e, k)
        if "after_tu" in ctx:
            self.add(e, "after_tu")
        direct = ctx & {"after_de", "after_cq", "before_de"}
        if "after_grid_word" in ctx and not direct:
            self.add(e, "call_after_grid_word")
        elif "after_qth" in ctx and s.grid and not direct:
            self.add(e, "call_after_qth")
        elif "after_report" in ctx and s.grid and not direct:
            self.add(e, "call_after_report")
        if "grid" in self.expect and s.grid and not direct and "before_report" not in ctx:
            self.add(e, "call_in_grid_slot")
        for k in ("after_rig", "after_name"):
            if k in ctx and not direct:
                self.add(e, k)
        st = self.db.standing(shape)
        if st != "unknown":
            self.add(e, dict(watch="watch", listed="listed", common="pattern_common", seen="pattern_seen")[st],
                     dict(watch="on your watch list", listed="in the callsign list", common="a common callsign pattern",
                          seen="a known callsign pattern")[st])
        if shape.text in self.earlier:
            self.add(e, "earlier", "confirmed earlier in this session")
        return e

    def grid_points(self, s, ctx):
        e = []
        self.add(e, "grid4" if len(s.grid) == 4 else "grid6" if len(s.grid) == 6 else "grid8")
        if s.grid != s.text:
            self.add(e, "grid_cut")
        for k, w in (("after_grid_word", "grid_after_word"), ("after_qth", "grid_after_qth"), ("after_report", "grid_after_report"),
                     ("after_call", "grid_after_call")):
            if k in ctx and not ("after_cq" in ctx and k == "after_qth"):
                self.add(e, w)
                break
        if "grid" in self.expect:
            self.add(e, "grid_expected")
        if "after_de" in ctx:
            self.add(e, "grid_after_de")
        elif "after_cq" in ctx:
            self.add(e, "grid_after_cq")
        if "before_report" in ctx:
            self.add(e, "grid_before_report")
        return e

    def judge(self, tr):
        """Weigh every word still in the buffer again, in the light of everything heard since."""
        seen, w, extra = tr["seen"], self.set.weights, []
        total = lambda e: sum(v for v, _ in e)
        for i, s in enumerate(seen):
            ctx = s.ctx = self.context(seen, i)
            s.direct = bool(ctx & {"after_de", "after_cq", "before_de"})
            s.part_of, s.twin, s.for_call, s.for_grid, s.for_number = None, None, [], [], []
            if s.text in WORDS or REPORT.fullmatch(s.text) or s.text.isdigit():
                s.label = "report" if REPORT.fullmatch(s.text) else "number" if s.text.isdigit() else "word"
                s.shape = None
                s.grid = None
            if s.shape:
                s.for_call = self.call_points(s, s.shape, ctx)
                if s.joined:
                    self.add(s.for_call, "joined")
                self.copy_quality(s.for_call, s.conf)
            if s.grid:
                s.for_grid = self.grid_points(s, ctx)
                self.copy_quality(s.for_grid, s.conf)
            if s.shape and s.num:
                self.add(s.for_number, "number")
                if "after_report" in ctx:
                    self.add(s.for_number, "number_after_report")
                if self.expect & {"nr", "cqz", "itu", "mbr", "check", "age"}:
                    self.add(s.for_number, "number_expected")
                if s.direct:
                    self.add(s.for_number, "number_after_cq")
            s.role = ("called" if ctx & {"before_de"} or ("before_report" in ctx and "after_de" not in ctx) else
                      "sending" if ctx & {"after_de", "after_cq"} or (ctx & {"after_tu", "before_ender"}) else "")
            if s.reading and (r := parse_call(s.reading)) and r.full and s.reading != s.text:
                v = Seen(s.reading, s.rconf, s.raw, s.t, s.burst)
                v.direct, v.role, v.ctx, v.reading = s.direct, s.role, ctx, s.text
                v.for_call = self.call_points(v, r, ctx)
                v.copies = s.copies
                self.add(v.for_call, "combined" if s.copies else "reread", f"put together from {s.copies} copies of this signal" if s.copies else None)
                self.copy_quality(v.for_call, s.rconf)
                extra.append(v)
        # a call broken by a false space, K9 SAT: offered beside the two pieces, never instead of them
        for a, b in zip(seen, seen[1:]):
            if a.burst == b.burst and a.shape and "/" not in a.text and re.fullmatch(r"[A-Z]{1,4}", b.text) and (
                    b.text not in WORDS or (
                        not a.shape.full and a.ctx & {"after_de", "after_cq"} and b.text not in ENDINGS | {"DE", "UR", "TU", "ES"})) and not a.reading:
                t = a.text + b.text
                r = parse_call(t)
                if r and r.usual and ((not a.shape.full and a.ctx & {"after_de", "after_cq"}) or self.known(t, tr)):
                    v = Seen(t, min(a.conf, b.conf), a.raw + " " + b.raw, a.t, a.burst)
                    v.joined, v.direct, v.role, v.ctx = True, a.direct, a.role, a.ctx
                    v.for_call = self.call_points(v, r, a.ctx)
                    self.add(v.for_call, "joined")
                    self.copy_quality(v.for_call, v.conf)
                    extra.append(v)
        both = [s for s in seen + extra if s.shape]
        count = collections.Counter(s.text for s in seen if s.shape)
        joins = collections.Counter(s.text for s in extra if s.joined)
        everywhere = [s for k in self.tracks for s in k["seen"] if s.ctx]
        as_grid = {s.text for s in everywhere if s.grid and "after_grid_word" in s.ctx and not s.direct}
        as_call = {s.text for s in everywhere if s.shape and s.shape.full and s.direct}
        heard = collections.Counter(s.text for k in self.tracks for s in k["seen"] if s.shape and s.shape.full)
        strength = {}
        for s in both:
            strength[s.text] = max(strength.get(s.text, -99), total(s.for_call))
        for s in both:
            n = count[s.text] + joins[s.text]
            if n > 1:
                s.for_call.append((min(w["repeat_most"], w["repeat"] * (n - 1)), f"decoded {n} times on this signal"))
            if s.text in as_grid and not s.direct and "after_grid_word" not in s.ctx:
                s.for_call.append((-w["named_grid"], "sent after GRID or LOC another time"))
            pat = re.compile(re.escape(s.text).replace(r"\?", "[A-Z0-9]{1,2}"))
            rivals = [c for c in count if c != s.text and parse_call(c).full]
            rivals += [c for c in joins if c not in rivals and c != s.text]
            whole = [c for c in rivals if len(c) > len(s.text.replace("?", "")) >= 2 and pat.search(c)
                     and c.split("/")[0] != s.text and (not s.shape.full or count[c] + joins[c] > n)]
            if whole:
                s.part_of = max(whole, key=lambda c: (count[c] + joins[c], strength.get(c, -99)))
                self.add(s.for_call, "fragment", f"a fragment of {s.part_of}")
                continue
            near = [c for c in rivals if abs(len(c) - len(s.text)) < 2 and distance(c, s.text) == 1
                    and count[c] >= 2 and count[c] > 2 * count[s.text] - 1]
            if near and s.shape.full and self.db.standing(s.shape) not in ("watch", "listed"):
                s.part_of = max(near, key=lambda c: count[c])
                self.add(s.for_call, "miscopy", f"probably a miscopy of {s.part_of}, decoded {count[s.part_of]} times")
            # counted over the whole passband: both ends of a contact are often a little apart in pitch
            twin = [c for c, k in heard.items() if len(c) == len(s.text) and k > heard[s.text] and distance(c, s.text) == 1]
            if twin and not s.part_of and self.db.standing(s.shape) not in ("watch", "listed"):
                s.twin = max(twin, key=lambda c: count[c])
                s.for_call.append((0.0, f"held back: {s.twin}, one letter different, was decoded more often"))
        grids = collections.Counter(s.grid for s in seen if s.grid)
        for s in seen:
            if s.grid and not s.direct and "after_grid_word" not in s.ctx:
                if s.text in as_grid:
                    s.for_grid.append((w["named_grid"], "sent after GRID or LOC another time"))
                if s.text in as_call:
                    s.for_grid.append((-w["named_call"], "sent after CQ or DE another time"))
            if s.grid and grids[s.grid] > 1 and not s.direct:
                self.add(s.for_grid, "grid_repeat", f"decoded {grids[s.grid]} times on this signal")
        for s in seen + extra:
            if not (s.shape or s.grid):
                if s.label not in ("word", "report", "number"):
                    s.label = "text"
                continue
            c, g = total(s.for_call) if s.shape else -30, total(s.for_grid) if s.grid else -30
            m = total(s.for_number) if s.for_number else -30
            s.call_p, s.grid_p, s.number_p = chance(c), chance(g), chance(m)
            s.ambiguous = bool(s.shape and s.shape.full and s.grid) and abs(c - g) < 2.5
            s.label = "number" if m > c and m > g else "grid" if g > c and g > -2 else "call" if s.shape else "text"
        # letters the decoder itself doubts may hint at a call, but never confirm one
        self.clear = collections.Counter(s.text for s in seen if s.shape and s.conf >= .5)
        self.verdicts(tr, seen, extra, count, joins)

    def verdicts(self, tr, seen, extra, count, joins):
        now = {}
        for s in seen + extra:
            for kind, text in (("call", s.text), ("grid", s.grid)):
                e = s.for_call if kind == "call" else s.for_grid
                if not e or (s.label != kind and not s.ambiguous):
                    continue
                if kind == "call" and not s.shape.full and not s.direct and self.db.standing(s.shape) == "unknown" and not s.part_of:
                    continue                     # a loose piece: kept in the text, not put forward as a callsign
                r, p = now.get((kind, text)), s.call_p if kind == "call" else s.grid_p
                if r and r.p >= p:
                    r.role = r.role or s.role
                    continue
                n = Result(kind, text)
                n.p, n.other_p = p, s.grid_p if kind == "call" else s.call_p
                n.evidence, n.against = e, s.for_grid if kind == "call" else s.for_call
                n.role, n.raw, n.t, n.pitch, n.ambiguous, n.part_of = s.role or (r.role if r else ""), s.raw, s.t, tr["pitch"], s.ambiguous, s.part_of if kind == "call" else None
                n.partial, n.copies = kind == "call" and not s.shape.full, s.copies if kind == "call" else 0
                n.direct, n.shape, n.conf, n.twin = s.direct, s.shape, s.conf, s.twin
                now[kind, text] = n
        S = self.set
        for (kind, text), r in now.items():
            if kind == "call":
                r.count = count[text] + joins[text]
                st = self.db.standing(r.shape)
                r.need = S.repeats[st]
                if any(s.direct for s in seen + extra if s.text == text) and r.need > 2 and itu_prefix(r.shape.base):
                    r.need = max(2, r.need - S.context)
                if text in self.earlier and (r.twin or r.part_of) and text not in self.typed:
                    del self.earlier[text]       # confirmed too soon: a better copy has turned up
                if text in self.earlier:
                    r.need = 1
                sure = r.p >= S.confirm and self.clear[text] >= r.need and not (r.ambiguous or r.part_of or r.twin)
                r.level = "confirmed" if sure else "probable" if r.p >= S.probable and not r.part_of else "candidate"
                if r.partial and st not in ("watch", "listed"):
                    r.level = "candidate"
                if r.p >= S.confirm and self.clear[text] < r.need:
                    r.evidence = r.evidence + [(0.0, f"needs {r.need} clear copies to be confirmed, has {self.clear[text]}")]
            else:
                r.count = sum(s.grid == text for s in seen)
                r.level = ("confirmed" if r.p >= S.confirm and not r.ambiguous else "probable" if r.p >= S.probable and not r.ambiguous
                           else "candidate")
            r.shown = r.p >= S.show or r.level != "candidate"
        for key, r in now.items():
            old = self.results.get((tr["id"],) + key)
            if old is None or (old.level, old.role, old.ambiguous, old.part_of, old.shown) != (
                    r.level, r.role, r.ambiguous, r.part_of, r.shown):
                r.was = old.level if old else None
                self.changed.append(r)
            elif (old.count, old.part_of) != (r.count, r.part_of) or abs(old.p - r.p) > .02:
                r.was, r.quiet = r.level, True   # same verdict on more evidence
                self.changed.append(r)
            self.results[(tr["id"],) + key] = r
            if key[0] == "call" and r.level == "confirmed":
                self.earlier[r.text] = max(r.p, self.earlier.get(r.text, 0))
        held = {(k, s.text if k == "call" else s.grid) for s in seen + extra for k in ("call", "grid")}
        for key in [k for k in self.results if k[0] == tr["id"] and k[1:] not in now and k[1:] in held]:
            r = self.results.pop(key)            # judged differently now, such as a call that proved to be a grid
            r.was, r.level = r.level, "withdrawn"
            self.changed.append(r)

    # -- output
    def changes(self):
        out, self.changed = self.changed, []
        return out

    def result(self, text, kind="call"):
        hits = [r for k, r in self.results.items() if k[1] == kind and k[2] == text]
        return max(hits, key=lambda r: r.p, default=None)

    def spots(self):
        """Confirmed stations heard sending, the only ones fit to publish."""
        return [r for r in self.results.values() if r.kind == "call" and r.level == "confirmed" and r.role == "sending"]


def explain(r, indent="    "):
    """The evidence for one verdict, in words."""
    out = [f"{indent}{r.p:.0%} as a {'callsign' if r.kind == 'call' else 'grid locator'}:"]
    out += [f"{indent}  {v:+5.1f}  {why}" for v, why in r.evidence]
    if r.against:
        out.append(f"{indent}{r.other_p:.0%} as a {'grid locator' if r.kind == 'call' else 'callsign'}:")
        out += [f"{indent}  {v:+5.1f}  {why}" for v, why in r.against]
    return "\n".join(out)


NAMES = dict(confirmed="CONFIRMED", probable="PROBABLE", candidate="UNCONFIRMED", withdrawn="WITHDRAWN")


def headline(r):
    kind = "grid" if r.kind == "grid" else "partial call" if r.partial else "call"
    tail = f", fragment or miscopy of {r.part_of}" if r.part_of else ", could be a call or a grid" if r.ambiguous else ""
    if r.level == "withdrawn":
        return f"[WITHDRAWN {kind}] {r.text}: later copy fits another reading better"
    tail += f", put together from {r.copies} copies" if r.copies and not r.count else ""
    return f"[{NAMES[r.level]} {kind}] {r.text}  {r.p:.0%}" + (f", {r.role}" if r.role and r.kind == "call" else "") + tail
