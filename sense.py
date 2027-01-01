"""Reads doubtful words by their sense, as a listener does, in bulletins and conversations.

Never used in contests. What was heard is never thrown away: this only offers a second reading beside it.

  - Letters that were heard clearly are never changed. A letter is replaced, dropped or added only where the
    network itself was in doubt, and only if the sound fits the new word nearly as well.
  - CW shorthand (ES, UR, FB, TNX, HW, 73, Q signals...) counts as words, so it is not "corrected" into English.
  - Callsigns, reports, numbers, grids, and the words after NAME, OP or QTH never have a letter changed.
  - Spaces are moved where the sender's spacing was loose: KEY ING, BUTHVE ABUG. Only if every piece makes sense.
  - Some senders break a letter in two, so that W comes out as AT, or O as MT. The dots and dashes are the
    same ones, only grouped differently.
  - Two good answers, or an odd word sent more than once: left as it was heard.
"""
import math
import os
import re

MORSE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", (
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
    "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.").split()))

# How common, on the Zipf scale (THE is 7.7, a rare word 2.5). In conversations these are as common as English.
SHORT = {}
for _level, _words in {
    6.8: "DE ES UR TU K R BT HR FB RR A I TO OF IN IS IT ON BE AS AT BY MY OR WE AN SO ME IF UP DO NO US GO AM HE",
    6.3: "BK KN OM 73 RST TNX FER QSO RIG ANT WX HW CPY NAME OP QTH SKN HI CQ AR SK PSE GL GE GM GA ABT WATTS HNY GN OK",
    5.8: "VY AGN BTU CUL CU CUAGN DX DR GUD HPE HV NW NR NIL PWR QRM QRN QSB QSY QRP QRO QRT QRQ QRS QRV QRZ QSL QRL QRX SIG SIGS SRI TEMP "
         "TKS TNG WKD WKG WL WUD CUD SHUD WID XYL YL YR YRS OLD AGE HAM BUG KEY KEYER PADDLE PADDLES STRAIGHT SKCC NAQCC FISTS CWOPS "
         "DIPOLE VERTICAL YAGI LOOP EFHW INV VEE DBLR BEAM RADIAL RADIALS FT FEET MTR MTRS WPM SWR FIST SOLID TEST EL OC "
         "FTDX ICOM YAESU KENWOOD ELECRAFT HEATHKIT COLLINS DRAKE TENTEC HAMMARLUND HALLICRAFTERS VIBROPLEX BENCHER BEGALI NYE JUNKER HSCW "
         "SKED TEMPS DEG F C NICE COLD SUNNY CLDY CLOUDY RAIN SNOW WARM COOL CONDX COND HPY HAPPY NEW YEAR ALL WL BCNU GB GD BD",
    5.2: "EST PST CST MST EDT PDT CDT MDT UTC GMT INFO PHOTO RCVR RX TX XMTR XCVR TRX AMP HAMMING HAMS OPERATING TUNER VFO XTAL KW QRPP QRG QST ARRL HQ POTA SOTA WAS DXCC WKS WK MIN MINS HRS SEC ABOUT "
         "B4 BC BCI TVI BURO CFM CK CL CLG CNT CONGRATS CUZ DA DN EVE FM FONE GG GND GUHOR HH LID LSN LW MA MSG N ND NCS OPS OT PT RCD RCVD "
         "RPT SA SASE SED SEZ SN SKEDS STN STNS TFC THT THX TMW TT TXT UNLIS VERT VIA WRK WRKD WX WID XMAS XCUS YDAY ZUT HVE HVY LTG GRT "
         "WNT LIC TECH EXTRA GENERAL NOVICE ADV RETIRED RTRD ENJOY ENJOYED PLS MNI MNY TRNG FREQ KHZ MHZ COAX LOOPS BAZOOKA DELTA DOUBLET "
         "OCF EFLW LONGWIRE HEXBEAM G5RV BALUN UNUN INVERTED WINDOM TRIBANDER ATTIC TOWER EA PRI SEC SVY TUFF LTL GONNA SOLAR FLUX WUDNT CUDNT SHUDNT DONT CANT WONT DIDNT ISNT WASNT IVE THATS",
    4.9: "AK AZ CA CO CT FL IA ID IL KS KY LA MD MI MN MO MS MT NC NE NH NJ NM NV NY OH PA RI SC SD TN UT VA VT WA WI WV WY ONT QC",
}.items():
    for _w in _words.split():
        SHORT.setdefault(_w, _level)

CALL = re.compile(r"(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9]{1,2}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?$")
REPORT = re.compile(r"[1-5][1-9N][1-9N]$")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?[A-Z]?$|[0-9]+/[0-9]+$|[0-9]+(?:ST|ND|RD|TH|FT|M|W|KW|WPM|YRS|F|C|Z|MHZ|KHZ)$")
GRID = re.compile(r"[A-R]{2}[0-9]{2}(?:[A-X]{2})?$")
MARKS = set("=.,?/-+:;'\"()@&!$")
LN10 = math.log(10)


def code(word):
    return "".join(MORSE[c] for c in word)


class Sense:
    DOUBT = .9           # letters surer than this are never changed
    UNKNOWN = 7.0        # nats: an unlisted word, before its letters
    LETTER = 2.7         # nats for each letter of an unlisted word
    JOIN = 4.0           # removing a space that was heard
    CUT = 3.0            # adding one that was not
    CHANGE = 4.0         # changing any letter, on top of what the sound says against it
    REGROUP = 2.0        # the same dots and dashes grouped differently, for each letter that moves
    CLOSE = 2.0          # a second answer this near the best one: leave the word alone
    GAIN = 4.0           # a changed line must make at least this much more sense than the line as heard
    LONGEST = 15
    PAIRS = set("DE ES UR HR FB RR BT OM OP HW CQ IT IS IN TO SO MY OK WX BK CA AM IF ON OF GE GA GM GL KN TX HI".split())
    CLEAR = .6           # this much of a line must make sense before any letter in it is questioned

    def __init__(self, path=None):
        self.words = {}
        try:
            with open(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "words.txt"), encoding="utf-8") as f:
                for line in f:
                    if line[0] != "#":
                        w, z = line.split()
                        self.words[w] = int(z) / 10
        except OSError:
            pass                                 # without the list, nothing is ever repaired
        self.ready = bool(self.words)
        for w, z in SHORT.items():
            self.words[w] = max(z, self.words.get(w, 0))
        self.near, self.codes = {}, {}
        for w, z in self.words.items():
            if not w.isalpha():
                continue
            if len(w) >= 4:
                for i in range(len(w)):
                    self.near.setdefault(w[:i] + w[i + 1:], []).append(w)
            if len(w) >= 2:
                self.codes.setdefault(code(w), []).append(w)
        self.reset()

    def reset(self):
        """A new frequency: what this contact's operators use as words no longer counts."""
        self.sent, self.pairs = {}, {}

    def note(self, words):
        """Words as heard. One that comes again is the operator's own."""
        for i, w in enumerate(words):
            if len(w) >= 2:
                self.sent[w] = self.sent.get(w, 0) + 1
            both = w + (words[i + 1] if i + 1 < len(words) else "")
            if both != w and CALL.match(both) and not CALL.match(w) and not CALL.match(words[i + 1]):
                self.pairs[both] = self.pairs.get(both, 0) + 1     # a call always sent with a gap in it: KG 5IEE

    # ---- how likely is a word?
    def cost(self, w):
        z = self.words.get(w)
        if z is not None:
            return (9 - z) * LN10 * .75
        seen = self.sent.get(w, 0)
        if CALL.match(w):
            return 7.0 if seen or self.pairs.get(w, 0) >= 2 else 13.0
        if REPORT.match(w):
            return 7.0
        if NUMBER.match(w):
            return 5.0 + 1.5 * len(w)
        if set(w) == {"E"} or set(w) == {"T"}:
            return 4.0 + 1.5 * len(w)            # an error signal, or tuning up
        own = self.UNKNOWN + self.LETTER * len(w)
        return min(own, 12.0) if seen >= 2 and len(w) >= 3 else own

    def makes_sense(self, w):
        return bool(self.words.get(w, 0) >= 3.5 or CALL.match(w) or REPORT.match(w) or NUMBER.match(w))

    def known(self, w):
        return w in self.words or self.sent.get(w, 0) >= 2

    def changes(self, letters, sure):
        """Known words one doubtful letter away from these."""
        w, got = "".join(letters), set()
        if len(w) >= 4:
            for i in range(len(w)):
                if sure[i] < self.DOUBT:
                    d = w[:i] + w[i + 1:]
                    if len(d) >= 4 and d in self.words:
                        got.add(d)               # one letter too many
                    for c in self.near.get(d, ()):
                        if len(c) == len(w) and c[:i] == w[:i] and c[i + 1:] == w[i + 1:]:
                            got.add(c)           # one letter wrong
            for c in self.near.get(w, ()):       # one letter missing: beside a doubtful one
                i = next((i for i in range(len(w)) if c[i] != w[i]), len(w))
                if min(sure[max(0, i - 1):i + 1] or [1]) < self.DOUBT:
                    got.add(c)
        got.discard(w)
        return got

    def twin(self, w, z):
        """Is there a fairly common word just one wrong letter from this?"""
        return any(len(c) == len(w) and self.words[c] >= z and sum(p != q for p, q in zip(c, w)) == 1
                   for i in range(len(w)) for c in self.near.get(w[:i] + w[i + 1:], ()))

    def regroup(self, w):
        """Known words made of the same dots and dashes."""
        k = code(w)
        return [c for c in self.codes.get(k, ()) if c != w] if len(k) >= 5 else []

    @staticmethod
    def moved(a, b):
        """How many letter boundaries differ between two groupings of the same dots and dashes."""
        def edges(w):
            s, n = set(), 0
            for c in w:
                n += len(MORSE[c]); s.add(n)
            return s
        return len(edges(a) ^ edges(b))

    # ---- one line
    def read(self, chars, score=None, gaps=None):
        """chars: [(letter or space, time, confidence)]. score(i, j, [texts]) -> how well each text fits the sound
        under letters i to j, in nats. Returns [(word, heard)], heard being None where nothing was changed."""
        L, space = [], []
        for c, t, p in chars:
            if c == " ":
                if space:
                    space[-1] = True
            else:
                L.append((c, p)); space.append(False)
        n = len(L)
        if not n or not self.ready:
            return []
        gap = [self.CUT if not s else 0.0 for s in space] if gaps is None else gaps
        join = lambda k: self.JOIN if space[k] else 0.0
        if score:                                # letters are only guessed at in a line that mostly makes sense already
            first = self.read(chars, None, gaps)
            good = sum(len(w.strip("".join(MARKS))) for w, _ in first if self.makes_sense(w.strip("".join(MARKS))))
            if good < self.CLEAR * sum(c not in MARKS for c, _ in L):
                return first
        protect = self.protected(L, space)
        best, back = [0.0] + [1e18] * n, [None] * (n + 1)
        for a in range(n):
            if best[a] > 1e17:
                continue
            joins = 0.0
            for b in range(a + 1, n + 1):
                if b - a > 1:
                    joins += join(b - 2)
                if joins > 2 * self.JOIN:
                    break
                w = "".join(c for c, _ in L[a:b])
                if len(w) > 1 and any(c in MARKS for c in w) and not re.fullmatch(r"[A-Z0-9]+/[A-Z0-9]+|[0-9]+\.[0-9]+", w):
                    continue
                natural = self.spaced(space, a, b, L)
                if b - a > self.LONGEST and not natural:
                    continue
                if not natural and w not in MARKS and not self.sensible(w, L, a, b, space):
                    w = None
                edge = 0.0 if b == n or space[b - 1] or L[b - 1][0] in MARKS or L[b][0] in MARKS else gap[b - 1]
                if w is None:                    # the spaces would leave a scrap: only a repaired word may go here
                    w = "".join(c for c, _ in L[a:b])
                    options = []
                    if w.isalpha() and score and not any(protect[a:b]) and len(w) >= 4:
                        options = self.others(w, a, b, [p for _, p in L[a:b]], score, space, L)
                elif w in MARKS:
                    options = [(w, 0.5)]
                else:
                    c = self.cost(w)
                    c += self.pieces(a, b, space, L)
                    if not natural and not any(space[a:b - 1]):      # part of a longer word: its letters had better be right
                        c += 3.0 * sum(p < self.DOUBT for _, p in L[a:b]) + 3.0 * (b - a == 1)
                        i, j = a, b
                        while i and not space[i - 1] and L[i - 1][0] not in MARKS:
                            i -= 1
                        while j < n and not space[j - 1] and L[j][0] not in MARKS:
                            j += 1
                        c += 3.0 * self.twin("".join(q for q, _ in L[i:j]), 5.0)     # UROM is FROM, not UR OM
                    options = [(w, c)]
                    if not self.known(w) and w.isalpha() and score and not any(protect[a:b]):
                        options += self.others(w, a, b, [p for _, p in L[a:b]], score, space, L)
                for text, c in options:
                    v = best[a] + c + joins + edge
                    if v < best[b]:
                        best[b], back[b] = v, (a, text)
        # the line exactly as it was heard, for comparison
        plain, b, heard = 0.0, n, []
        cut = [0] + [k + 1 for k in range(n - 1) if space[k]] + [n]
        for i, j in zip(cut, cut[1:]):
            w = "".join(c for c, _ in L[i:j])
            heard.append((i, j, w))
            plain += sum(.5 if q in MARKS else self.cost(q) for q in re.findall(r"[A-Z0-9]+(?:[/.][A-Z0-9]+)*|[^A-Z0-9]", w))
        out, b = [], n
        while b:
            a, text = back[b]
            out.append((a, b, text)); b = a
        return self.merge(out[::-1], heard, L, space)

    def others(self, w, a, b, sure, score, space, L):
        """Other words this could be: [(word, cost)]. None at all if two of them are about as good."""
        got = []
        if sum(c not in "EISHT5" for c in w) < 2:
            return []                            # pulses and crackle read as dots
        near = self.changes(w, sure)
        natural, whole = self.spaced(space, a, b, L), self.ends(space, a, b, L)
        if not whole or len(w) < (4 if natural else 7):
            near = set()
        if near:
            near = sorted(near, key=self.cost)[:24]
            fit = score(a, b, [w] + near)
            got += [(self.cost(c) + self.CHANGE + max(0.0, fit[0] - f), c, self.words[c] >= (
                5.6 if len(c) == 4 else 4.8 if len(c) == 5 else 3.5) and len(c) >= (4 if natural else 7)) for c, f in zip(near, fit[1:])]
        if natural and not self.twin(w, 4.5):
            got += [(self.cost(c) + 1.0 + self.REGROUP * self.moved(w, c), c, 3 <= len(c) < len(w) and self.words[c] >= 5.3)
                    for c in self.regroup(w)]
        got.sort()
        # Rarer words are never offered, but they still count as a second good answer.
        if not got or not got[0][2] or len(got) > 1 and got[1][0] - got[0][0] < self.CLOSE:
            return []
        return [(got[0][1], got[0][0])]

    def sensible(self, w, L, a, b, space):
        """May this stand as a word though it was not sent as one? Short scraps must be very common words."""
        z = self.words.get(w, 0)
        joined, whole = any(space[a:b - 1]), self.ends(space, a, b, L)
        first = a == 0 or space[a - 1] or L[a - 1][0] in MARKS
        if len(w) == 1:                          # K9SATK, IWAS, TOA
            digit = any(c.isdigit() for c, _ in L[max(0, a - 1):a])
            return w in ("IK" if first else "AK") and not digit
        if joined and set(w) <= set("EISH5"):    # pulses and crackle
            return False
        if joined and not whole and len(w) < 5:  # part of one word joined to another: long words only
            return False
        if len(w) == 2:
            return w in self.PAIRS or whole and joined and z >= 6
        if len(w) == 3:
            return z >= 5.2
        if z:
            return z >= (3.0 if whole else 4.2)
        if CALL.match(w):
            if self.sent.get(w, 0) or self.pairs.get(w, 0) >= 2:
                return True                      # its owner sent it whole as well
            return not joined and "".join(c for c, _ in L[max(0, a - 2):a]) == "DE"
        return bool(REPORT.match(w)) and not joined

    def pieces(self, a, b, space, L):
        """Extra cost of joining pieces that are common words already, as in MARS HALL or FOR M."""
        cut = [a] + [k + 1 for k in range(a, b - 1) if space[k]] + [b]
        if len(cut) == 2:
            return 0.0
        parts = ["".join(c for c, _ in L[i:j]) for i, j in zip(cut, cut[1:])]
        return 4.0 * sum(self.words.get(p, 0) >= 4.5 and len(p) > 1 for p in parts)

    @staticmethod
    def spaced(space, a, b, L):
        """Was this sent as a word of its own, between spaces or punctuation marks?"""
        return (a == 0 or space[a - 1] or L[a - 1][0] in MARKS or L[a][0] in MARKS) and \
            (b == len(space) or space[b - 1] or L[b - 1][0] in MARKS or L[b][0] in MARKS) and not any(space[a:b - 1])

    @staticmethod
    def ends(space, a, b, L):
        """Do the sender's own word breaks fall at both ends?"""
        return (a == 0 or space[a - 1] or L[a - 1][0] in MARKS) and (b == len(space) or space[b - 1] or L[b][0] in MARKS)

    def protected(self, L, space):
        """Letters of words that follow NAME, OP, QTH or a callsign's DE: names and places are not guessed at."""
        out, left, w = [], 0, ""
        for i, (c, _) in enumerate(L):
            w += c
            out.append(left > 0)
            if i == len(L) - 1 or space[i] or c in MARKS:
                q = w.strip("".join(MARKS))
                if q in ("NAME", "OP", "QTH", "DE"):
                    left = 1 if q == "DE" else 2
                elif q not in ("IS", "HR", "HERE", "MY", "NEAR", ""):
                    left = 0 if c in MARKS else max(0, left - 1)
                w = ""
        return out

    def merge(self, got, heard, L, space):
        """Pairs each new word with what was heard there. Marks go back beside the word they followed."""
        out = []
        for a, b, text in got:
            raw = "".join(c for c, _ in L[a:b])
            if out and (text in MARKS or L[a - 1][0] in MARKS) and not space[a - 1]:
                out[-1][0] += text; out[-1][1] += raw; out[-1][3] = b
                out[-1][4] = out[-1][4] or raw != text or any(space[a:b - 1])
            else:
                out.append([text, raw, a, b, raw != text or any(space[a:b - 1])])
        # a changed word shows the heard letters with their spaces
        res = []
        for text, raw, a, b, changed in out:
            new_edge = (a and not space[a - 1]) or (b < len(L) and not space[b - 1])
            if changed or new_edge:
                h = "".join(L[i][0] + (" " if space[i] and i < b - 1 else "") for i in range(a, b))
                res.append((text, ("" if not a or space[a - 1] else "_") + h + ("" if b == len(L) or space[b - 1] else "_")))
            else:
                res.append((text, None))
        return res


def second_reading(sense, chars, post, index, frame, low=.7):
    """A finished burst read for its sense: [(word, changed)], or None when it reads the same as it was heard.
    Words left alone keep small letters for the doubtful ones."""
    import combine                               # needs PyTorch, which the rest of this file does not
    burst = combine.Burst(chars, post, frame)
    got = sense.read(chars, lambda i, j, texts: combine.scores(burst.piece(i, j), texts, index).tolist())
    sense.note("".join(c for c, _, _ in chars).split())
    if not any(heard is not None for _, heard in got):
        return None
    letters, at, out = burst.c, 0, []
    for text, heard in got:
        n = len(text) if heard is None else sum(c not in " _" for c in heard)
        seen = "".join(c if p >= low else c.lower() for c, _, p in letters[at:at + n])
        at += n
        out.append((seen if heard is None else text, heard is not None))
    return out
