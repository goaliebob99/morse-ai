"""Gets audio from the sound card and keeps the original on disk.

The recording is made in the audio callback's own thread, before any mixing, filtering or change of
sample rate, and does not depend on the decoder: what the decoder misses is still on file. Nothing in
this file needs PyTorch.
"""
import collections, glob, json, math, os, queue, re, shutil, threading, time, zlib
import numpy as np
from scipy import signal as sps

try:
    import soundfile
except (ImportError, OSError):
    soundfile = None

FULL = 2 ** 23                                   # files hold 24-bit samples


def utc(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


class WavFile:
    """A 24-bit WAV that stays readable if the program is cut off."""
    def __init__(self, path, fs, channels):
        self.f, self.n, self.size = open(path, "wb"), 0, 3 * channels
        self.f.write(b"RIFF\0\0\0\0WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + channels.to_bytes(2, "little")
                     + fs.to_bytes(4, "little") + (fs * self.size).to_bytes(4, "little") + self.size.to_bytes(2, "little")
                     + (24).to_bytes(2, "little") + b"data\0\0\0\0")

    def write(self, q):
        self.f.write(q.astype("<i4").reshape(-1, 1).view(np.uint8)[:, :3].tobytes())
        self.n += len(q)
        self.sizes()

    def sizes(self):
        n = self.n * self.size
        for at, v in ((4, 36 + n), (40, n)):
            self.f.seek(at); self.f.write(min(v, 2 ** 32 - 1).to_bytes(4, "little"))
        self.f.seek(0, 2)

    def close(self):
        self.f.close()


class FlacFile:
    """Lossless, about half the size of a WAV."""
    def __init__(self, path, fs, channels):
        self.f, self.n = soundfile.SoundFile(path, "w", fs, channels, "PCM_24", format="FLAC"), 0

    def write(self, q):
        self.f.write((q << 8).astype(np.int32))
        self.n += len(q)

    def close(self):
        self.f.close()


def read_audio(path):
    """(samples as float32 [n, channels], sample rate) of a .wav or .flac, exactly as recorded."""
    if soundfile:
        return soundfile.read(path, dtype="float32", always_2d=True)
    if path.lower().endswith(".flac"):
        raise OSError("reading .flac files needs:  pip install soundfile")
    with open(path, "rb") as f:
        d = f.read()
    i, fmt = 12, None
    while i + 8 <= len(d):
        tag, n = d[i:i + 4], int.from_bytes(d[i + 4:i + 8], "little")
        if tag == b"fmt ":
            kind, ch, fs, _, _, bits = np.frombuffer(d[i + 8:i + 24], "<u2,<u2,<u4,<u4,<u2,<u2")[0].tolist()
            fmt = True
        elif tag == b"data" and fmt:
            raw = np.frombuffer(d[i + 8:i + 8 + n], np.uint8)
            if bits == 24:
                raw = raw[:len(raw) // 3 * 3].reshape(-1, 3)
                x = (np.concatenate([np.zeros((len(raw), 1), np.uint8), raw], 1).reshape(-1).view("<i4") >> 8) / FULL
            elif bits == 16:
                x = raw[:len(raw) // 2 * 2].view("<i2") / 32768
            else:
                raise OSError(f"{path}: {bits}-bit WAV needs:  pip install soundfile")
            return x[:len(x) // ch * ch].reshape(-1, ch).astype(np.float32), fs
        i += 8 + n + n % 2
    raise OSError(f"{path} is not a WAV file")


class Resampler:
    """Changes the sample rate of a stream with no seams between the blocks."""
    def __init__(self, fs, to):
        g = math.gcd(fs, to)
        self.up, self.down = to // g, fs // g
        self.edge = math.ceil(12 * max(self.up, self.down) / self.up / self.down) * self.down      # input samples of context
        self.buf = np.zeros(self.edge, np.float32)

    def __call__(self, x):
        if self.up == self.down:
            return x.astype(np.float32)
        self.buf = np.concatenate([self.buf, x.astype(np.float32)])
        n = (len(self.buf) - 2 * self.edge) // self.down * self.down
        if n <= 0:
            return np.zeros(0, np.float32)
        y = sps.resample_poly(self.buf[:2 * self.edge + n], self.up, self.down)
        k = self.edge // self.down * self.up
        self.buf = self.buf[n:]
        return y[k:k + n // self.down * self.up].astype(np.float32)


class Archive:
    """Original audio in files of a few minutes, each with a .json beside it saying what is known.

    When the folder reaches its limit, the oldest file goes from whichever kind holds more than its share:
      difficult  weak or doubtful copy, or a tone that could not be read
      strong     clear copy only
      quiet      the detector found nothing
      sample     one file in ten, chosen without asking the detector, so its misses are kept too
    Files marked "keep": true are never deleted."""
    SHARE = dict(difficult=.50, strong=.20, quiet=.10, sample=.20)
    NAME = re.compile(r"\d{8}_\d{6}Z(_\d+)?\.(flac|wav)")

    def __init__(self, folder, gb=40.0, info=None, minutes=5.0, spare_gb=5.0, say=print):
        self.folder, self.limit, self.info, self.minutes, self.spare, self.say = folder, gb * 1e9, info or {}, minutes, spare_gb * 1e9, say
        self.q, self.lock = queue.Queue(), threading.Lock()
        self.file = self.path = None
        self.metas = []                          # the open file and the last few closed ones
        self.total, self.fs, self.off, self.used = 0, 0, False, 0
        self.context = {}                        # radio frequency and the like, copied into each new file
        os.makedirs(folder, exist_ok=True)
        for p in glob.glob(os.path.join(folder, "*.part")):      # left by a crash or power cut
            os.replace(p, p[:-5])
        self.used = self.size()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def size(self):
        return sum(os.path.getsize(os.path.join(self.folder, f)) for f in os.listdir(self.folder) if self.NAME.fullmatch(f))

    # -- from the audio thread
    def audio(self, x, when, fs):
        self.q.put(("audio", x, when, fs))

    # -- from the main loop. Times are seconds of audio since the start.
    def event(self, kind, at=None, **more):
        self.q.put(("event", dict(kind=kind, **more), at))

    def signal(self, start, end, **more):
        self.q.put(("signal", dict(more), start, end))

    def run(self):
        while True:
            m = self.q.get()
            if m is None:
                break
            try:
                with self.lock:
                    getattr(self, "_" + m[0])(*m[1:])
            except Exception as e:               # a full or missing disk must never stop reception
                if not self.off:
                    self.say(f"\n[recording stopped: {e}. Decoding goes on.]")
                self.off = True
                self.file = None
        with self.lock:
            self._close()

    def _audio(self, x, when, fs):
        if self.off:
            return
        q = np.clip(np.rint(x.astype(np.float64) * FULL), -FULL, FULL - 1).astype(np.int32)
        if q.ndim == 1:
            q = q[:, None]
        # One channel is enough if the others carry the same thing or nothing. Windows adds a different speck of
        # dither to each, so "the same" allows for four steps of a 16-bit signal (-78 dB).
        near = 4 * 256
        live, use = [i for i in range(q.shape[1]) if len(q) and np.abs(q[:, i]).max() > near] or [0], []
        for i in live:
            if not any(np.abs(q[:, i] - q[:, j]).max() <= near for j in use):
                use.append(i)
        m = self.metas[-1] if self.file else None
        if m and (m["sample_rate"] != fs or not set(use) <= set(m["channels_kept"]) and q.any()
                  or self.file.n >= m["sample_rate"] * self.minutes * 60):
            if set(use) - set(m["channels_kept"]):
                m = None
            self._close()
            use = m["channels_kept"] if m and m["sample_rate"] == fs else use
        if not self.file:
            self._open(when - len(q) / fs, fs, use)
        m = self.metas[-1]
        q = q[:, m["channels_kept"]]
        self.file.write(q)
        peak = int(np.abs(q).max()) if len(q) else 0
        m["peak"] = max(m["peak"], round(peak / FULL, 5))
        m["clipped_samples"] += int((np.abs(q) >= FULL * .999).sum())
        self.total += len(q)
        self.fs = fs

    def _open(self, when, fs, use):
        if shutil.disk_usage(self.folder).free < self.spare:
            raise OSError(f"less than {self.spare / 1e9:.0f} GB is free on this disk")
        kind = "flac" if soundfile else "wav"
        base = time.strftime("%Y%m%d_%H%M%SZ", time.gmtime(when))
        name, k = f"{base}.{kind}", 1
        while os.path.exists(os.path.join(self.folder, name)) or os.path.exists(os.path.join(self.folder, name + ".part")):
            name, k = f"{base}_{k}.{kind}", k + 1
        self.path = os.path.join(self.folder, name)
        self.file = (FlacFile if soundfile else WavFile)(self.path + ".part", fs, len(use))
        self.metas = self.metas[-3:] + [dict(
            file=name, note="Original audio as received by this program from the sound system. Not RF or I/Q data.",
            start_utc=utc(when), sample_rate=fs, bits=24, channels_kept=use, first_sample=self.total, samples=0, peak=0.0,
            clipped_samples=0, **self.info, **self.context, events=[], signals=[], kind="", keep=False)]

    def _where(self, at):
        """The file that holds this moment."""
        n = self.total if at is None else at * (self.fs or 1)
        for m in reversed(self.metas):
            if n >= m["first_sample"]:
                return m, max(0.0, (n - m["first_sample"]) / m["sample_rate"])
        return None, 0.0

    def _event(self, e, at):
        if e["kind"] in ("frequency", "mode"):
            self.context.update({k: v for k, v in e.items() if k != "kind"})
        m, t = self._where(at)
        if m:
            m["events"].append(dict(at=round(t, 3), **e))
            self._late(m)

    def _signal(self, s, start, end):
        m, t = self._where(start)
        if m:
            m["signals"].append(dict(start=round(t, 2), end=round(t + end - start, 2), **s))
            self._late(m)

    def _late(self, m):
        if not (self.file and m is self.metas[-1]):
            self._save(m)

    def _save(self, m):
        s = m["signals"]
        m["kind"] = ("sample" if zlib.crc32(m["file"].encode()) % 10 == 0 else
                     "difficult" if any(q.get("doubtful") for q in s) or any(e["kind"] == "unread tone" for e in m["events"]) else
                     "strong" if s else "quiet")
        p = os.path.join(self.folder, os.path.splitext(m["file"])[0] + ".json")
        if os.path.exists(p):                    # the operator may have marked it meanwhile
            try:
                with open(p, encoding="utf-8") as f:
                    m["keep"] = m["keep"] or bool(json.load(f).get("keep"))
            except (OSError, ValueError):
                pass
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
        os.replace(p + ".tmp", p)

    def _close(self):
        if not self.file:
            return
        m = self.metas[-1]
        m["samples"] = self.file.n
        self.file.close()
        self.file = None
        os.replace(self.path + ".part", self.path)
        self.used += os.path.getsize(self.path)
        self._save(m)
        self._tidy()

    def _tidy(self):
        if self.used <= self.limit:
            return
        have = collections.defaultdict(list)
        for f in sorted(os.listdir(self.folder)):
            if self.NAME.fullmatch(f):
                p = os.path.join(self.folder, f)
                try:
                    with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as j:
                        m = json.load(j)
                except (OSError, ValueError):
                    m = {}
                if not m.get("keep"):
                    have[m.get("kind") or "difficult"].append((p, os.path.getsize(p)))
        self.used, gone = self.size(), 0
        while self.used > self.limit * .97 and any(have.values()):
            k = max((k for k in have if have[k]), key=lambda k: sum(s for _, s in have[k]) / self.SHARE.get(k, .5))
            p, s = have[k].pop(0)
            os.remove(p)
            if os.path.exists(j := os.path.splitext(p)[0] + ".json"):
                os.remove(j)
            self.used -= s
            gone += 1
        if gone:
            self.say(f"\n[recordings reached {self.limit / 1e9:g} GB: removed the {gone} oldest of the kinds there were most of]")
        if self.used > self.limit * 1.02:
            raise OSError("everything left in the recordings folder is marked to keep, and the size limit is reached")

    def close(self):
        self.q.put(None)
        self.thread.join(20)


class AudioInput:
    """Continuous audio from one input, at the decoder's rate, with a watch on gaps, overload and unplugging."""
    LOST = 15.0                                  # seconds without any audio before reopening the input

    def __init__(self, sd, device, rate, mono, channels, archive=None, say=print):
        self.sd, self.rate, self.mono, self.say, self.archive = sd, rate, mono, say, archive
        self.device = int(device) if isinstance(device, str) and device.isdigit() else device
        info = sd.query_devices(self.device, "input")
        self.name, self.fs, self.channels = info.get("name", "default input"), int(info["default_samplerate"]), channels(info)
        try:
            self.api = sd.query_hostapis(info["hostapi"])["name"]
        except Exception:
            self.api = "unknown"
        self.q, self.stream = queue.Queue(), None
        self.gaps = self.clipped = self.reopened = 0
        self.samples, self.last = 0, time.monotonic()
        self.end = 0.0                           # seconds of original audio up to the last block given out
        self._fresh()

    def _fresh(self):
        self.late, self.base, self.first = collections.deque(maxlen=20), None, None
        self.resample = Resampler(self.fs, self.rate)

    def describe(self):
        return dict(device=self.name, sound_system=self.api, device_channels=self.channels)

    def _callback(self, x, n, t, status):
        now, when = time.monotonic(), time.time()
        x = np.array(x, np.float32)
        self.last = now
        if self.archive:
            self.archive.audio(x, when, self.fs)
        # Lost audio shows as blocks arriving later and later against the count of samples.
        self.samples += len(x)
        if self.first is None:
            self.first = (now - len(x) / self.fs, self.samples - len(x))
        self.late.append(now - self.first[0] - (self.samples - self.first[1]) / self.fs)
        lost = 0.0
        if len(self.late) == self.late.maxlen:
            low = min(self.late)
            if self.base is None:
                self.base = low
            elif low - self.base > .12:
                lost = low - self.base
            self.base = low if lost or low < self.base else self.base + .02 * (low - self.base)
        over = bool(getattr(status, "input_overflow", False))
        if lost or over:
            self.gaps += 1
            if self.archive:
                self.archive.event("audio lost", self.samples / self.fs, seconds=round(lost, 2), reported_by_driver=over)
        self.clipped += int((np.abs(x) >= .999).sum())
        self.q.put((x, self.samples / self.fs))

    def __enter__(self):
        self._open()
        return self

    def _open(self):
        self._fresh()
        s = self.sd.InputStream(device=self.device, samplerate=self.fs, channels=self.channels, blocksize=self.fs // 4,
                                callback=self._callback)
        s.__enter__()
        self.stream, self.last = s, time.monotonic()

    def __exit__(self, *a):
        if self.stream:
            try:
                self.stream.__exit__(None, None, None)
            except Exception:
                pass
            self.stream = None

    def _reopen(self):
        """The input went away: look for it by name, since its number may have changed."""
        self.say(f"\n[no audio from {self.name} for {self.LOST:.0f} seconds: trying to reconnect]")
        gone = time.monotonic()
        while True:
            self.__exit__()
            try:
                if hasattr(self.sd, "_terminate"):       # makes PortAudio look at the devices afresh
                    self.sd._terminate(); self.sd._initialize()
                if isinstance(self.device, int) and self.name != "default input":
                    all_ = list(enumerate(self.sd.query_devices()))
                    same = [i for i, d in all_ if d["name"] == self.name and d["max_input_channels"] > 0
                            and self.sd.query_hostapis(d["hostapi"])["name"] == self.api]
                    if not same:
                        raise OSError("not there yet")
                    self.device = self.device if self.device in same else same[0]
                self._open()
                n = self.q.qsize()
                time.sleep(1.5)
                if self.q.qsize() > n:
                    break
            except Exception:
                pass
            time.sleep(3)
        self.reopened += 1
        away = time.monotonic() - gone + self.LOST
        if self.archive:
            self.archive.event("input reconnected", self.samples / self.fs, seconds=round(away, 1))
        self.say(f"[audio is back after {away:.0f} seconds]")

    def blocks(self):
        """Yields mono audio at the decoder's rate until stopped."""
        while True:
            try:
                x, end = self.q.get(timeout=.5)
            except queue.Empty:
                if time.monotonic() - self.last > self.LOST:
                    self._reopen()
                continue
            self.end = end
            y = self.resample(self.mono(x))
            if len(y):
                yield y

    def drop(self):
        """Forget what is waiting, for example audio from the old frequency."""
        while not self.q.empty():
            _, self.end = self.q.get()

    def clock_error(self):
        """How far the sound card's clock is from the computer's, in parts per million, or None if too early to say."""
        if not self.first or time.monotonic() - self.first[0] < 600 or self.base is None:
            return None
        span = (self.samples - self.first[1]) / self.fs
        return round(1e6 * self.base / span, 1) if self.gaps == 0 else None


def noise_bandwidth(sos, fs):
    """Equivalent noise bandwidth of a filter, in Hz."""
    w, h = sps.sosfreqz(sos, 65536, fs=fs)
    p = np.abs(h) ** 2
    return float(p.sum() * (w[1] - w[0]) / p.max())


def measure_snr(x, fs, hz, on):
    """Key-down signal power against the noise beside it, in dB referred to 2500 Hz and to 500 Hz.
    on: share of the time the key was down, known from the text. Assumes the noise is flat near the
    signal; receiver AGC, noise reduction and nearby stations all disturb it. None if unmeasurable."""
    if len(x) < fs or not .1 < on < .9:
        return None
    f, p = sps.welch(x, fs, nperseg=fs // 8, noverlap=fs // 16)      # 8 Hz lines
    side = (np.abs(f - hz) > 60) & (np.abs(f - hz) < 180)
    if not side.any():
        return None
    q = p[side]
    n0 = np.median(q[q > np.median(q) / 6])      # leaves out what the receive filter removed
    mine = np.abs(f - hz) <= 36
    s = (p[mine].sum() - n0 * mine.sum()) * (f[1] - f[0]) / on
    if n0 <= 0 or s <= 0:
        return None
    db = 10 * math.log10(s / (n0 * 2500))
    return round(db, 1), round(db + 10 * math.log10(5), 1)
