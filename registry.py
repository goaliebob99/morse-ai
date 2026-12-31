"""Keeps every version of the network, with where it came from and how it scored.

Only `use` and `rollback` change the network that decodes, and both keep the one they replace."""
import hashlib, json, os, shutil, time


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Registry:
    def __init__(self, model_path, folder=None):
        self.live = os.path.abspath(model_path)
        self.folder = folder or os.path.join(os.path.dirname(self.live), "models")
        self.index = os.path.join(self.folder, "models.json")
        self.data = dict(models=[], history=[])
        if os.path.exists(self.index):
            with open(self.index, encoding="utf-8") as f:
                self.data = json.load(f)

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        with open(self.index + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        os.replace(self.index + ".tmp", self.index)

    def find(self, name):
        m = next((m for m in self.data["models"] if m["id"] == name), None)
        if not m:
            raise ValueError(f"No model called '{name}'. The models command lists them.")
        return m

    def file(self, m):
        return os.path.join(self.folder, m["file"])

    def add(self, path, origin, parent=None, config=None, data=None, name=None):
        """Copy a network file in. The same network is never stored twice."""
        digest = sha(path)
        for m in self.data["models"]:
            if m["sha256"] == digest:
                return m
        n = max([int(m["id"][1:]) for m in self.data["models"]] or [0]) + 1
        m = dict(id=name or f"m{n}", file=f"m{n}_{digest[:8]}.pt", sha256=digest, added=time.strftime("%Y-%m-%d %H:%M"),
                 origin=origin, parent=parent, config=config or {}, data=data or {}, scores=[])
        os.makedirs(self.folder, exist_ok=True)
        shutil.copy2(path, self.file(m) + ".tmp")
        os.replace(self.file(m) + ".tmp", self.file(m))
        self.data["models"].append(m)
        self.save()
        return m

    def current(self, origin="in use when the registry was started"):
        """The entry for the network that decodes now, added if it is new."""
        return self.add(self.live, origin)

    def adopt(self):
        """First run: take in the working network and any older copies lying beside it."""
        first = not self.data["models"]
        here = self.current(*([] if first else ["came with an update"])) if os.path.exists(self.live) else None
        if first:
            base = os.path.splitext(self.live)[0]
            for p, why in ((self.live + ".bak", "older copy (.bak)"), (base + "_before_master.pt", "copy from before master training")):
                if os.path.exists(p):
                    self.add(p, why)
        return here

    def use(self, name, why):
        m, old = self.find(name), self.current("found in use")
        if sha(self.file(m)) != m["sha256"]:
            raise ValueError(f"{m['file']} has been damaged or changed; it was not used.")
        if m["id"] == old["id"]:
            return old, m
        shutil.copy2(self.file(m), self.live + ".tmp")
        os.replace(self.live + ".tmp", self.live)
        self.data["history"].append(dict(when=time.strftime("%Y-%m-%d %H:%M"), was=old["id"], now=m["id"], why=why))
        self.save()
        return old, m

    def rollback(self):
        if not self.data["history"]:
            raise ValueError("Nothing to go back to: the network has not been changed since the registry was started.")
        last = next((h for h in reversed(self.data["history"]) if not h.get("undone") and h["why"] != "rollback"), None)
        if not last:
            raise ValueError("Every change has already been undone.")
        out = self.use(last["was"], "rollback")
        last["undone"] = True
        self.save()
        return out

    def score(self, name, result):
        self.find(name)["scores"].append(result)
        self.save()
