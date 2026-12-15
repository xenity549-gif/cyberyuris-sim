import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


S = 0.70710678
DIR_VEC = np.array([[0, 1], [0, -1], [-1, 0], [1, 0], [-S, S], [S, S], [-S, -S], [S, -S], [0, 0]], np.float32)

NORMAL, ARC_HEAD, ARC_TAIL, CHAIN_HEAD, CHAIN_LINK, ARC_BOTH, CHAIN_HEAD_ARC_TAIL = range(1, 8)
CHAIN_HEAD_ARC_HEAD, CHAIN_HEAD_ARC_BOTH = 9, 10
LAYER_Y = (0.85, 1.4, 1.9)


def scoring_types(rows, arcs, chains):
    kinds = [NORMAL if r[3] < 2 else 0 for r in rows]
    cells = {}
    for i, r in enumerate(rows):
        if r[3] < 2:
            cells.setdefault((r[1], r[2]), []).append(i)

    def change(beat, x, y, table):
        i = next((i for i in cells.get((x, y), ()) if abs(rows[i][0] - beat) < 0.005), None)
        if i is not None:
            kinds[i] = table.get(kinds[i], kinds[i])

    for a in arcs:
        change(a[0], a[1], a[2], {NORMAL: ARC_HEAD, ARC_TAIL: ARC_BOTH})
        if a[5] != a[0]:
            change(a[5], a[6], a[7], {NORMAL: ARC_TAIL, ARC_HEAD: ARC_BOTH})
    for c in chains:
        change(c[0], c[1], c[2], {NORMAL: CHAIN_HEAD, ARC_TAIL: CHAIN_HEAD_ARC_TAIL, ARC_HEAD: CHAIN_HEAD_ARC_HEAD,
                                  ARC_BOTH: CHAIN_HEAD_ARC_BOTH})
    for c in chains:
        change(c[5], c[6], c[7], {NORMAL: ARC_TAIL, ARC_HEAD: ARC_BOTH, CHAIN_HEAD: CHAIN_HEAD_ARC_TAIL})
    return kinds


def on_grid(c):
    return c[1] in (0, 1, 2, 3) and c[2] in (0, 1, 2) and c[6] in (0, 1, 2, 3) and c[7] in (0, 1, 2) and 0 <= c[4] <= 8


def spot(lane, layer):
    return np.array([lane * 0.6 - 0.9, LAYER_Y[int(layer)]])


def chain_point(c, f):
    p0, p2 = spot(c[1], c[2]), spot(c[6], c[7])
    p1 = p0 + DIR_VEC[int(c[4])] * np.linalg.norm(p2 - p0) / 2
    u = f * (c[9] or 1.0)
    return p0 * (1 - u) ** 2 + 2 * p1 * u * (1 - u) + p2 * u * u


def arc_points(a, f):
    p0, p3 = spot(a[1], a[2]), spot(a[6], a[7])
    p1, p2 = p0 + DIR_VEC[int(a[4])] * 2.5 * a[9], p3 - DIR_VEC[int(a[8])] * 2.5 * a[10]
    f = np.asarray(f)[:, None]
    return p0 * (1 - f) ** 3 + 3 * p1 * f * (1 - f) ** 2 + 3 * p2 * f * f * (1 - f) + p3 * f ** 3


def chain_links(chains, clock, njs):
    out = []
    for ch in filter(on_grid, chains):
        b, x, y, c, d, tb, tx, ty, n, _ = ch
        for i in range(1, int(n)):
            f = i / (n - 1)
            last = i == n - 1
            out.append((clock(b + (tb - b) * f), *chain_point(ch, f), c, njs, tx if last else x, ty if last else y))
    return out


class Clock:

    def __init__(self, bpm, changes=()):
        self.pts = [(0.0, 0.0, bpm)]
        for beat, new in sorted(changes):
            if new > 0:
                self.pts.append((beat, self(beat), new))

    def __call__(self, beat):
        b0, s0, bpm = next(p for p in reversed(self.pts) if p[0] <= beat or p is self.pts[0])
        return s0 + (beat - b0) * 60.0 / bpm


class RegionClock:

    def __init__(self, audio):
        f = audio["songFrequency"]
        self.regions = [(r["sb"], r["eb"], r["si"] / f, r["ei"] / f) for r in audio["bpmData"] if r["eb"] > r["sb"]]

    def __call__(self, beat):
        r = next((r for r in self.regions if beat < r[1]), self.regions[-1])
        return r[2] + (beat - r[0]) * (r[3] - r[2]) / (r[1] - r[0])


class MapFiles:

    def __init__(self, read, info_name):
        self.read = read
        self.info_raw = read(info_name)
        self.info = self._json(self.info_raw)
        i = self.info
        if "_difficultyBeatmapSets" in i:
            self.diffs = [dict(mode=s["_beatmapCharacteristicName"], name=d["_difficulty"], file=d["_beatmapFilename"],
                               njs=d.get("_noteJumpMovementSpeed"), offset=d.get("_noteJumpStartBeatOffset"))
                          for s in i["_difficultyBeatmapSets"] for d in s["_difficultyBeatmaps"]]
            self.bpm, self.song, self.mapper = i["_beatsPerMinute"], i.get("_songName", ""), i.get("_levelAuthorName", "")
            self.environment, self.audio = i.get("_environmentName", ""), None
        elif "difficultyBeatmaps" in i:
            self.diffs = [dict(mode=d["characteristic"], name=d["difficulty"], file=d["beatmapDataFilename"],
                               light=d.get("lightshowDataFilename"), njs=d.get("noteJumpMovementSpeed"),
                               offset=d.get("noteJumpStartBeatOffset")) for d in i["difficultyBeatmaps"]]
            self.bpm, self.song = i["audio"]["bpm"], i["song"].get("title", "")
            self.mapper = ", ".join(i["difficultyBeatmaps"][0].get("beatmapAuthors", {}).get("mappers", []))
            self.environment, self.audio = (i.get("environmentNames") or [""])[0], i["audio"].get("audioDataFilename")
        else:
            raise ValueError("unknown Info.dat format")

    @staticmethod
    def _json(raw):
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8-sig"))

    def hash(self):
        sha = hashlib.sha1(self.info_raw)
        if self.audio:
            sha.update(self.read(self.audio))
        for d in self.diffs:
            sha.update(self.read(d["file"]))
            if d.get("light"):
                sha.update(self.read(d["light"]))
        return sha.hexdigest().upper()

    def chart(self, diff):
        data, bpm = self._json(self.read(diff["file"])), float(self.bpm)
        njs = float(diff["njs"] or 0) or 10.0
        get = lambda o, *keys: [float(o.get(k) or 0) for k in keys]
        arcs, chains = [], []
        notes, walls = [], []

        if "colorNotesData" in data:
            clock = Clock(bpm)
            if self.audio:
                audio = self._json(self.read(self.audio))
                if audio.get("bpmData"):
                    clock = RegionClock(audio)
            for n in data.get("colorNotes", []):
                notes.append((n.get("b", 0), *get(data["colorNotesData"][n.get("i", 0)], "x", "y", "c", "d")))
            for n in data.get("bombNotes", []):
                notes.append((n.get("b", 0), *get(data["bombNotesData"][n.get("i", 0)], "x", "y"), 2, 8))
            head = lambda i: get(data["colorNotesData"][i or 0], "x", "y", "c", "d")
            for a in data.get("arcs", []):
                tail = head(a.get("ti"))
                bend = data["arcsData"][a.get("ai", 0)] if data.get("arcsData") else {}
                arcs.append((*get(a, "hb"), *head(a.get("hi")), *get(a, "tb"), *tail[:2], tail[3], *get(bend, "m", "tm")))
            for c in data.get("chains", []):
                chains.append((*get(c, "hb"), *head(c.get("i")), *get(c, "tb"),
                               *get(data["chainsData"][c.get("ci", 0)], "tx", "ty", "c", "s")))
            for o in data.get("obstacles", []):
                walls.append((o.get("b", 0), *get(data["obstaclesData"][o.get("i", 0)], "d", "x", "w", "y", "h")))
        elif "colorNotes" in data:
            clock = Clock(bpm, [get(e, "b", "m") for e in data.get("bpmEvents", [])])
            notes = [tuple(get(n, "b", "x", "y", "c", "d")) for n in data["colorNotes"]]
            notes += [(*get(n, "b", "x", "y"), 2, 8) for n in data.get("bombNotes", [])]
            arcs = [get(a, "b", "x", "y", "c", "d", "tb", "tx", "ty", "tc", "mu", "tmu") for a in data.get("sliders", [])]
            chains = [get(c, "b", "x", "y", "c", "d", "tb", "tx", "ty", "sc", "s") for c in data.get("burstSliders", [])]
            walls = [tuple(get(o, "b", "d", "x", "w", "y", "h")) for o in data.get("obstacles", [])]
        elif "_notes" in data:
            clock = Clock(bpm, [get(e, "_time", "_floatValue") for e in data.get("_events", []) if e.get("_type") == 100])
            for n in data["_notes"]:
                t, x, y, kind, d = get(n, "_time", "_lineIndex", "_lineLayer", "_type", "_cutDirection")
                if kind in (0, 1, 3):
                    notes.append((t, x, y, min(kind, 2), 8 if kind == 3 else d))
            for o in data.get("_obstacles", []):
                crouch = o.get("_type") == 1
                t, d, x, w = get(o, "_time", "_duration", "_lineIndex", "_width")
                walls.append((t, d, x, w, 2 if crouch else 0, 3 if crouch else 5))
        else:
            raise ValueError("unknown beatmap format")


        kinds = scoring_types(notes, arcs, chains)
        notes = [(clock(b), x, y, k, d, njs, s) for (b, x, y, k, d), s in zip(notes, kinds) if x in (0, 1, 2, 3) and y in (0, 1, 2) and 0 <= d <= 8]
        walls = [(clock(b), clock(b + d) - clock(b), x * 0.6 - 1.2, w * 0.6, y * 0.6 + 0.1, h * 0.6)
                 for b, d, x, w, y, h in walls if d > 0 and w > 0 and h > 0 and abs(x) < 100 and x < 4 and x + w > 0]
        notes = np.array(sorted(notes), np.float32).reshape(-1, 7)
        links = np.array(sorted(chain_links(chains, clock, njs)), np.float32).reshape(-1, 7)
        timed = lambda rows, width: np.array(sorted((clock(r[0]), *r[1:5], clock(r[5]), *r[6:]) for r in rows if on_grid(r)),
                                             np.float32).reshape(-1, width)
        arcs = timed([a for a in arcs if 0 <= a[8] <= 8 and a[5] > a[0]], 11)
        chains = timed([c for c in chains if c[8] >= 2], 10)
        return dict(arcs=arcs, chains=chains, notes=notes[:, :6].copy(), scoring=notes[:, 6].astype(int), links=links, walls=np.array(sorted(walls), np.float32).reshape(-1, 6),
                    song=self.song, mapper=self.mapper, difficulty=diff["name"], mode=diff["mode"], njs=njs, bpm=bpm,
                    jump_offset=float(diff["offset"] or 0), environment=self.environment or "DefaultEnvironment")


def open_folder(folder):
    folder = Path(folder)
    info = next((p.name for p in folder.iterdir() if p.name.lower() == "info.dat"), None)
    if info is None:
        raise FileNotFoundError(f"no Info.dat in {folder}")
    return MapFiles(lambda name: (folder / name).read_bytes(), info)


def load_map(folder, difficulty=None, mode="Standard"):
    files = open_folder(folder)
    diffs = [d for d in files.diffs if d["mode"] == mode]
    if difficulty:
        diffs = [d for d in diffs if d["name"].lower() == difficulty.lower()]
    if not diffs:
        raise ValueError(f"not found; this map has {[(d['mode'], d['name']) for d in files.diffs]}")
    return dict(files.chart(diffs[-1]), hash=files.hash())


def jump_distance(chart):
    half, beat = 4.0, 60.0 / chart["bpm"]
    while chart["njs"] * beat * half > 17.999:
        half /= 2
    half = max(half + chart["jump_offset"], 0.25)
    return chart["njs"] * beat * half * 2
