import argparse

import numpy as np
import torch

import bsor
import fast_scorer
from maps import ARC_BOTH, ARC_HEAD, ARC_TAIL, CHAIN_HEAD, CHAIN_HEAD_ARC_TAIL, CHAIN_LINK, NORMAL, chain_point, load_map
from scorer import LINK_BIG, LINK_SMALL, MISS_T, NOTE_Z, STILL, SUB, boxes_touch, swept, unit

SPEED = {"": 1.0, "SS": 0.85, "FS": 1.2, "SF": 1.5}


def cut_score(e):
    kind = e.get("scoring", NORMAL)
    if kind == CHAIN_LINK:
        return 20
    pre = 1 if kind in (ARC_TAIL, ARC_BOTH, CHAIN_HEAD_ARC_TAIL) else e["pre"]
    after = 0 if kind == CHAIN_HEAD else 1 if kind in (ARC_HEAD, ARC_BOTH, CHAIN_HEAD_ARC_TAIL) else e["after"]
    return round(70 * pre) + round(15 * e["acc"]) + round(30 * after)


def total_score(cuts):
    score, mult, prog = 0, 1, 0
    for c in cuts:
        if c is None:
            mult, prog = max(1, mult // 2), 0
            continue
        if mult < 8:
            prog += 1
            if prog >= mult * 2:
                mult, prog = mult * 2, 0
        score += c * mult
    return score


def link_shapes(links, chains):
    out = []
    for t, x, y, color, *_ in links.tolist():
        best = (0.02, np.array([0.0, -1.0]), 0.0)
        for c in chains:
            if c[3] != color or not c[0] - 0.01 < t < c[5] + 0.01:
                continue
            for i in range(1, int(c[8])):
                f = i / (c[8] - 1)
                off = abs(c[0] + (c[5] - c[0]) * f - t) + np.abs(chain_point(c, f) - (x, y)).max()
                if off < best[0]:
                    way = chain_point(c, f + 0.01) - chain_point(c, f - 0.01)
                    best = (off, way / max(np.linalg.norm(way), 1e-6), f * (c[5] - c[0]) / 2)
        out.append(best[1:])
    return out


def cut_links(links, chains, times, motion, lift=0.0, miss_t=MISS_T):
    out = []
    for (t, x, y, color, njs, lane, layer), (way, gap) in zip(links.tolist(), link_shapes(links, chains)):
        a, b = np.searchsorted(times, [t - 0.4, t + miss_t])
        note = [t, lane, layer, color, 8, njs]
        ev = dict(type="miss", t=min(t + miss_t, float(times[-1])), hand=int(color))
        steps = np.arange(max(a, 1), min(b + 1, len(times)))
        if len(steps):
            f = np.arange(0, SUB + 1) / SUB
            m0, m1 = motion[steps - 1][:, None], motion[steps][:, None]
            mix = m0 + (m1 - m0) * f[None, :, None, None, None]
            now = (times[steps - 1][:, None] + (times[steps] - times[steps - 1])[:, None] * f[1:]).ravel()
            center = np.column_stack([np.full(len(now), x), np.full(len(now), y + lift),
                                      mix[:, 1:, 0, 0, 2].ravel() + NOTE_Z + (t - now) * njs])
            up, right = np.array([-way[0], -way[1], 0]), np.array([-way[1], way[0], 0])
            axes = torch.tensor(np.stack([right, up, [0, 0, 1.0]]), dtype=torch.float32)
            stretch = gap * njs
            dt = torch.tensor(np.repeat((times[steps] - times[steps - 1]) / SUB, SUB), dtype=torch.float32).clamp_min(1e-4)
            found = []
            for hand in (int(color), 1 - int(color)):
                bot = torch.tensor(mix[:, :, hand + 1, 0], dtype=torch.float32)
                top = bot + unit(torch.tensor(mix[:, :, hand + 1, 1], dtype=torch.float32))
                b0, t0, b1, t1 = (v.reshape(-1, 3) for v in (bot[:, :-1], top[:, :-1], bot[:, 1:], top[:, 1:]))
                normal = unit(torch.linalg.cross(t1 - b1, (b0 + t0) / 2 - b1))
                sheet, half, mid = swept(b0, t0, b1, t1, normal)
                c = torch.tensor(center, dtype=torch.float32)
                local, turn = ((mid - c) @ axes.T)[:, None], (axes @ sheet.transpose(-1, -2))[:, None]
                size = (LINK_BIG[0], LINK_BIG[1], LINK_BIG[2] + stretch / 2)
                big = boxes_touch(local, turn, size, half, -0.25 - stretch / 2)[:, 0]
                small = boxes_touch(local, turn, LINK_SMALL, half, 0.0)[:, 0]
                move = t1 - t0
                speed = move.norm(dim=-1) / dt
                good = (big | small) & (speed > 2) & (hand == int(color))
                moved = 2 * half[:, 0] > STILL
                for i in ((good | small) & moved).nonzero()[:1, 0].tolist():
                    side = float(((c[i] - mid[i]) * normal[i]).sum())
                    found.append(dict(type="good" if good[i] else "bad", t=float(now[i]), hand=hand, speed=float(speed[i]),
                                      speed_ok=bool(speed[i] > 2), dir_ok=True, color_ok=hand == int(color),
                                      dir=unit(move[i]).tolist(), dir_dev=0.0, point=(c[i] - side * normal[i]).tolist(),
                                      normal=normal[i].tolist(), dist=abs(side), pre=1.0, after=1.0, acc=1.0))
            if found:
                ev = min(found, key=lambda e: e["t"])
        out.append(dict(ev, scoring=CHAIN_LINK, note=note))
    return out


def speed_up(chart, speed):
    c = dict(chart, speed=speed, njs=chart["njs"] * speed)
    for key, when in (("notes", [0]), ("links", [0]), ("walls", [0, 1]), ("arcs", [0, 5]), ("chains", [0, 5])):
        c[key] = chart[key].copy()
        c[key][:, when] /= speed
    c["notes"][:, 5] *= speed
    c["links"][:, 4] *= speed
    return c


def replay_motion(replay):
    pose = np.array([f[2] for f in replay["frames"]], np.float32).reshape(-1, 3, 7)
    x, y, z, w = np.moveaxis(pose[..., 3:], -1, 0)
    motion = np.zeros((len(pose), 3, 3, 3), np.float32)
    motion[:, :, 0] = pose[..., :3]
    motion[:, :, 1] = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    motion[:, :, 1] /= np.linalg.norm(motion[:, :, 1], axis=-1, keepdims=True).clip(1e-8)
    motion[:, :, 2] = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return motion


def simulate(replay_path, map_folder, difficulty=None, modifier=""):
    replay = bsor.read(replay_path)
    speed = SPEED[modifier]
    chart = load_map(map_folder, difficulty or replay["info"]["difficulty"])
    chart = dict(speed_up(chart, speed), height=replay["info"].get("height") or 1.75)
    times = np.array([f[0] for f in replay["frames"]], np.float64)
    keep = np.append(np.diff(times) > 1e-4, True)
    times = (times[keep] / speed).astype(np.float32)
    motion = replay_motion(replay)[keep]
    scored, wall, lift = fast_scorer.score(chart, times, motion)
    kind = {tuple(n): int(s) for n, s in zip(chart["notes"].tolist(), chart["scoring"])}
    for e in scored:
        e["scoring"] = kind[tuple(e["note"])]
    events = scored + cut_links(chart["links"], chart["chains"], times, motion, lift, MISS_T / speed)
    walls = [float(t) for t in times[1:][wall[1:] & ~wall[:-1]]]
    return chart, sorted(events, key=lambda e: e["t"]), walls


def summary(chart, events, walls):
    count = {k: sum(e["type"] == k for e in events) for k in ("good", "bad", "miss", "bomb")}
    ordered = sorted([(e["t"], cut_score(e) if e["type"] == "good" else None) for e in events] + [(t, None) for t in walls],
                     key=lambda x: x[0])
    score = total_score([c for _, c in ordered])
    full = [(t, 85 if s == CHAIN_HEAD else 115) for t, s in zip(chart["notes"][:, 0], chart["scoring"]) if s]
    full += [(t, 20) for t in chart["links"][:, 0]]
    best = total_score([p for _, p in sorted(full)])
    cuts = [cut_score(e) for e in events if e["type"] == "good" and e["scoring"] != CHAIN_LINK]
    return dict(score=score, max_score=best, accuracy=score / best if best else 0.0, notes=len(full), hit=count["good"],
                bad=count["bad"], miss=count["miss"], bombs=count["bomb"], walls=len(walls),
                average_cut=float(np.mean(cuts)) if cuts else 0.0)


def main():
    ap = argparse.ArgumentParser(description="Score a Beat Saber replay (.bsor) against its map.")
    ap.add_argument("replay")
    ap.add_argument("map", help="folder with Info.dat and the difficulty files")
    ap.add_argument("--difficulty", help="e.g. ExpertPlus, defaults to the one in the replay")
    ap.add_argument("--modifier", default="", choices=list(SPEED), help="song speed modifier")
    ap.add_argument("--list", action="store_true", help="print every bad cut, miss and bomb")
    args = ap.parse_args()
    torch.set_num_threads(1)
    chart, events, walls = simulate(args.replay, args.map, args.difficulty, args.modifier)
    s = summary(chart, events, walls)
    print(f"{chart['song']} {chart['difficulty']}")
    print(f"hit {s['hit']}/{s['notes']} | bad {s['bad']} | miss {s['miss']} | bombs {s['bombs']} | walls {s['walls']}")
    print(f"average cut {s['average_cut']:.1f}/115 | score {s['score']} = {s['accuracy']:.2%}")
    if args.list:
        for e in events:
            if e["type"] != "good":
                print(f"  {e['t'] * SPEED[args.modifier]:8.2f}s  {e['type']}")
        for t in walls:
            print(f"  {t * SPEED[args.modifier]:8.2f}s  wall")


if __name__ == "__main__":
    main()
