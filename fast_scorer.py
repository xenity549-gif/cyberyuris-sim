import math

import numpy as np
from numba import njit

from maps import DIR_VEC
from scorer import (BIG, BOMB_R, DT, FAR, HIST, LAYER_Y, MISS_T, NOTE_Z, RISE, SLOTS, SMALL, STILL, SUB, SWING_T, WINDOW)

F = np.float32
D90, D15, D60, D100 = F(math.radians(90)), F(math.radians(15)), F(math.radians(60)), F(math.radians(100))
BIG_, SMALL_ = np.array(BIG, F), np.array(SMALL, F)
H, ZERO, ONE, HALF, TINY = F(DT), F(0), F(1), F(0.5), F(1e-6)
GOOD, BAD, MISS, BOMB = 0, 1, 2, 3
assert SUB == 1


@njit(cache=True)
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], np.float32)


@njit(cache=True)
def norm(v):
    return np.sqrt(dot(v, v))


@njit(cache=True)
def unit(v):
    return v / max(norm(v), TINY)


@njit(cache=True)
def angle(a, b):
    return np.arctan2(norm(cross(a, b)), dot(a, b))


@njit(cache=True)
def tilt_weight(a):
    return min(max((D90 - a) / D15, ZERO), ONE)


@njit(cache=True)
def touch(c, turn, a, b, z_off):
    c = np.array([c[0], c[1], c[2] - z_off], np.float32)
    m = np.abs(turn) + TINY
    for i in range(3):
        if not abs(c[i]) <= a[i] + (m[i, 0] * b[0] + m[i, 1] * b[1] + m[i, 2] * b[2]):
            return False
    for j in range(3):
        along = turn[0, j] * c[0] + turn[1, j] * c[1] + turn[2, j] * c[2]
        if not abs(along) <= b[j] + (m[0, j] * a[0] + m[1, j] * a[1] + m[2, j] * a[2]):
            return False
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            reach = a[i1] * m[i2, j] + a[i2] * m[i1, j] + b[j1] * m[i, j2] + b[j2] * m[i, j1]
            if not abs(c[i2] * turn[i1, j] - c[i1] * turn[i2, j]) <= reach:
                return False
    return True


@njit(cache=True)
def windup(hist_n, hist_a, first):
    rest = ZERO
    for k in range(HIST):
        tilt = angle(hist_n[k], hist_n[0])
        if not tilt <= D90:
            break
        if k:
            rest += hist_a[k] * tilt_weight(tilt)
    return min((first + rest) / D100, ONE)


@njit(cache=True)
def swings(hand, k, h, active, crossed, age, pre, post, c_normal, c_center, c_away, hist_n, hist_a, bot0, top0, bot, top, normal, turned):
    if not active[hand, k]:
        return
    age[hand, k] += h
    if age[hand, k] > F(SWING_T) or (crossed[hand, k] and post[hand, k] >= 1):
        active[hand, k] = False
        return
    if crossed[hand, k]:
        tilt = angle(normal[hand], c_normal[hand, k])
        if tilt > D90:
            active[hand, k] = False
        else:
            post[hand, k] = min(post[hand, k] + turned[hand] * tilt_weight(tilt) / D60, ONE)
        return
    plane = cross(c_normal[hand, k], c_away[hand, k])
    s0, s1 = dot(top0[hand] - c_center[hand, k], plane), dot(top[hand] - c_center[hand, k], plane)
    if (s0 > 0) != (s1 > 0):
        gap = s0 - s1
        f = min(max(s0 / (F(1e-9) if abs(gap) < F(1e-9) else gap), ZERO), ONE)
        blade = top0[hand] + (top[hand] - top0[hand]) * f - (bot0[hand] + bot[hand]) / F(2)
        pre[hand, k] = windup(hist_n[hand], hist_a[hand], angle(blade, top0[hand] - bot0[hand]))
        post[hand, k] = min(angle(blade, top[hand] - bot[hand]) / D60, ONE)
        crossed[hand, k], age[hand, k] = True, ZERO


@njit(cache=True)
def run(notes, walls, lift, song, times, head, hand_pos, hand_dir, dir_vec, layer_y, rise):
    m, T = len(notes), len(times)
    kinds, rows, hands, count = np.zeros(m, np.int64), np.zeros(m, np.int64), np.zeros(m, np.int64), 0
    vals, normals = np.zeros((m, 16), np.float32), np.zeros((m, 3), np.float32)
    wall_hit = np.zeros(T, np.bool_)
    done, ptr = np.zeros(m, np.bool_), 0
    speed = np.zeros(2, np.float32)
    hist_n, hist_a = np.zeros((2, HIST, 3), np.float32), np.zeros((2, HIST), np.float32)
    active, crossed = np.zeros((2, SLOTS), np.bool_), np.zeros((2, SLOTS), np.bool_)
    age, pre, post = np.zeros((2, SLOTS), np.float32), np.zeros((2, SLOTS), np.float32), np.zeros((2, SLOTS), np.float32)
    c_normal, c_center, c_away = (np.zeros((2, SLOTS, 3), np.float32), np.zeros((2, SLOTS, 3), np.float32), np.zeros((2, SLOTS, 3), np.float32))
    owner = np.full((2, SLOTS), -1)
    slot = np.zeros(2, np.int64)
    t0, pos, d = times[0], hand_pos[0].copy(), hand_dir[0].copy()
    bot0, top0, bot = np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)
    top, normal = np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)
    turned = np.zeros(2, np.float32)
    center, axes = np.zeros((WINDOW, 3), np.float32), np.zeros((WINDOW, 3, 3), np.float32)
    dt, live = np.zeros(WINDOW, np.float32), np.zeros(WINDOW, np.bool_)
    sheet = np.zeros((3, 3), np.float32)

    for i in range(1, T):
        now = t0 + (times[i] - t0)
        he = head[i]
        for hand in range(2):
            p1 = pos[hand] + (hand_pos[i, hand] - pos[hand])
            d1 = unit(d[hand] + (hand_dir[i, hand] - d[hand]))
            bot0[hand], top0[hand], bot[hand], top[hand] = pos[hand], pos[hand] + d[hand], p1, p1 + d1
            back = (bot0[hand] + top0[hand]) / F(2) - bot[hand]
            normal[hand] = unit(cross(d1, back))
            turned[hand] = angle(d[hand], d1)
            raw = min(norm(top[hand] - top0[hand]) / H, F(100))
            speed[hand] += (raw - speed[hand]) * (F(2) * H if raw < speed[hand] else F(24) * H)
            for k in range(HIST - 1, 0, -1):
                hist_n[hand, k], hist_a[hand, k] = hist_n[hand, k - 1], hist_a[hand, k - 1]
            hist_n[hand, 0], hist_a[hand, 0] = normal[hand], turned[hand]
            pos[hand], d[hand] = hand_pos[i, hand], hand_dir[i, hand]
            for k in range(SLOTS):
                swings(hand, k, H, active, crossed, age, pre, post, c_normal, c_center, c_away, hist_n, hist_a, bot0, top0, bot, top, normal, turned)
                if owner[hand, k] >= 0:
                    vals[owner[hand, k], 14], vals[owner[hand, k], 15] = pre[hand, k], post[hand, k]

        for w in range(WINDOW):
            n = notes[ptr + w]
            dt[w] = n[0] - now
            live[w] = not done[ptr + w] and n[0] <= F(FAR / 2) and dt[w] * song < HALF and (n[3] < 2 or dt[w] > 0)
            if not live[w]:
                continue
            layer, way = int(n[2]), int(n[4])
            z = F(NOTE_Z) + dt[w] * n[5] + he[2]
            x = n[1] * F(0.6) - F(0.9)
            y = layer_y[layer] + lift - rise[layer] * min(max(dt[w] * song / HALF, -ONE), ONE) ** 2
            center[w, 0], center[w, 1], center[w, 2] = x, y, z
            down0, down1 = (ZERO, -ONE) if way == 8 else (dir_vec[way, 0], dir_vec[way, 1])
            z0 = z - dt[w] * n[5] if dt[w] < 0 else z
            look = np.array([x - he[0], (y - he[1]) * F(0.2), max(z0 - he[2], F(0.05))], np.float32)
            part = min(max(ONE - dt[w] * song / HALF, ZERO), ONE)
            away = unit(look) * part
            away[2] += ONE - part
            away = unit(away)
            right = unit(cross(np.array([-down0, -down1, ZERO], np.float32), away))
            axes[w, 0], axes[w, 1], axes[w, 2] = right, cross(away, right), away

        for hand in range(2):
            b0, d1 = bot[hand], top[hand] - bot[hand]
            back = (bot0[hand] + top0[hand]) / F(2) - b0
            back = back - dot(back, d1) * d1
            wide = norm(back)
            half = np.array([wide / F(2), ZERO, HALF], np.float32)
            sheet[0], sheet[1], sheet[2] = back / max(wide, TINY), normal[hand], d1
            mid = (b0 + top[hand] + back) / F(2)
            if not F(2) * half[0] > F(STILL):
                continue
            move = top[hand] - top0[hand]
            speed_ok = speed[hand] > 2
            for w in range(WINDOW):
                if not live[w]:
                    continue
                n, ax = notes[ptr + w], axes[w]
                off = mid - center[w]
                if dot(off, off) > 16:
                    continue
                kind = int(n[3])
                local = np.array([dot(ax[0], off), dot(ax[1], off), dot(ax[2], off)], np.float32)
                turn = np.zeros((3, 3), np.float32)
                for a in range(3):
                    for b in range(3):
                        turn[a, b] = dot(ax[a], sheet[b])
                big = touch(local, turn, BIG_, half, F(-0.25))
                if kind == 2:
                    gap = np.zeros(3, np.float32)
                    for a in range(3):
                        gap[a] = max(abs(dot(sheet[a], -off)) - half[a], ZERO)
                    small = norm(gap) < F(BOMB_R)
                else:
                    small = touch(local, turn, SMALL_, half, ZERO)
                if not (big or small):
                    continue
                v0, v1, v2 = dot(ax[0], move), dot(ax[1], move), dot(ax[2], move)
                stab = abs(v2) > F(10) * max(abs(v0), abs(v1))
                dev = np.arctan2(v0, -v1)
                dir_ok = n[4] == 8 or (abs(dev) < D60 and not stab)
                mine = kind == hand
                clean = kind < 2 and mine and dir_ok and speed_ok
                if not clean and not small:
                    continue
                signed = dot(center[w] - mid, normal[hand])
                done[ptr + w], live[w] = True, False
                kinds[count], rows[count], hands[count] = GOOD if clean else BOMB if kind == 2 else BAD, ptr + w, hand
                go, at = unit(move), center[w] - signed * normal[hand]
                e = vals[count]
                e[0], e[1], e[2], e[3], e[4] = now, speed[hand], speed_ok, dir_ok, mine
                e[5:8], e[8], e[9], e[10:13] = go, dev, abs(signed), at
                e[13] = ONE - min(max(abs(signed) / F(0.3), ZERO), ONE)
                normals[count] = normal[hand]
                if clean:
                    k = slot[hand]
                    active[hand, k], crossed[hand, k], age[hand, k], post[hand, k] = True, False, ZERO, ZERO
                    c_normal[hand, k], c_center[hand, k], c_away[hand, k] = normal[hand], center[w], ax[2]
                    pre[hand, k] = windup(hist_n[hand], hist_a[hand], hist_a[hand, 0])
                    owner[hand, k] = count
                    slot[hand] = (k + 1) % SLOTS
                    swings(hand, k, ZERO, active, crossed, age, pre, post, c_normal, c_center, c_away, hist_n, hist_a, bot0, top0, bot, top, normal, turned)
                    vals[count, 14], vals[count, 15] = pre[hand, k], post[hand, k]
                count += 1

        for w in range(WINDOW):
            n = notes[ptr + w]
            if not done[ptr + w] and n[0] <= F(FAR / 2) and dt[w] * song < F(-MISS_T):
                done[ptr + w] = True
                if n[3] < 2:
                    kinds[count], rows[count], vals[count, 0] = MISS, ptr + w, now
                    count += 1

        for w in range(len(walls)):
            q = walls[w]
            rel = times[i] - q[0] - F(NOTE_Z) / max(notes[0, 5], ONE)
            low = max(q[4] + lift, F(0.1))
            if (rel > 0 and rel < q[1] and he[0] > q[2] + F(0.01) * q[3] and he[0] < q[2] + F(0.99) * q[3]
                    and he[1] > low and he[1] < min(low + q[5], F(3.1))):
                wall_hit[i] = True
                break
        while ptr < m - WINDOW and done[ptr]:
            ptr += 1
        t0 = times[i]
    return kinds[:count], rows[:count], hands[:count], vals[:count], normals[:count], wall_hit


def score(chart, times, motion):
    notes = np.zeros((len(chart["notes"]) + WINDOW, 6), F)
    notes[:, 0] = FAR
    notes[:len(chart["notes"])] = chart["notes"]
    lift = F(min(max((chart.get("height", 1.8) - 1.8) * 0.5, -0.2), 0.6))
    a = np.ascontiguousarray
    kinds, rows, hands, vals, normals, wall = run(notes, a(np.asarray(chart["walls"], F).reshape(-1, 6)), lift, F(chart.get("speed", 1)), a(np.asarray(times, F)),
                                                  a(motion[:, 0, 0].astype(F)), a(motion[:, 1:, 0].astype(F)), a(motion[:, 1:, 1].astype(F)),
                                                  np.asarray(DIR_VEC, F), np.array(LAYER_Y, F), np.array(RISE, F))
    events = []
    for k, r, hand, v, nor in zip(kinds, rows, hands, vals, normals):
        v, note = v.tolist(), notes[r].tolist()
        if k == MISS:
            events.append(dict(type="miss", note=note, t=v[0]))
            continue
        events.append(dict(type=("good", "bad", "", "bomb")[k], note=note, t=v[0], hand=hand, speed=v[1], speed_ok=bool(v[2]),
                           dir_ok=bool(v[3]), color_ok=bool(v[4]), dir=v[5:8], dir_dev=math.degrees(v[8]), dist=v[9], point=v[10:13],
                           normal=nor.tolist(), pre=v[14], acc=v[13], after=v[15]))
    return events, wall, float(lift)
