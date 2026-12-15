import math

import torch

from maps import DIR_VEC

HZ, SUB = 60, 1

DT = 1.0 / HZ
WINDOW = 64
NOTE_Z = 0.90

MISS_T = 0.15
FAR = 1e6
LAYER_Y = (0.85, 1.4, 1.9)
RISE = (0.6, 0.55, 0.45)
BIG, SMALL = (0.4, 0.25, 0.5), (0.175, 0.175, 0.175)
LINK_BIG, LINK_SMALL = (0.4, 0.1, 0.5), (0.175, 0.05, 0.175)
BOMB_R = 0.18
SWING_T = 0.4
STILL = 1e-5

HIST = round(SWING_T * HZ * SUB)
SLOTS = 8


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def angle_between(a, b):
    return torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1))


def tilt_weight(angle):
    return ((math.radians(90) - angle) / math.radians(15)).clamp(0, 1)


def swept(bot0, top0, bot, top, normal):
    d = top - bot
    back = (bot0 + top0) / 2 - bot
    back = back - (back * d).sum(-1, keepdim=True) * d
    wide = back.norm(dim=-1, keepdim=True)
    half = torch.cat([wide / 2, torch.zeros_like(wide), torch.full_like(wide, 0.5)], -1)
    return torch.stack([back / wide.clamp_min(1e-6), normal, d], 1), half, (bot + top + back) / 2


def boxes_touch(center, turn, a, b, z_off):
    a = center.new_tensor(a)
    c = center - center.new_tensor([0, 0, z_off])
    b = b[:, None].expand_as(c)
    m = turn.abs() + 1e-6
    ok = (c.abs() <= a + (m * b[..., None, :]).sum(-1)).all(-1)
    along = (turn * c[..., None]).sum(-2)
    ok = ok & (along.abs() <= b + (m * a[:, None]).sum(-2)).all(-1)
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            reach = a[i1] * m[..., i2, j] + a[i2] * m[..., i1, j] + b[..., j1] * m[..., i, j2] + b[..., j2] * m[..., i, j1]
            ok = ok & ((c[..., i2] * turn[..., i1, j] - c[..., i1] * turn[..., i2, j]).abs() <= reach)
    return ok


class Scorer:
    def __init__(self, charts, device="cuda"):
        self.n = n = len(charts)
        self.dev = device
        self.dir_vec = torch.tensor(DIR_VEC, device=device)
        self.layer_y = torch.tensor(LAYER_Y, device=device)
        self.layer_rise = torch.tensor(RISE, device=device)
        m = max(len(c["notes"]) for c in charts) + WINDOW
        w = max(len(c["walls"]) for c in charts) + 1
        notes, walls = torch.zeros(n, m, 6), torch.zeros(n, w, 6)
        notes[..., 0] = walls[..., 0] = FAR
        for i, c in enumerate(charts):
            notes[i, :len(c["notes"])] = torch.from_numpy(c["notes"])
            walls[i, :len(c["walls"])] = torch.from_numpy(c["walls"])
        self.notes, self.walls, self.m = notes.to(device), walls.to(device), m
        self.rows = torch.arange(n, device=device)

        self.lift = torch.tensor([min(max((c.get("height", 1.8) - 1.8) * 0.5, -0.2), 0.6) for c in charts], device=device)
        self.ptr = torch.zeros(n, dtype=torch.long, device=device)
        self.done = torch.zeros(n, m, dtype=torch.bool, device=device)
        self.speed = torch.zeros(n, 2, device=device)
        self.hist_n = torch.zeros(n, 2, HIST, 3, device=device)
        self.hist_a = torch.zeros(n, 2, HIST, device=device)
        s = (n, 2, SLOTS)
        self.active = torch.zeros(s, dtype=torch.bool, device=device)
        self.crossed = torch.zeros(s, dtype=torch.bool, device=device)
        self.age, self.pre, self.post = (torch.zeros(s, device=device) for _ in range(3))
        self.c_normal, self.c_center, self.c_away = (torch.zeros(*s, 3, device=device) for _ in range(3))
        self.next_slot = torch.zeros(n, 2, dtype=torch.long, device=device)

        self.song = torch.tensor([float(c.get("speed", 1)) for c in charts], device=device)[:, None]
        self.pos = None
        self.events = None
        self._window()

    def _window(self):
        self.widx = self.ptr[:, None] + torch.arange(WINDOW, device=self.dev)
        nt = self.notes[self.rows[:, None], self.widx]
        self.nt = nt
        self.kind = nt[..., 3].long()
        self.cut = self.dir_vec[nt[..., 4].long()]
        self.dot = nt[..., 4] == 8
        self.nx = nt[..., 1] * 0.6 - 0.9
        self.ny = self.layer_y[nt[..., 2].long()] + self.lift[:, None]
        self.rise = self.layer_rise[nt[..., 2].long()]
        self.gone = self.done.gather(1, self.widx) | (nt[..., 0] > FAR / 2)

    def step(self, t, head, pos, d):
        self.head = head
        if self.pos is None:
            self.t, self.pos, self.d = t, pos, d
            return dict()
        self.tot = {k: torch.zeros(self.n, device=self.dev) for k in ("good", "bad", "miss", "bomb", "points", "aim")}
        t0, pos0, d0 = self.t, self.pos, self.d
        for s in range(1, SUB + 1):
            f = s / SUB
            self._frame(t0 + (t - t0) * f, pos0 + (pos - pos0) * f, unit(d0 + (d - d0) * f), DT / SUB)
        self.t = t


        w = self.walls
        rel = t[:, None] - w[..., 0] - NOTE_Z / self.notes[:, :1, 5].clamp_min(1)
        hx, hy = head[:, :1], head[:, 1:2]
        low = (w[..., 4] + self.lift[:, None]).clamp_min(0.1)
        hit = ((rel > 0) & (rel < w[..., 1]) & (hx > w[..., 2] + 0.01 * w[..., 3]) & (hx < w[..., 2] + 0.99 * w[..., 3])
               & (hy > low) & (hy < (low + w[..., 5]).clamp_max(3.1))).any(1).float()


        self.done.scatter_(1, self.widx, self.done.gather(1, self.widx) | (self.gone & (self.nt[..., 0] < FAR / 2)))
        lead = self.done.gather(1, self.widx).long().cumprod(1).sum(1)
        self.ptr = (self.ptr + lead).clamp_max(self.m - WINDOW)
        self._window()
        return dict(self.tot, wall=hit)

    def _frame(self, now, pos, d, h):
        bot0, top0 = self.pos, self.pos + self.d
        bot, top = pos, pos + d
        back = (bot0 + top0) / 2 - bot
        normal = unit(torch.linalg.cross(d, back))
        turn = angle_between(self.d, d)
        raw = ((top - top0).norm(dim=-1) / h).clamp_max(100)
        self.speed = self.speed + (raw - self.speed) * torch.where(raw < self.speed, 2 * h, 24 * h)
        self.hist_n = torch.cat([normal[:, :, None], self.hist_n[:, :, :-1]], 2)
        self.hist_a = torch.cat([turn[:, :, None], self.hist_a[:, :, :-1]], 2)
        self.pos, self.d = pos, d
        blades = (bot0, top0, bot, top, normal, turn)
        self._swings(blades, self.active, h)

        dt = self.nt[..., 0] - now[:, None]
        z = NOTE_Z + dt * self.nt[..., 5] + self.head[:, 2:3]
        center = torch.stack([self.nx, self.ny - self.rise * (dt * self.song / 0.5).clamp(-1, 1) ** 2, z], -1)
        axes = self._facing(center, dt)
        live = ~self.gone & (dt * self.song < 0.5) & ((self.kind < 2) | (dt > 0))
        for hand in (0, 1):
            live = live & ~self.gone
            self._cut(hand, now, center, axes, live, blades)

        past = ~self.gone & (dt * self.song < -MISS_T)
        missed = past & (self.kind < 2)
        self.tot["miss"] += missed.sum(1)
        if self.events is not None:
            for i in missed[0].nonzero()[:, 0].tolist():
                self.events.append(dict(type="miss", note=self.nt[0, i].tolist(), t=float(now[0])))
        self.gone |= past

    def _facing(self, center, dt):
        down = torch.where(self.dot[..., None], self.cut.new_tensor([0.0, -1.0]), self.cut)
        z = torch.where(dt < 0, center[..., 2] - dt * self.nt[..., 5], center[..., 2])
        look = torch.stack([center[..., 0] - self.head[:, :1], (center[..., 1] - self.head[:, 1:2]) * 0.2,
                            (z - self.head[:, 2:3]).clamp_min(0.05)], -1)
        turned = (1 - dt * self.song / 0.5).clamp(0, 1)[..., None]
        away = unit(unit(look) * turned + look.new_tensor([0.0, 0.0, 1.0]) * (1 - turned))
        right = unit(torch.linalg.cross(torch.cat([-down, torch.zeros_like(down[..., :1])], -1), away))
        return torch.stack([right, torch.linalg.cross(away, right), away], -2)

    def _cut(self, hand, now, center, axes, live, blades):
        bot0, top0, bot, top, normal, _ = (b[:, hand] for b in blades)
        n = normal[:, None]
        sheet, half, mid = swept(bot0, top0, bot, top, normal)

        live = live & (2 * half[:, :1] > STILL)
        offset = mid[:, None] - center
        local = (axes @ offset[..., None])[..., 0]
        turn = axes @ sheet[:, None].transpose(-1, -2)
        big = boxes_touch(local, turn, BIG, half, -0.25)
        small = boxes_touch(local, turn, SMALL, half, 0.0)
        inside = (sheet[:, None] @ -offset[..., None])[..., 0]
        small = torch.where(self.kind == 2, (inside.abs() - half[:, None]).clamp_min(0).norm(dim=-1) < BOMB_R, small)

        move = top - top0
        v = (axes @ move[:, None, :, None])[..., 0]
        stab = v[..., 2].abs() > 10 * torch.maximum(v[..., 0].abs(), v[..., 1].abs())
        dir_dev = torch.atan2(v[..., 0], -v[..., 1])
        dir_ok = self.dot | ((dir_dev.abs() < math.radians(60)) & ~stab)
        speed_ok = self.speed[:, hand, None] > 2
        mine = self.kind == hand
        clean = live & (big | small) & (self.kind < 2) & mine & dir_ok & speed_ok
        bomb = live & small & (self.kind == 2)
        bad = live & small & (self.kind < 2) & ~clean
        self.gone = self.gone | clean | bomb | bad
        self.tot["good"] += clean.sum(1)
        self.tot["bad"] += bad.sum(1)
        self.tot["bomb"] += bomb.sum(1)
        signed = ((center - mid[:, None]) * n).sum(-1)
        acc = 1 - (signed.abs() / 0.3).clamp(0, 1)
        self.tot["points"] += (clean * 15 * acc).sum(1)
        self.tot["aim"] += (clean * 15 * acc).sum(1)


        slot_of = {}
        left = clean
        while bool(left.any()):
            row = left.any(1)
            i = left.float().argmax(1)
            left = left & (torch.arange(WINDOW, device=self.dev) != i[:, None])
            k = self.next_slot[:, hand]
            r = self.rows[row]
            at = (r, torch.full_like(r, hand), k[row])
            self.active[at], self.crossed[at] = True, False
            self.age[at], self.post[at] = 0.0, 0.0
            self.c_normal[at], self.c_center[at], self.c_away[at] = normal[row], center[r, i[row]], axes[r, i[row], 2]
            first = self._windup(self.hist_a[:, :, 0])[:, hand]
            self.pre[at] = first[row]
            self.tot["points"] += torch.where(row, 70 * first, 0.0)
            if self.events is not None:
                self.slot_event.pop((hand, int(k[0])), None)
            new = torch.zeros_like(self.active)
            new[at] = True
            if self.events is not None:
                slot_of[int(i[0])] = int(k[0])
            self.next_slot[:, hand] = torch.where(row, (k + 1) % SLOTS, k)
            self._swings(blades, new, 0.0)

        if self.events is not None:
            for i in (clean | bad | bomb)[0].nonzero()[:, 0].tolist():
                good = bool(clean[0, i])
                ev = dict(type="bomb" if bomb[0, i] else "good" if good else "bad", note=self.nt[0, i].tolist(),
                          t=float(now[0]), hand=hand, speed=float(self.speed[0, hand]), speed_ok=bool(speed_ok[0, 0]),
                          dir_ok=bool(dir_ok[0, i]), color_ok=bool(mine[0, i]), dir=unit(move[0]).tolist(),
                          dir_dev=math.degrees(float(dir_dev[0, i])), dist=float(signed[0, i].abs()),
                          point=(center[0, i] - signed[0, i] * normal[0]).tolist(), normal=normal[0].tolist(),
                          pre=0.0, acc=float(acc[0, i]), after=0.0)
                self.events.append(ev)
                if good:
                    self.slot_event[hand, slot_of[i]] = ev
            self._note_ratings()

    def _windup(self, first):
        tilt = angle_between(self.hist_n, self.hist_n[:, :, :1].expand_as(self.hist_n))
        keep = (tilt <= math.radians(90)).long().cumprod(2)
        rest = (self.hist_a * tilt_weight(tilt) * keep)[:, :, 1:].sum(2)
        return ((first + rest) / math.radians(100)).clamp_max(1)

    def _swings(self, blades, which, h):
        which = which & self.active
        if not bool(which.any()):
            return
        bot0, top0, bot, top, normal, turn = (b[:, :, None] for b in blades)
        self.age = self.age + h * which
        over = which & ((self.age > SWING_T) | (self.crossed & (self.post >= 1)))
        self.active, which = self.active & ~over, which & ~over
        plane = torch.linalg.cross(self.c_normal, self.c_away)
        s0, s1 = ((top0 - self.c_center) * plane).sum(-1), ((top - self.c_center) * plane).sum(-1)
        cross = which & ~self.crossed & ((s0 > 0) != (s1 > 0))
        f = (s0 / torch.where((s0 - s1).abs() < 1e-9, 1e-9, s0 - s1)).clamp(0, 1)[..., None]
        blade = top0 + (top - top0) * f - (bot0 + bot) / 2
        before, after = angle_between(blade, (top0 - bot0).expand_as(blade)), angle_between(blade, (top - bot).expand_as(blade))
        pre = torch.stack([self._windup(before[:, :, k]) for k in range(SLOTS)], 2) if bool(cross.any()) else self.pre
        going = which & self.crossed
        tilt = angle_between(normal.expand_as(self.c_normal), self.c_normal)
        ended = going & (tilt > math.radians(90))
        full = math.radians(60)
        post = torch.where(cross, after / full, torch.where(going & ~ended, self.post + turn * tilt_weight(tilt) / full, self.post))
        post = post.clamp_max(1)
        pre = torch.where(cross, pre, self.pre)
        self.tot["points"] += (70 * (pre - self.pre) + 30 * (post - self.post)).sum((1, 2))
        self.pre, self.post = pre, post
        self.crossed = self.crossed | cross
        self.age = torch.where(cross, 0.0, self.age)
        self.active = self.active & ~ended
        if self.events is not None:
            self._note_ratings()

    def _note_ratings(self):
        for (hand, k), ev in self.slot_event.items():
            ev["pre"], ev["after"] = float(self.pre[0, hand, k]), float(self.post[0, hand, k])

    def record(self):
        assert self.n == 1
        self.events, self.slot_event = [], {}
