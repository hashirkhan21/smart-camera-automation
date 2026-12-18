"""Multi-object tracker: constant-velocity Kalman filter per object + optimal assignment (Hungarian)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detect import Box


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment for a rectangular cost matrix (Kuhn-Munkres, O(n^3)). Returns (row, col) pairs."""
    n_rows, n_cols = cost.shape
    transposed = n_rows > n_cols
    c = cost.T if transposed else cost
    n, m = c.shape
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return [(b, a) for a, b in pairs] if transposed else pairs


@dataclass
class Track:
    id: int
    x: np.ndarray                    # state [cx, cy, vx, vy]
    P: np.ndarray
    w: float
    h: float
    hits: int = 1
    misses: int = 0
    age: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def box(self) -> Box:
        cx, cy = self.center
        return int(cx - self.w / 2), int(cy - self.h / 2), int(self.w), int(self.h)


HISTORY_LEN = 50  # centre points kept per track (the annotated video draws the last 25)


class Tracker:
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def __init__(self, max_distance: float = 45, max_misses: int = 12, min_hits: int = 3,
                 process_noise: float = 1.0, measurement_noise: float = 4.0):
        self.max_distance, self.max_misses, self.min_hits = max_distance, max_misses, min_hits
        self.Q = np.diag([process_noise, process_noise, process_noise * 0.5, process_noise * 0.5])
        self.R = np.eye(2) * measurement_noise
        self.tracks: list[Track] = []
        self._next = 1

    def update(self, boxes: list[Box]) -> list[Track]:
        for t in self.tracks:                                   # predict
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q
            t.age += 1
        dets = np.array([[x + w / 2, y + h / 2, w, h] for x, y, w, h in boxes], float).reshape(-1, 4)
        matched_t, matched_d = set(), set()
        if self.tracks and len(dets):
            pred = np.array([t.x[:2] for t in self.tracks])
            cost = np.linalg.norm(pred[:, None, :] - dets[None, :, :2], axis=2)
            for ti, di in hungarian(np.where(cost > self.max_distance, 1e6, cost)):
                if cost[ti, di] <= self.max_distance:
                    self._correct(self.tracks[ti], dets[di])
                    matched_t.add(ti)
                    matched_d.add(di)
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        for di, d in enumerate(dets):                          # new tracks
            if di not in matched_d:
                self.tracks.append(Track(self._next, np.array([d[0], d[1], 0, 0], float), np.diag([10, 10, 100, 100.0]), d[2], d[3]))
                self._next += 1
        for t in self.tracks:
            if t.misses == 0:
                t.history.append(t.center)
                # only the recent trail is drawn; one person standing in view all day on a stream
                # would otherwise keep a point per frame for as long as the program runs
                del t.history[:-HISTORY_LEN]
        return [t for t in self.tracks if t.hits >= self.min_hits and t.misses == 0]

    def _correct(self, t: Track, d: np.ndarray) -> None:
        y = d[:2] - self.Hm @ t.x
        S = self.Hm @ t.P @ self.Hm.T + self.R
        K = t.P @ self.Hm.T @ np.linalg.inv(S)
        t.x = t.x + K @ y
        t.P = (np.eye(4) - K @ self.Hm) @ t.P
        t.w, t.h = 0.7 * t.w + 0.3 * d[2], 0.7 * t.h + 0.3 * d[3]
        t.hits += 1
        t.misses = 0
