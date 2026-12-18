"""Turn tracks into business signals: line counts, zone occupancy and dwell, heatmap, and rule-based events."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .track import Track


@dataclass
class Line:
    name: str
    p1: tuple[int, int]
    p2: tuple[int, int]
    in_direction: str = "down"          # crossing toward +y (down) or -y (up) counts as "in"
    margin: float = 6.0                 # hysteresis in pixels, so jitter on the line is not counted


@dataclass
class Zone:
    name: str
    polygon: list[tuple[int, int]]
    kind: str = "watch"                 # restricted | crowd | watch
    max_dwell_s: float = 5.0            # restricted: alert after this many seconds inside
    max_people: int = 4                 # crowd: alert when this many people are inside...
    min_crowd_s: float = 2.0            # ...for at least this long
    cooldown_s: float = 60.0            # crowd: no repeat alert for this zone within this time

    def contains(self, pt: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(np.array(self.polygon, np.int32), (float(pt[0]), float(pt[1])), False) >= 0


@dataclass
class Event:
    type: str                           # loitering | crowding
    zone: str
    frame: int
    time_s: float
    track_ids: list[int]
    details: dict = field(default_factory=dict)


class Analytics:
    def __init__(self, lines: list[Line], zones: list[Zone], fps: float, shape: tuple[int, int], bucket_s: int = 60):
        self.lines, self.zones, self.fps, self.bucket_s = lines, zones, fps, bucket_s
        self.counts = {l.name: {"in": 0, "out": 0} for l in lines}
        self.counts_by_bucket: dict[int, dict[str, int]] = {}   # bucket start (s) -> in/out
        self._side: dict[tuple[str, int], int] = {}
        self.dwell: dict[tuple[str, int], int] = {}            # frames inside zone per track
        self._alerted: set[tuple[str, str, int]] = set()
        self._crowd_since: dict[str, int | None] = {z.name: None for z in zones}
        self._crowd_alerted: dict[str, bool] = {z.name: False for z in zones}
        self._last_crowd_alert: dict[str, float] = {}           # zone -> time (s) of its last crowding alert
        self.occupancy: dict[str, list[int]] = {z.name: [] for z in zones}
        self.heat = np.zeros(shape, np.float32)

    def _side_of(self, line: Line, pt) -> float:
        (x1, y1), (x2, y2) = line.p1, line.p2
        # signed distance of pt from the line; positive = below for a left-to-right line
        return ((x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1)) / max(np.hypot(x2 - x1, y2 - y1), 1e-6)

    def update(self, frame_idx: int, tracks: list[Track]) -> list[Event]:
        events: list[Event] = []
        t_s = frame_idx / self.fps
        bucket = int(t_s // self.bucket_s) * self.bucket_s
        for tr in tracks:
            c = tr.center
            ix, iy = int(c[0]), int(c[1])
            if 0 <= iy < self.heat.shape[0] and 0 <= ix < self.heat.shape[1]:
                self.heat[iy, ix] += 1
            for line in self.lines:
                d = self._side_of(line, c)
                if abs(d) < line.margin:
                    continue
                side = 1 if d > 0 else -1
                key = (line.name, tr.id)
                prev = self._side.get(key)
                self._side[key] = side
                if prev is not None and prev != side and self._within_segment(line, c):
                    went_down = side == 1
                    direction = "in" if went_down == (line.in_direction == "down") else "out"
                    self.counts[line.name][direction] += 1
                    m = self.counts_by_bucket.setdefault(bucket, {"in": 0, "out": 0})
                    m[direction] += 1
        for z in self.zones:
            inside = [tr for tr in tracks if z.contains(tr.center)]
            self.occupancy[z.name].append(len(inside))
            for tr in inside:
                k = (z.name, tr.id)
                self.dwell[k] = self.dwell.get(k, 0) + 1
                if z.kind == "restricted" and self.dwell[k] / self.fps >= z.max_dwell_s and ("loitering", z.name, tr.id) not in self._alerted:
                    self._alerted.add(("loitering", z.name, tr.id))
                    events.append(Event("loitering", z.name, frame_idx, round(t_s, 1), [tr.id],
                                        {"dwell_s": round(self.dwell[k] / self.fps, 1), "limit_s": z.max_dwell_s}))
            if z.kind == "crowd":
                if len(inside) >= z.max_people:
                    since = self._crowd_since[z.name]
                    if since is None:
                        self._crowd_since[z.name] = frame_idx
                    elif (frame_idx - since) / self.fps >= z.min_crowd_s and not self._crowd_alerted[z.name]:
                        self._crowd_alerted[z.name] = True
                        last = self._last_crowd_alert.get(z.name)
                        # a crowd that briefly thinned out and came back is the same crowd: no repeat alert
                        if last is None or t_s - last >= z.cooldown_s:
                            self._last_crowd_alert[z.name] = t_s
                            events.append(Event("crowding", z.name, frame_idx, round(t_s, 1), [t.id for t in inside],
                                                {"people": len(inside), "limit": z.max_people, "for_s": z.min_crowd_s}))
                else:
                    self._crowd_since[z.name] = None
                    self._crowd_alerted[z.name] = False        # re-arm once the crowd clears
        return events

    @staticmethod
    def _within_segment(line: Line, pt) -> bool:
        (x1, y1), (x2, y2) = line.p1, line.p2
        vx, vy = x2 - x1, y2 - y1
        t = ((pt[0] - x1) * vx + (pt[1] - y1) * vy) / max(vx * vx + vy * vy, 1e-6)
        return -0.05 <= t <= 1.05

    def heatmap_image(self, background: np.ndarray) -> np.ndarray:
        h = cv2.GaussianBlur(self.heat, (0, 0), 12)
        if h.max() > 0:
            h = (h / h.max() * 255).astype(np.uint8)
        else:
            h = h.astype(np.uint8)
        color = cv2.applyColorMap(h, cv2.COLORMAP_JET)
        alpha = (h.astype(np.float32) / 255.0 * 0.7)[..., None]
        return (background * (1 - alpha) + color * alpha).astype(np.uint8)
