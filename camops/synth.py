"""Generate a synthetic top-down camera clip with ground truth, so the whole system runs without real footage.

Scene: a shop entrance seen from above. People walk in and out across a counting line, a group bunches up
at the entrance, and one person lingers in a staff-only area. Every person's position is recorded per frame.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 480, 20


@dataclass
class Walker:
    id: int
    start: int                      # first frame
    waypoints: list[tuple[float, float, int]]   # (x, y, frames to reach it from previous point)
    color: tuple[int, int, int]
    radius: int

    def position(self, f: int) -> tuple[float, float] | None:
        t = f - self.start
        if t < 0:
            return None
        x, y = self.waypoints[0][:2]
        for nx, ny, n in self.waypoints[1:]:
            if t <= n:
                a = t / n
                return x + (nx - x) * a, y + (ny - y) * a
            t -= n
            x, y = nx, ny
        return None  # finished


def _floor(rng: np.random.Generator) -> np.ndarray:
    img = np.full((H, W, 3), (150, 158, 165), np.uint8)
    img = cv2.add(img, rng.integers(0, 12, (H, W, 3), dtype=np.uint8))
    for x in range(0, W, 80):                                  # floor tiles
        cv2.line(img, (x, 0), (x, H), (138, 145, 150), 1)
    for y in range(0, H, 80):
        cv2.line(img, (0, y), (W, y), (138, 145, 150), 1)
    cv2.rectangle(img, (0, 0), (W, 40), (90, 95, 100), -1)    # door frame / wall at the top
    cv2.rectangle(img, (230, 0), (410, 40), (60, 120, 160), -1)
    cv2.rectangle(img, (470, 300), (630, 470), (120, 135, 150), -1)  # staff-only floor mat
    cv2.putText(img, "STAFF", (515, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 110, 120), 2)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_walkers(seed: int = 7) -> list[Walker]:
    rng = np.random.default_rng(seed)
    palette = [(40, 40, 200), (200, 80, 40), (40, 160, 60), (30, 30, 30), (180, 180, 40), (150, 50, 150), (60, 140, 220)]
    walkers: list[Walker] = []
    wid = 1

    def add(start, pts):
        nonlocal wid
        walkers.append(Walker(wid, start, pts, palette[wid % len(palette)], int(rng.integers(13, 17))))
        wid += 1

    # steady flow in (top -> bottom) and out (bottom -> top) through the door, crossing the line at y=240
    for i in range(10):
        x0 = float(rng.uniform(250, 390))
        add(10 + i * 52, [(x0, 20, 0), (x0 + rng.uniform(-60, 60), 300, 90), (float(rng.uniform(60, 420)), 500, 70)])
    for i in range(6):
        x0 = float(rng.uniform(80, 400))
        add(40 + i * 85, [(x0, 500, 0), (float(rng.uniform(260, 380)), 240, 80), (float(rng.uniform(270, 370)), 20, 70)])
    # a group arrives together and waits near the entrance (crowding)
    for j in range(5):
        add(300 + j * 8, [(250 + j * 30, 20, 0), (215 + j * 48, 115 + (j % 2) * 45, 50), (218 + j * 48, 118 + (j % 2) * 45, 120),
                          (200 + j * 50, 500, 110)])
    # someone wanders into the staff-only area and lingers there
    add(120, [(120, 500, 0), (300, 330, 60), (540, 380, 60), (560, 400, 90), (530, 370, 90), (550, 390, 60), (600, 500, 40)])
    return walkers


def render(out_dir: str | Path, seconds: int = 30, seed: int = 7) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    floor = _floor(rng)
    walkers = make_walkers(seed)
    video_path = out / "entrance.mp4"
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    frames_gt = []
    for f in range(seconds * FPS):
        img = floor.copy()
        gain = 1.0 + 0.04 * np.sin(f / 37)                     # slow lighting drift
        img = cv2.convertScaleAbs(img, alpha=gain, beta=0)
        objs = []
        for w in walkers:
            p = w.position(f)
            if p is None:
                continue
            x, y = p
            objs.append({"id": w.id, "x": round(x, 1), "y": round(y, 1), "r": w.radius})
            if not (0 <= y < H and 0 <= x < W):
                continue
            c = (int(x), int(y))
            cv2.ellipse(img, (c[0] + 4, c[1] + 5), (w.radius + 2, w.radius), 0, 0, 360, (95, 100, 105), -1)  # shadow
            cv2.ellipse(img, c, (w.radius + 4, w.radius), 0, 0, 360, w.color, -1)                         # shoulders
            cv2.circle(img, c, max(w.radius - 6, 5), (60, 80, 110), -1)                                    # head
        noise = rng.normal(0, 3, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(img)
        frames_gt.append(objs)
    vw.release()
    gt = {"fps": FPS, "width": W, "height": H, "frames": frames_gt}
    (out / "entrance_gt.json").write_text(json.dumps(gt))
    return {"video": str(video_path), "frames": len(frames_gt), "people": len(walkers)}


if __name__ == "__main__":
    print(render(Path(__file__).resolve().parent.parent / "sample_data"))
