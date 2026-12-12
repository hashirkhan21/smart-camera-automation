"""Run the full system over a video: detect -> track -> analytics -> incidents -> outputs."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .analytics import Analytics, Line, Zone
from .automation import IncidentManager
from .dashboard import write_dashboard
from .detect import MotionDetector, YoloDetector
from .llm import LLMClient
from .track import Tracker

ZONE_COLORS = {"restricted": (40, 40, 220), "crowd": (0, 170, 255), "watch": (200, 200, 0)}


@dataclass
class RunResult:
    frames: int
    seconds: float
    fps_processed: float
    counts: dict
    incidents: int
    outputs: dict = field(default_factory=dict)
    tracks_per_frame: list = field(default_factory=list)


def load_config(path: str | Path) -> tuple[list[Line], list[Zone], dict]:
    cfg = json.loads(Path(path).read_text())
    lines = [Line(l["name"], tuple(l["p1"]), tuple(l["p2"]), l.get("in_direction", "down")) for l in cfg.get("lines", [])]
    zones = [Zone(z["name"], [tuple(p) for p in z["polygon"]], z.get("kind", "watch"), z.get("max_dwell_s", 5.0),
                  z.get("max_people", 4), z.get("min_crowd_s", 2.0)) for z in cfg.get("zones", [])]
    return lines, zones, cfg


def draw(frame, tracks, lines, zones, analytics, frame_idx, fps):
    out = frame.copy()
    overlay = out.copy()
    for z in zones:
        cv2.fillPoly(overlay, [np.array(z.polygon, np.int32)], ZONE_COLORS.get(z.kind, (200, 200, 0)))
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    for z in zones:
        pts = np.array(z.polygon, np.int32)
        cv2.polylines(out, [pts], True, ZONE_COLORS.get(z.kind, (200, 200, 0)), 2)
        cv2.putText(out, f"{z.name}: {analytics.occupancy[z.name][-1]}", tuple(pts[0] + [6, 18]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    for l in lines:
        cv2.line(out, l.p1, l.p2, (255, 255, 255), 2)
        c = analytics.counts[l.name]
        cv2.putText(out, f"IN {c['in']}  OUT {c['out']}", (l.p1[0] + 5, l.p1[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for t in tracks:
        x, y, w, h = t.box
        color = tuple(int(v) for v in np.random.default_rng(t.id).integers(60, 255, 3))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, f"#{t.id}", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        pts = np.array(t.history[-25:], np.int32)
        if len(pts) > 1:
            cv2.polylines(out, [pts], False, color, 1)
    cv2.putText(out, f"t={frame_idx / fps:5.1f}s", (out.shape[1] - 110, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def run(video: str | Path, config: str | Path, out_dir: str | Path, llm: LLMClient | None = None,
        detector: str = "motion", webhook_url: str = "", save_video: bool = True) -> RunResult:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "incidents.csv").unlink(missing_ok=True)
    lines, zones, cfg = load_config(config)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = MotionDetector(**cfg.get("motion", {})) if detector == "motion" else YoloDetector()
    tracker = Tracker(**cfg.get("tracker", {}))
    analytics = Analytics(lines, zones, fps, (h, w), cfg.get("bucket_s", 60))
    incidents = IncidentManager(out, llm or LLMClient(), webhook_url, cfg.get("camera", "camera-1"))
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if save_video else None
    events_f = (out / "events.jsonl").open("w")

    t0, f, first_frame, per_frame = time.perf_counter(), 0, None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if first_frame is None:
            first_frame = frame.copy()
        tracks = tracker.update(det(frame))
        per_frame.append([(t.id, *t.center) for t in tracks])
        for e in analytics.update(f, tracks):
            events_f.write(json.dumps(e.__dict__) + "\n")
            incidents.handle(e, frame, {t.id: t.box for t in tracks})
        if writer:
            writer.write(draw(frame, tracks, lines, zones, analytics, f, fps))
        f += 1
    elapsed = time.perf_counter() - t0
    cap.release()
    events_f.close()
    if writer:
        writer.release()

    cv2.imwrite(str(out / "heatmap.png"), analytics.heatmap_image(first_frame if first_frame is not None else np.zeros((h, w, 3), np.uint8)))
    total = {"in": sum(c["in"] for c in analytics.counts.values()), "out": sum(c["out"] for c in analytics.counts.values())}
    stats = {
        "camera": cfg.get("camera", "camera-1"),
        "duration_s": round(f / fps, 1),
        "entered": total["in"],
        "exited": total["out"],
        "counts_by_line": analytics.counts,
        "bucket_s": analytics.bucket_s,
        "counts_by_bucket": {str(k): v for k, v in sorted(analytics.counts_by_bucket.items())},
        "occupancy_peak": {z: max(v) if v else 0 for z, v in analytics.occupancy.items()},
        "incidents": [i.__dict__ for i in incidents.incidents],
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    report = incidents.shift_report(stats)
    (out / "shift_report.md").write_text(f"# Shift report: {stats['camera']}\n\n{report}\n")
    write_dashboard(out, stats, report)
    return RunResult(f, elapsed, f / elapsed if elapsed else 0, analytics.counts, len(incidents.incidents),
                     {k: str(out / k) for k in ("annotated.mp4", "heatmap.png", "events.jsonl", "incidents.csv", "stats.json", "shift_report.md", "dashboard.html")},
                     per_frame)
