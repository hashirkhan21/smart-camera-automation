"""Run the full system over a video: detect -> track -> analytics -> incidents -> outputs."""
from __future__ import annotations

import inspect
import json
import re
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
    tracks_per_frame: list = field(default_factory=list)   # video files only (used by the evaluation script)
    incident_list: list = field(default_factory=list)


class ConfigError(ValueError):
    """A camera config that cannot work, with a message that says which entry and why."""


def _point(value, where: str) -> tuple[int, int]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
        raise ConfigError(f"{where}: expected a point [x, y], got {value!r}")
    return int(value[0]), int(value[1])


def _positive(entry: dict, key: str, default, where: str):
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{where}: {key} must be a positive number, got {value!r}")
    return value


def load_config(path: str | Path) -> tuple[list[Line], list[Zone], dict]:
    """Read and check a camera config. Every problem is reported by name (e.g. "zones[1] 'doorway'")."""
    try:
        cfg = json.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: expected a JSON object with 'lines' and 'zones'")
    if not cfg.get("lines") and not cfg.get("zones"):
        raise ConfigError(f"{path}: add at least one counting line or zone")

    lines, names = [], set()
    for i, l in enumerate(cfg.get("lines", [])):
        where = f"lines[{i}] {l.get('name', '')!r}" if isinstance(l, dict) else f"lines[{i}]"
        if not isinstance(l, dict) or not l.get("name"):
            raise ConfigError(f"{where}: each line needs a name, p1 and p2")
        p1, p2 = _point(l.get("p1"), f"{where} p1"), _point(l.get("p2"), f"{where} p2")
        if p1 == p2:
            raise ConfigError(f"{where}: p1 and p2 are the same point")
        (x1, y1), (x2, y2) = p1, p2
        across = ("down", "up") if abs(x2 - x1) >= abs(y2 - y1) else ("left", "right")
        direction = l.get("in_direction", across[0])
        if direction not in across:
            shape = "mostly horizontal" if across[0] == "down" else "mostly vertical"
            raise ConfigError(f"{where}: the line is {shape}, so in_direction must be "
                              f"{across[0]!r} or {across[1]!r}, got {direction!r}")
        if l["name"] in names:
            raise ConfigError(f"{where}: name {l['name']!r} is used twice")
        names.add(l["name"])
        lines.append(Line(l["name"], p1, p2, direction))

    zones = []
    for i, z in enumerate(cfg.get("zones", [])):
        where = f"zones[{i}] {z.get('name', '')!r}" if isinstance(z, dict) else f"zones[{i}]"
        if not isinstance(z, dict) or not z.get("name"):
            raise ConfigError(f"{where}: each zone needs a name and a polygon")
        poly = z.get("polygon")
        if not isinstance(poly, list) or len(poly) < 3:
            raise ConfigError(f"{where}: polygon needs at least 3 points")
        polygon = [_point(p, f"{where} polygon") for p in poly]
        area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]))) / 2
        if area == 0:  # all points on one line: no one can ever be inside, so the zone would stay silent
            raise ConfigError(f"{where}: polygon has no area (its points are on one line or repeated)")
        kind = z.get("kind", "watch")
        if kind not in ("restricted", "crowd", "watch"):
            raise ConfigError(f"{where}: kind must be restricted, crowd or watch, got {kind!r}")
        if z["name"] in names:
            raise ConfigError(f"{where}: name {z['name']!r} is used twice")
        names.add(z["name"])
        cooldown = z.get("cooldown_s", 60.0)
        if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or cooldown < 0:
            raise ConfigError(f"{where}: cooldown_s must be 0 or more, got {cooldown!r}")
        zones.append(Zone(z["name"], polygon, kind, _positive(z, "max_dwell_s", 5.0, where),
                          int(_positive(z, "max_people", 4, where)), _positive(z, "min_crowd_s", 2.0, where), cooldown))
    _positive(cfg, "bucket_s", 60, "bucket_s")
    for section, cls in (("motion", MotionDetector), ("tracker", Tracker)):
        _check_tuning(cfg, section, cls)
    _check_yolo(cfg)
    return lines, zones, cfg


def _check_yolo(cfg: dict) -> None:
    """Optional "yolo" block for --detector yolo: {"weights": "yolov8n.pt", "classes": [0, 2], "conf": 0.35}."""
    block = cfg.get("yolo", {})
    if not isinstance(block, dict):
        raise ConfigError(f"yolo: expected an object of settings, got {block!r}")
    for key in block:
        if key not in ("weights", "classes", "conf"):
            raise ConfigError(f"yolo: unknown setting {key!r} (known: weights, classes, conf)")
    if "weights" in block and (not isinstance(block["weights"], str) or not block["weights"].strip()):
        raise ConfigError(f"yolo: weights must be a model file name or path, got {block['weights']!r}")
    classes = block.get("classes", [0])
    if (not isinstance(classes, list) or not classes
            or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in classes)):
        raise ConfigError(f"yolo: classes must be a list of class numbers such as [0] for people, got {classes!r}")
    conf = block.get("conf", 0.35)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 < conf <= 1:
        raise ConfigError(f"yolo: conf must be between 0 and 1, got {conf!r}")


def _check_tuning(cfg: dict, section: str, cls) -> None:
    """Check a tuning block ("motion", "tracker") before the run, not as a TypeError mid-video."""
    block = cfg.get(section, {})
    if not isinstance(block, dict):
        raise ConfigError(f"{section}: expected an object of settings, got {block!r}")
    params = {n: p for n, p in inspect.signature(cls.__init__).parameters.items() if n != "self"}
    for key, value in block.items():
        if key not in params:
            raise ConfigError(f"{section}: unknown setting {key!r} (known: {', '.join(params)})")
        _positive(block, key, None, section)
        # e.g. OpenCV refuses a fractional "history" with a TypeError once the video is already open
        if params[key].annotation in (int, "int") and not float(value).is_integer():
            raise ConfigError(f"{section}: {key} must be a whole number, got {value!r}")
        if params[key].annotation in (int, "int"):
            block[key] = int(value)  # 1500.0 from a JSON editor is fine, but OpenCV wants 1500


DEFAULT_FPS = 20.0


def usable_fps(reported: float) -> float:
    """The frame rate to time dwell, crowding and buckets by.

    Some RTSP cameras report 0, or their clock rate (90000) as the frame rate through OpenCV; taken
    as is, 10 seconds of loitering would read as a fraction of a second and no alert would ever fire.
    """
    if 1 <= reported <= 240:
        return reported
    print(f"  ! the video reports {reported:g} frames per second, which can't be right; timing by {DEFAULT_FPS:g} fps")
    return DEFAULT_FPS


def check_fits_frame(lines: list[Line], zones: list[Zone], width: int, height: int) -> list[str]:
    """Warnings for points outside the video frame (usually a config drawn for another camera resolution)."""
    out = []
    for l in lines:
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in (l.p1, l.p2)):
            out.append(f"line {l.name!r} has a point outside the {width}x{height} frame")
    for z in zones:
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in z.polygon):
            out.append(f"zone {z.name!r} has a point outside the {width}x{height} frame")
    return out


def draw(frame, tracks, lines, zones, analytics, frame_idx, fps):
    out = frame.copy()
    overlay = out.copy()
    for z in zones:
        cv2.fillPoly(overlay, [np.array(z.polygon, np.int32)], ZONE_COLORS.get(z.kind, (200, 200, 0)))
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    for z in zones:
        pts = np.array(z.polygon, np.int32)
        cv2.polylines(out, [pts], True, ZONE_COLORS.get(z.kind, (200, 200, 0)), 2)
        cv2.putText(out, f"{z.name}: {analytics.occupancy[z.name]}", tuple(pts[0] + [6, 18]),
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


def redact(source: str | Path) -> str:
    """The video path or stream URL with any password hidden: rtsp://admin:secret@cam/1 ->
    rtsp://admin:***@cam/1. Camera URLs often carry credentials, and messages end up in logs."""
    return re.sub(r"(\w+://[^/:@\s]*):[^/@\s]*@", r"\1:***@", str(source))


def _is_stream(source: str | Path) -> bool:
    return "://" in str(source)


def run(video: str | Path, config: str | Path, out_dir: str | Path, llm: LLMClient | None = None,
        detector: str = "motion", webhook_url: str = "", save_video: bool = True,
        max_seconds: float | None = None, reconnects: int = 5) -> RunResult:
    """Process a video file or a live stream.

    ``max_seconds`` stops after that much video (a stream otherwise runs until it ends).
    For a stream URL, a dropped connection is reopened up to ``reconnects`` times in a row.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines, zones, cfg = load_config(config)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(redact(video))
    fps = usable_fps(cap.get(cv2.CAP_PROP_FPS))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    for warning in check_fits_frame(lines, zones, w, h):
        print(f"  ! config: {warning}")
    if detector == "motion":
        det = MotionDetector(**cfg.get("motion", {}))
    else:
        yolo = dict(cfg.get("yolo", {}))
        if "classes" in yolo:
            yolo["classes"] = tuple(yolo["classes"])
        det = YoloDetector(**yolo)
    tracker = Tracker(**cfg.get("tracker", {}))
    analytics = Analytics(lines, zones, fps, (h, w), cfg.get("bucket_s", 60))
    incidents = IncidentManager(out, llm or LLMClient(), webhook_url, cfg.get("camera", "camera-1"), live=_is_stream(video))
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if save_video else None
    events_f = (out / "events.jsonl").open("w")

    t0, f, first_frame, per_frame = time.perf_counter(), 0, None, []
    keep_tracks = not _is_stream(video)  # one entry per frame would grow without limit on a 24/7 stream
    max_frames = int(max_seconds * fps) if max_seconds else None
    failures = 0
    try:
        while max_frames is None or f < max_frames:
            ok, frame = cap.read()
            if not ok:
                if not _is_stream(video) or failures >= reconnects:
                    break
                failures += 1
                print(f"  ! stream dropped, reconnecting ({failures}/{reconnects})")
                cap.release()
                time.sleep(min(2 ** failures, 30))
                cap = cv2.VideoCapture(str(video))
                continue
            failures = 0
            if first_frame is None:
                first_frame = frame.copy()
            tracks = tracker.update(det(frame))
            if keep_tracks:
                per_frame.append([(t.id, *t.center) for t in tracks])
            for e in analytics.update(f, tracks):
                events_f.write(json.dumps(e.__dict__) + "\n")
                incidents.handle(e, frame, {t.id: t.box for t in tracks})
            if writer:
                writer.write(draw(frame, tracks, lines, zones, analytics, f, fps))
            f += 1
    except KeyboardInterrupt:  # Ctrl+C is how a live stream is stopped: still write stats, report and dashboard
        print(f"\n  stopped by Ctrl+C after {f} frames; writing the outputs for what was processed")
    finally:  # close the video, writer and event log even if a frame raises, so outputs stay readable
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
        "live": _is_stream(video),
        "entered": total["in"],
        "exited": total["out"],
        "counts_by_line": analytics.counts,
        "bucket_s": analytics.bucket_s,
        "counts_by_bucket": {str(k): v for k, v in sorted(analytics.counts_by_bucket.items())},
        "occupancy_peak": dict(analytics.occupancy_peak),
        "incidents": [i.__dict__ for i in incidents.incidents],
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    report = incidents.shift_report(stats)
    (out / "shift_report.md").write_text(f"# Shift report: {stats['camera']}\n\n{report}\n")
    write_dashboard(out, stats, report)
    return RunResult(f, elapsed, f / elapsed if elapsed else 0, analytics.counts, len(incidents.incidents),
                     {k: str(out / k) for k in ("annotated.mp4", "heatmap.png", "events.jsonl", "incidents.csv", "stats.json", "shift_report.md", "dashboard.html")},
                     per_frame, incidents.incidents)
