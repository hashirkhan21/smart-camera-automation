import json
import re
from pathlib import Path

import numpy as np
import pytest

from camops.analytics import Analytics, Line, Zone
from camops.automation import IncidentManager
from camops.llm import LLMClient, LLMConfig, LLMError
from camops.pipeline import run
from camops.synth import render
from camops.track import Tracker, hungarian

ROOT = Path(__file__).resolve().parent.parent


class T:
    def __init__(self, i, x, y):
        self.id, self.center = i, (x, y)


def test_hungarian_finds_optimal_assignment():
    cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]], float)
    pairs = hungarian(cost)
    assert sum(cost[i, j] for i, j in pairs) == 5
    assert len(hungarian(np.array([[1, 9], [9, 1], [5, 5]], float))) == 2   # rectangular


def test_tracker_keeps_ids_through_crossing_paths():
    tr = Tracker(max_distance=30, min_hits=2)
    ids = set()
    for f in range(40):                       # two objects cross each other diagonally
        a = (10 + f * 5, 10 + f * 5)
        b = (210 - f * 5, 10 + f * 5)
        out = tr.update([(a[0] - 8, a[1] - 8, 16, 16), (b[0] - 8, b[1] - 8, 16, 16)])
        ids |= {t.id for t in out}
    assert ids == {1, 2}


def test_tracker_survives_short_occlusion():
    tr = Tracker(max_misses=5, min_hits=2)
    for f in range(10):
        tr.update([(f * 4, 50, 16, 16)])
    for _ in range(10, 13):
        tr.update([])                         # object hidden for 3 frames
    out = tr.update([(13 * 4, 50, 16, 16)])
    assert [t.id for t in out] == [1]


def test_line_counts_in_and_out_with_hysteresis():
    an = Analytics([Line("door", (0, 100), (200, 100), "down")], [], 20, (200, 200))
    for y in list(range(80, 121, 2)) + [98, 102, 99, 101] + list(range(120, 79, -2)):
        an.update(0, [T(1, 50, y)])
    assert an.counts["door"] == {"in": 1, "out": 1}   # jitter on the line is ignored


def test_restricted_zone_and_crowding_events():
    zr = Zone("staff", [(0, 0), (50, 0), (50, 50), (0, 50)], "restricted", max_dwell_s=1.0)
    zc = Zone("door", [(100, 0), (200, 0), (200, 100), (100, 100)], "crowd", max_people=3, min_crowd_s=0.5)
    an = Analytics([], [zr, zc], 10, (200, 200))
    events = []
    for f in range(15):
        events += an.update(f, [T(1, 20, 20), T(2, 120, 50), T(3, 150, 50), T(4, 180, 50)])
    kinds = sorted(e.type for e in events)
    assert kinds == ["crowding", "loitering"]          # each raised once, not every frame


class FakeLLM(LLMClient):
    def __init__(self, reply):
        self.config = LLMConfig(provider="fake", model="fake")
        self.reply = reply

    def complete(self, *a, **k):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _event():
    from camops.analytics import Event
    return Event("loitering", "staff-only", 10, 0.5, [7], {"dwell_s": 4.0, "limit_s": 4.0})


def test_incident_uses_llm_and_falls_back(tmp_path):
    frame = np.zeros((100, 100, 3), np.uint8)
    good = FakeLLM('{"title": "Visitor in staff area", "severity": "high", "summary": "s", "recommended_action": "a"}')
    inc = IncidentManager(tmp_path, good).handle(_event(), frame, {7: (10, 10, 20, 20)})
    assert inc.written_by == "llm" and inc.severity == "high"
    inc2 = IncidentManager(tmp_path / "b", FakeLLM(LLMError("down"))).handle(_event(), frame, {})
    assert inc2.written_by == "template" and "staff-only" in inc2.title
    assert (tmp_path / "snapshots" / inc.snapshot).exists()
    assert "Visitor in staff area" in (tmp_path / "incidents.csv").read_text()


def test_each_run_starts_a_fresh_incident_log(tmp_path):
    import csv as _csv
    frame = np.zeros((100, 100, 3), np.uint8)
    first = IncidentManager(tmp_path, FakeLLM(LLMError("down")))
    first.handle(_event(), frame, {})
    first.handle(_event(), frame, {})
    assert len(list((tmp_path / "snapshots").glob("incident_*.jpg"))) == 2

    IncidentManager(tmp_path, FakeLLM(LLMError("down")))  # a quiet second run
    with (tmp_path / "incidents.csv").open() as f:
        reader = _csv.DictReader(f)
        assert reader.fieldnames[:3] == ["id", "type", "zone"] and list(reader) == []
    assert list((tmp_path / "snapshots").glob("incident_*.jpg")) == []


@pytest.mark.slow
def test_end_to_end_on_synthetic_clip(tmp_path):
    render(tmp_path / "data", seconds=30)
    r = run(tmp_path / "data" / "entrance.mp4", ROOT / "sample_data" / "entrance_config.json", tmp_path / "out",
            LLMClient(LLMConfig("offline")), save_video=False)
    assert r.counts["entrance"] == {"in": 15, "out": 6}
    stats = json.loads((tmp_path / "out" / "stats.json").read_text())
    assert {i["type"] for i in stats["incidents"]} == {"loitering", "crowding"}
    assert (tmp_path / "out" / "dashboard.html").stat().st_size > 10_000


@pytest.mark.parametrize("reply, written_by, title, severity", [
    ('{"title": "Visitor in staff area", "severity": "HIGH"}', "llm", "Visitor in staff area", "high"),  # partial
    ('{"title": "Visitor", "severity": "urgent", "summary": "s", "recommended_action": "a"}', "llm", "Visitor", "medium"),
    ('{"title": "", "summary": null}', "template", "Person lingering in staff-only", "medium"),
    ('["not", "an", "object"]', "template", "Person lingering in staff-only", "medium"),
])
def test_incident_write_up_survives_incomplete_model_replies(tmp_path, reply, written_by, title, severity):
    inc = IncidentManager(tmp_path, FakeLLM(reply)).handle(_event(), np.zeros((50, 50, 3), np.uint8), {})
    assert (inc.written_by, inc.title, inc.severity) == (written_by, title, severity)
    assert inc.summary and inc.recommended_action  # missing fields come from the template, never empty


def _cfg(tmp_path, data):
    path = tmp_path / "cam.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


ZONE = {"name": "door", "polygon": [[0, 0], [10, 0], [10, 10]]}


@pytest.mark.parametrize("data, message", [
    ("{not json", "not valid JSON"),
    ({}, "at least one counting line or zone"),
    ({"lines": [{"name": "a", "p1": [0, 0], "p2": [0, 0]}]}, "same point"),
    ({"lines": [{"name": "a", "p1": [0, 0], "p2": [5]}]}, "lines[0] 'a' p2: expected a point"),
    ({"lines": [{"name": "a", "p1": [0, 0], "p2": [5, 5], "in_direction": "left"}]}, "in_direction"),
    ({"zones": [{"name": "door", "polygon": [[0, 0], [1, 1]]}]}, "zones[0] 'door': polygon needs at least 3 points"),
    ({"zones": [{**ZONE, "kind": "vip"}]}, "kind must be"),
    ({"zones": [{**ZONE, "kind": "crowd", "max_people": 0}]}, "max_people must be a positive number"),
    ({"zones": [ZONE, ZONE]}, "used twice"),
])
def test_bad_configs_are_named_clearly(tmp_path, data, message):
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(_cfg(tmp_path, data))


def test_sample_config_loads_and_fits_the_sample_frame():
    from camops.pipeline import check_fits_frame, load_config
    lines, zones, _ = load_config(ROOT / "sample_data" / "entrance_config.json")
    assert [l.name for l in lines] == ["entrance"] and len(zones) == 2
    assert check_fits_frame(lines, zones, 640, 480) == []
    assert check_fits_frame(lines, zones, 320, 240)  # drawn for 640x480, so a smaller frame is flagged


def test_max_seconds_stops_early(tmp_path):
    render(tmp_path / "data", seconds=4)
    r = run(tmp_path / "data" / "entrance.mp4", ROOT / "sample_data" / "entrance_config.json", tmp_path / "out",
            LLMClient(LLMConfig("offline")), save_video=False, max_seconds=1.5)
    assert r.frames == 30  # 1.5 s at 20 fps
    assert json.loads((tmp_path / "out" / "stats.json").read_text())["duration_s"] == 1.5


def test_stream_reconnects_then_gives_up(tmp_path, monkeypatch):
    import camops.pipeline as pl

    opened = []

    class DeadStream:
        def __init__(self, src):
            opened.append(src)

        def isOpened(self):
            return True

        def get(self, prop):
            return {pl.cv2.CAP_PROP_FPS: 20, pl.cv2.CAP_PROP_FRAME_WIDTH: 640, pl.cv2.CAP_PROP_FRAME_HEIGHT: 480}.get(prop, 0)

        def read(self):
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(pl.cv2, "VideoCapture", DeadStream)
    monkeypatch.setattr(pl.time, "sleep", lambda s: None)
    r = run("rtsp://camera.example/stream", ROOT / "sample_data" / "entrance_config.json", tmp_path / "out",
            LLMClient(LLMConfig("offline")), save_video=False, reconnects=2)
    assert r.frames == 0 and len(opened) == 3  # first open + 2 reconnects


@pytest.mark.parametrize("argv, env, message", [
    (["missing.mp4", "--config", "sample_data/entrance_config.json"], {}, "video not found"),
    (["sample_data/entrance.mp4", "--config", "nope.json"], {}, "config file not found"),
    (["sample_data/entrance.mp4", "--config", "sample_data/entrance_config.json", "--max-seconds", "0"], {}, "must be positive"),
    (["sample_data/entrance.mp4", "--config", "sample_data/entrance_config.json"], {"LLM_PROVIDER": "anthropic"}, "LLM_MODEL"),
    (["sample_data/entrance.mp4", "--config", "sample_data/entrance_config.json", "--webhook", "hooks.slack.com/x"], {},
     "--webhook must be an http(s) URL"),
])
def test_cli_explains_bad_arguments(monkeypatch, capsys, argv, env, message):
    from camops.__main__ import main
    monkeypatch.chdir(ROOT)
    for var in ("LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2 and message in capsys.readouterr().err


def _flicker(zone, seconds=20, fps=10):
    """Four people in the doorway, with the detector missing one of them for a frame every 3 s."""
    an = Analytics([], [zone], fps, (200, 200))
    events = []
    for f in range(seconds * fps):
        people = [T(i, 120 + 15 * i, 50) for i in range(4)]
        if f % 30 == 29:
            people = people[:3]
        events += an.update(f, people)
    return [e for e in events if e.type == "crowding"]


def test_flickering_crowd_alerts_once_within_cooldown():
    door = dict(name="door", polygon=[(100, 0), (200, 0), (200, 100), (100, 100)], kind="crowd",
                max_people=4, min_crowd_s=1.0)
    assert len(_flicker(Zone(**door))) == 1                   # default 60 s cooldown
    assert len(_flicker(Zone(**door, cooldown_s=0))) > 3      # without it, every flicker re-alerts


def test_cooldown_is_validated(tmp_path):
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match="cooldown_s"):
        load_config(_cfg(tmp_path, {"zones": [{**ZONE, "cooldown_s": -5}]}))


@pytest.mark.parametrize("extra, message", [
    ({"motion": {"min_aera": 200}}, "unknown setting 'min_aera'"),
    ({"tracker": {"max_misses": 0}}, "max_misses must be a positive number"),
    ({"tracker": [45, 12]}, "tracker: expected an object"),
    ({"bucket_s": "60"}, "bucket_s must be a positive number"),
])
def test_tuning_blocks_are_checked_before_the_run(tmp_path, extra, message):
    from camops.pipeline import ConfigError, load_config
    cfg = json.loads((ROOT / "sample_data" / "entrance_config.json").read_text())
    cfg.update(extra)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(path)


def test_sample_config_tuning_is_accepted():
    from camops.pipeline import load_config
    _, _, cfg = load_config(ROOT / "sample_data" / "entrance_config.json")
    assert cfg["motion"]["history"] == 1500


def test_webhook_outcome_is_recorded_per_incident(tmp_path, monkeypatch):
    import httpx

    from camops import automation
    frame = np.zeros((100, 100, 3), np.uint8)
    sent = []

    def ok(url, json=None, timeout=None):
        sent.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(automation.httpx, "post", ok)
    mgr = IncidentManager(tmp_path, FakeLLM(LLMError("down")), webhook_url="https://hooks.example/x")
    mgr._sleep = lambda s: None
    assert mgr.handle(_event(), frame, {}).alert == "sent"
    assert "[" in sent[0]["text"] and sent[0]["incident"]["zone"] == "staff-only"

    def down(url, json=None, timeout=None):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(automation.httpx, "post", down)
    assert mgr.handle(_event(), frame, {}).alert == "failed"
    assert IncidentManager(tmp_path / "quiet", FakeLLM(LLMError("down"))).handle(_event(), frame, {}).alert == ""
    import csv as _csv
    with (tmp_path / "incidents.csv").open() as f:
        assert [r["alert"] for r in _csv.DictReader(f)] == ["sent", "failed"]


def test_loitering_needs_one_continuous_visit():
    staff = Zone("staff", [(0, 0), (50, 0), (50, 50), (0, 50)], "restricted", max_dwell_s=2.0)
    an = Analytics([], [staff], 10, (200, 200))
    events, f = [], 0
    for _visit in range(3):                     # three 1.5 s visits with 3 s outside in between
        for _ in range(15):
            events += an.update(f, [T(1, 20, 20)])
            f += 1
        for _ in range(30):
            events += an.update(f, [T(1, 150, 150)])
            f += 1
    assert events == []                        # 4.5 s inside in total, but never 2 s at once
    for _ in range(25):
        events += an.update(f, [T(1, 20, 20)])
        f += 1
    assert [e.type for e in events] == ["loitering"]


def test_state_for_departed_tracks_is_forgotten():
    an = Analytics([Line("door", (0, 100), (200, 100))], [Zone("z", [(0, 0), (50, 0), (50, 50), (0, 50)])], 10, (200, 200))
    for tid in range(1, 50):                   # 49 people pass, one after another
        for k in range(5):
            an.update(tid * 5 + k, [T(tid, 20, 20 + k)])
    for f in range(250, 1300):                 # then the scene is empty for over a minute
        an.update(f, [])
    assert an._side == {} and an.dwell == {} and an._last_seen == {}
    assert an.counts["door"] == {"in": 0, "out": 0}


def test_stream_incidents_carry_wall_clock_time(tmp_path, monkeypatch):
    from datetime import datetime

    import httpx

    from camops import automation
    frame = np.zeros((100, 100, 3), np.uint8)
    posted = []
    monkeypatch.setattr(automation.httpx, "post",
                        lambda url, json=None, timeout=None: posted.append(json) or httpx.Response(200, request=httpx.Request("POST", url)))
    live = IncidentManager(tmp_path, FakeLLM(LLMError("down")), webhook_url="https://hooks.example/x", live=True)
    inc = live.handle(_event(), frame, {})
    assert datetime.fromisoformat(inc.at).tzinfo is not None
    assert f"at {inc.at}" in posted[0]["text"]
    assert inc.summary.endswith(f"at {inc.at}.") and "into the recording" not in inc.summary
    from_file = IncidentManager(tmp_path / "file", FakeLLM(LLMError("down"))).handle(_event(), frame, {})
    assert from_file.at == "" and from_file.summary.endswith("at 0.5 s into the recording.")


def test_zone_occupancy_keeps_current_and_peak_without_history():
    an = Analytics([], [Zone("z", [(0, 0), (50, 0), (50, 50), (0, 50)])], 10, (200, 200))
    an.update(0, [T(1, 10, 10), T(2, 20, 20), T(3, 30, 30)])
    for f in range(1, 500):
        an.update(f, [T(1, 10, 10)])
    assert an.occupancy == {"z": 1} and an.occupancy_peak == {"z": 3}


@pytest.mark.parametrize("yolo, message", [
    ([0], "yolo: expected an object"),
    ({"model": "x.pt"}, "unknown setting 'model'"),
    ({"weights": ""}, "weights must be"),
    ({"classes": []}, "classes must be a list"),
    ({"classes": ["person"]}, "classes must be a list"),
    ({"conf": 1.5}, "conf must be between 0 and 1"),
])
def test_yolo_block_is_checked(tmp_path, yolo, message):
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(_cfg(tmp_path, {"zones": [ZONE], "yolo": yolo}))


def test_yolo_settings_reach_the_detector(tmp_path, monkeypatch):
    import camops.pipeline as pl

    seen = {}

    class FakeYolo:
        def __init__(self, **kw):
            seen.update(kw)

        def __call__(self, frame):
            return []

    monkeypatch.setattr(pl, "YoloDetector", FakeYolo)
    cfg = _cfg(tmp_path, {"zones": [ZONE], "yolo": {"weights": "y.pt", "classes": [0, 2], "conf": 0.5}})
    render(tmp_path / "data", seconds=1)
    pl.run(tmp_path / "data" / "entrance.mp4", cfg, tmp_path / "out", LLMClient(LLMConfig("offline")),
           "yolo", save_video=False, max_seconds=0.5)
    assert seen == {"weights": "y.pt", "classes": (0, 2), "conf": 0.5}


@pytest.mark.parametrize("reply", ["", "   \n", LLMError("down")])
def test_shift_report_falls_back_when_the_model_gives_nothing(tmp_path, reply):
    stats = {"entered": 15, "exited": 6, "duration_s": 30, "occupancy_peak": {"doorway": 5}}
    report = IncidentManager(tmp_path, FakeLLM(reply)).shift_report(stats)
    assert report.startswith("**Foot traffic:** 15 people in")


@pytest.mark.parametrize("statuses, alert, posts", [
    ([503, 200], "sent", 2),      # busy receiver: retried once
    ([429, 429], "failed", 2),    # still busy: give up after the retry
    ([400], "failed", 1),         # a bad request will not get better: no retry
])
def test_webhook_is_retried_once_on_busy_or_dropped(tmp_path, monkeypatch, statuses, alert, posts):
    import httpx

    from camops import automation
    calls = []

    def post(url, json=None, timeout=None):
        calls.append(url)
        return httpx.Response(statuses[len(calls) - 1], request=httpx.Request("POST", url))

    monkeypatch.setattr(automation.httpx, "post", post)
    mgr = IncidentManager(tmp_path, FakeLLM(LLMError("down")), webhook_url="https://hooks.example/x")
    waits = []
    mgr._sleep = waits.append
    assert mgr.handle(_event(), np.zeros((50, 50, 3), np.uint8), {}).alert == alert
    assert len(calls) == posts and len(waits) == posts - 1


def test_ctrl_c_still_writes_the_run_outputs(tmp_path, monkeypatch):
    import camops.pipeline as pl

    render(tmp_path / "data", seconds=2)
    real = pl.Tracker.update
    calls = {"n": 0}

    def update(self, boxes):
        calls["n"] += 1
        if calls["n"] == 15:
            raise KeyboardInterrupt
        return real(self, boxes)

    monkeypatch.setattr(pl.Tracker, "update", update)
    r = run(tmp_path / "data" / "entrance.mp4", ROOT / "sample_data" / "entrance_config.json", tmp_path / "out",
            LLMClient(LLMConfig("offline")), save_video=False)
    assert r.frames == 14
    for name in ("stats.json", "shift_report.md", "dashboard.html", "heatmap.png"):
        assert (tmp_path / "out" / name).exists()


def test_a_stream_does_not_keep_per_frame_track_history(tmp_path, monkeypatch):
    import camops.pipeline as pl

    frame = np.zeros((480, 640, 3), np.uint8)

    class FiveFrames:
        left = 5

        def __init__(self, src):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return {pl.cv2.CAP_PROP_FPS: 20, pl.cv2.CAP_PROP_FRAME_WIDTH: 640, pl.cv2.CAP_PROP_FRAME_HEIGHT: 480}.get(prop, 0)

        def read(self):
            FiveFrames.left -= 1
            return (True, frame) if FiveFrames.left >= 0 else (False, None)

        def release(self):
            pass

    monkeypatch.setattr(pl.cv2, "VideoCapture", FiveFrames)
    r = run("rtsp://camera.example/stream", ROOT / "sample_data" / "entrance_config.json", tmp_path / "out",
            LLMClient(LLMConfig("offline")), save_video=False, max_seconds=0.25)
    assert r.frames == 5 and r.tracks_per_frame == []


@pytest.mark.parametrize("p1, p2, in_direction, path", [
    ((0, 100), (200, 100), "down", [(50, y) for y in range(80, 121, 4)]),   # drawn left to right
    ((200, 100), (0, 100), "down", [(50, y) for y in range(80, 121, 4)]),   # same line drawn right to left
    ((100, 0), (100, 200), "right", [(x, 50) for x in range(80, 121, 4)]),  # side door, walking right
    ((100, 200), (100, 0), "left", [(x, 50) for x in range(120, 79, -4)]),  # drawn bottom to top, walking left
])
def test_crossings_follow_the_screen_direction_not_the_point_order(p1, p2, in_direction, path):
    an = Analytics([Line("door", p1, p2, in_direction)], [], 20, (200, 200))
    for f, (x, y) in enumerate(path):
        an.update(f, [T(1, x, y)])
    assert an.counts["door"] == {"in": 1, "out": 0}


def test_a_vertical_line_needs_left_or_right(tmp_path):
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match="mostly vertical, so in_direction must be 'left' or 'right'"):
        load_config(_cfg(tmp_path, {"lines": [{"name": "side", "p1": [100, 0], "p2": [100, 200], "in_direction": "down"}]}))
    lines, _, _ = load_config(_cfg(tmp_path, {"lines": [{"name": "side", "p1": [100, 0], "p2": [100, 200]}]}))
    assert lines[0].in_direction == "left"


@pytest.mark.parametrize("polygon", [[[0, 0], [100, 0], [200, 0]], [[10, 10], [10, 10], [10, 10]]])
def test_a_zone_with_no_area_is_refused(tmp_path, polygon):
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match="'flat'.*no area"):
        load_config(_cfg(tmp_path, {"zones": [{"name": "flat", "polygon": polygon}]}))


def test_template_shift_report_on_a_stream_uses_wall_clock_times(tmp_path):
    frame = np.zeros((100, 100, 3), np.uint8)
    stats = {"entered": 3, "exited": 1, "duration_s": 60, "occupancy_peak": {"doorway": 2}}
    live = IncidentManager(tmp_path, FakeLLM(LLMError("down")), live=True)
    inc = live.handle(_event(), frame, {})
    report = live.shift_report(stats)
    assert f"at {inc.at}:" in report and "0.5 s" not in report and "s of the stream" in report
    from_file = IncidentManager(tmp_path / "file", FakeLLM(LLMError("down")))
    from_file.handle(_event(), frame, {})
    assert "at 0.5 s:" in from_file.shift_report(stats) and "s of video" in from_file.shift_report(stats)


@pytest.mark.parametrize("reported, used", [(25.0, 25.0), (29.97, 29.97), (0.0, 20.0), (90000.0, 20.0), (-1.0, 20.0)])
def test_an_impossible_reported_frame_rate_is_replaced(reported, used, capsys):
    from camops.pipeline import usable_fps
    assert usable_fps(reported) == used
    assert ("can't be right" in capsys.readouterr().out) == (used != reported)


def test_a_stream_reporting_its_clock_rate_still_times_dwell_in_seconds(tmp_path, monkeypatch):
    import camops.pipeline as pl
    real = pl.cv2.VideoCapture

    class ClockRateCapture:  # what some RTSP cameras report through OpenCV (wraps, never subclasses, cv2's class)
        def __init__(self, source):
            self._cap = real(source)

        def get(self, prop):
            return 90000.0 if prop == pl.cv2.CAP_PROP_FPS else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(pl.cv2, "VideoCapture", ClockRateCapture)
    render(tmp_path / "data", seconds=2)
    cfg = _cfg(tmp_path, {"zones": [ZONE]})
    r = pl.run(tmp_path / "data" / "entrance.mp4", cfg, tmp_path / "out", LLMClient(LLMConfig("offline")),
               save_video=False)
    assert json.loads((tmp_path / "out" / "stats.json").read_text())["duration_s"] == round(r.frames / 20, 1)


def test_dashboard_shows_wall_clock_times_for_a_stream(tmp_path):
    from camops.dashboard import write_dashboard
    inc = {"id": 1, "severity": "medium", "title": "Lingering", "summary": "s", "recommended_action": "a",
           "time_s": 18.6, "snapshot": "missing.jpg", "written_by": "template", "alert": "", "at": "2026-12-18T09:00:00+00:00"}
    stats = {"camera": "cam", "duration_s": 60, "entered": 1, "exited": 0, "bucket_s": 60, "counts_by_bucket": {},
             "occupancy_peak": {}, "incidents": [inc], "live": True}
    page = write_dashboard(tmp_path, stats, "report").read_text()
    assert "2026-12-18T09:00:00+00:00" in page and "t=18.6 s" not in page and "s of the stream analysed" in page
    stats.update(live=False, incidents=[{**inc, "at": ""}])
    page = write_dashboard(tmp_path, stats, "report").read_text()
    assert "t=18.6 s" in page and "s of video analysed" in page


def test_whole_number_settings_are_checked_before_the_run(tmp_path):
    from camops.detect import MotionDetector
    from camops.pipeline import ConfigError, load_config
    with pytest.raises(ConfigError, match="motion: history must be a whole number, got 1500.5"):
        load_config(_cfg(tmp_path, {"zones": [ZONE], "motion": {"history": 1500.5}}))
    _, _, cfg = load_config(_cfg(tmp_path, {"zones": [ZONE], "motion": {"history": 1500.0, "var_threshold": 20.5}}))
    assert cfg["motion"] == {"history": 1500, "var_threshold": 20.5}
    MotionDetector(**cfg["motion"])  # OpenCV accepts it


def test_a_track_that_stays_all_day_keeps_a_short_trail():
    from camops.track import HISTORY_LEN, Tracker
    tr = Tracker()
    for _ in range(2000):                  # someone standing still in view on a stream
        tracks = tr.update([(100, 100, 20, 40)])
    assert len(tracks) == 1 and len(tracks[0].history) == HISTORY_LEN


def test_failed_webhook_never_prints_the_secret_url(tmp_path, monkeypatch, capsys):
    import httpx

    from camops import automation

    def rejected(url, json=None, timeout=None):
        resp = httpx.Response(403, request=httpx.Request("POST", url))
        raise httpx.HTTPStatusError("Client error '403' for url " + url, request=resp.request, response=resp)

    monkeypatch.setattr(automation.httpx, "post", rejected)
    mgr = IncidentManager(tmp_path, FakeLLM(LLMError("down")),
                          webhook_url="https://hooks.slack.com/services/T000/B000/SECRETPART")
    mgr._sleep = lambda s: None
    assert mgr.handle(_event(), np.zeros((100, 100, 3), np.uint8), {}).alert == "failed"
    out = capsys.readouterr().out
    assert "SECRETPART" not in out and "HTTP 403" in out


def test_stream_password_is_hidden_in_messages():
    from camops.pipeline import redact

    assert redact("rtsp://admin:s3cret@192.168.1.20:554/stream1") == "rtsp://admin:***@192.168.1.20:554/stream1"
    assert redact("http://cam.local/mjpeg") == "http://cam.local/mjpeg"
    assert redact("sample_data/entrance.mp4") == "sample_data/entrance.mp4"


def test_long_runs_merge_chart_buckets_and_keep_the_counts():
    import re

    from camops.dashboard import MAX_BARS, _traffic_svg

    stats = {"bucket_s": 10, "duration_s": 3600,
             "counts_by_bucket": {str(i * 10): {"in": 1, "out": 2} for i in range(360)}}
    svg = _traffic_svg(stats)
    bars = re.findall(r'class="s-in"><title>([^<]+)</title>', svg)
    assert len(bars) <= MAX_BARS
    assert "per 120 seconds" in svg
    assert sum(int(re.search(r": (\d+) in", t).group(1)) for t in bars) == 360
    assert "h-" not in svg  # no bar drawn with a negative width
