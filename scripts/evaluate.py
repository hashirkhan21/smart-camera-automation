"""Score the pipeline against the synthetic clip's ground truth.

Measures: line counts vs true counts, tracking quality (MOTA, ID switches, recall, precision with a 25 px
match radius), and whether each scripted situation raised the right alert and how late.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from camops.analytics import Analytics  # noqa: E402
from camops.llm import LLMClient, LLMConfig  # noqa: E402
from camops.pipeline import load_config, run  # noqa: E402
from camops.track import hungarian  # noqa: E402

DATA = ROOT / "sample_data"
gt = json.loads((DATA / "entrance_gt.json").read_text())
lines, zones, _ = load_config(DATA / "entrance_config.json")
fps, W, H = gt["fps"], gt["width"], gt["height"]

# ---------------------------------------------------------------- ground-truth counts and events
line = lines[0]
true_counts = {"in": 0, "out": 0}
tracks_by_id: dict[int, list[tuple[int, float, float]]] = {}
for f, objs in enumerate(gt["frames"]):
    for o in objs:
        if 0 <= o["x"] < W and 0 <= o["y"] < H:
            tracks_by_id.setdefault(o["id"], []).append((f, o["x"], o["y"]))
for pts in tracks_by_id.values():
    ys = [y for _, x, y in pts if line.p1[0] <= x <= line.p2[0]]
    if ys and ys[0] < line.p1[1] <= ys[-1]:
        true_counts["in"] += 1
    elif ys and ys[0] > line.p1[1] >= ys[-1]:
        true_counts["out"] += 1


class _T:  # minimal track stand-in so ground truth can go through the same analytics rules
    def __init__(self, i, x, y):
        self.id, self.center = i, (x, y)


gt_an = Analytics(lines, zones, fps, (H, W))
gt_events = []
for f, objs in enumerate(gt["frames"]):
    gt_events += gt_an.update(f, [_T(o["id"], o["x"], o["y"]) for o in objs if 0 <= o["x"] < W and 0 <= o["y"] < H])

# ---------------------------------------------------------------- run the system
CFG = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "entrance_config.json"
res = run(DATA / "entrance.mp4", CFG, ROOT / "output", LLMClient(LLMConfig("offline")))
pred_events = [json.loads(l) for l in (ROOT / "output" / "events.jsonl").read_text().splitlines()]

# ---------------------------------------------------------------- tracking metrics (CLEAR-MOT style)
R = 25.0
fn = fp = idsw = matches = n_gt = 0
last_match: dict[int, int] = {}
for f, objs in enumerate(gt["frames"]):
    g = [(o["id"], o["x"], o["y"]) for o in objs if 0 <= o["x"] < W and 45 <= o["y"] < H]  # visible floor area
    p = res.tracks_per_frame[f]
    n_gt += len(g)
    if g and p:
        cost = np.array([[np.hypot(gx - px, gy - py) for _, px, py in p] for _, gx, gy in g])
        pairs = [(i, j) for i, j in hungarian(np.where(cost > R, 1e6, cost)) if cost[i, j] <= R]
    else:
        pairs = []
    matches += len(pairs)
    fn += len(g) - len(pairs)
    fp += len(p) - len(pairs)
    for i, j in pairs:
        gid, pid = g[i][0], p[j][0]
        if gid in last_match and last_match[gid] != pid:
            idsw += 1
        last_match[gid] = pid

pc = {"in": sum(c["in"] for c in res.counts.values()), "out": sum(c["out"] for c in res.counts.values())}
print(f"video: {res.frames} frames, processed at {res.fps_processed:.0f} fps (including writing the annotated video)")
print(f"line counts   predicted in/out = {pc['in']}/{pc['out']}   ground truth = {true_counts['in']}/{true_counts['out']}")
print(f"tracking      MOTA {1 - (fn + fp + idsw) / n_gt:.3f}   recall {matches / n_gt:.3f}   "
      f"precision {matches / max(matches + fp, 1):.3f}   ID switches {idsw}   ({n_gt} ground-truth boxes)")
for ge in gt_events:
    hit = next((pe for pe in pred_events if pe["type"] == ge.type and pe["zone"] == ge.zone), None)
    when = f"raised at {hit['time_s']} s ({hit['time_s'] - ge.time_s:+.1f} s vs ground truth)" if hit else "MISSED"
    print(f"alert         {ge.type} in {ge.zone}: expected at {ge.time_s} s, {when}")
extra = [pe for pe in pred_events if not any(pe["type"] == ge.type and pe["zone"] == ge.zone for ge in gt_events)]
print(f"false alerts  {len(extra)}")
