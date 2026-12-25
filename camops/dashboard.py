"""A single self-contained HTML dashboard (images inlined) for a run: KPIs, traffic chart, heatmap, incidents."""
from __future__ import annotations

import base64
import html
from pathlib import Path


def _img(path: Path) -> str:
    """Inline an image; a missing file gives an empty src instead of failing the whole dashboard."""
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return "data:image/" + path.suffix.lstrip(".").replace("jpg", "jpeg") + ";base64," + base64.b64encode(data).decode()


def _alert_note(alert: str) -> str:
    return {"sent": " &middot; alert sent", "failed": ' &middot; <strong class="fail">alert failed</strong>'}.get(alert, "")


MAX_BARS = 30


def _traffic_svg(stats: dict) -> str:
    b, dur = stats["bucket_s"], stats["duration_s"]
    starts = list(range(0, int(dur) + (0 if dur % b == 0 else 1), b)) or [0]  # an empty run still gets an axis
    data = [stats["counts_by_bucket"].get(str(s), {"in": 0, "out": 0}) for s in starts]
    if len(starts) > MAX_BARS:
        # an hour of 10 s buckets is 360 groups, too thin to draw: merge neighbours into wider buckets
        f = -(-len(starts) // MAX_BARS)
        data = [{k: sum(d[k] for d in data[i:i + f]) for k in ("in", "out")} for i in range(0, len(data), f)]
        starts, b = starts[::f], b * f
    vmax = max([max(d["in"], d["out"]) for d in data] + [1])
    W, H, L, B, T = 560, 220, 32, 28, 12
    pw, ph = W - L - 8, H - B - T
    gw = pw / len(starts)
    bw = max(1.0, min(14, (gw - 8) / 2))
    label_every = -(-len(starts) * 40 // pw)  # about one axis label per 40 px, so they don't overlap
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="People in and out per {b} seconds">']
    for k in range(0, vmax + 1, max(1, vmax // 4)):
        y = T + ph - k / vmax * ph
        parts.append(f'<line x1="{L}" x2="{W - 8}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{k}</text>')
    for i, (s, d) in enumerate(zip(starts, data)):
        x0 = L + i * gw + (gw - 2 * bw - 2) / 2
        for j, key in enumerate(("in", "out")):
            v = d[key]
            hgt = v / vmax * ph
            x = x0 + j * (bw + 2)
            y = T + ph - hgt
            label = f"{s}-{s + b} s: {v} {key}"
            if v and bw >= 8 and hgt >= 4:
                parts.append(f'<path d="M{x:.1f},{T + ph} V{y + 4:.1f} q0,-4 4,-4 h{bw - 8:.1f} q4,0 4,4 V{T + ph} Z" '
                             f'class="s-{key}"><title>{label}</title></path>')
            elif v:  # too thin or short for rounded corners
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{hgt:.1f}" '
                             f'class="s-{key}"><title>{label}</title></rect>')
            parts.append(f'<rect x="{x - 1:.1f}" y="{T}" width="{bw + 2:.1f}" height="{ph}" fill="transparent"><title>{label}</title></rect>')
        if i % label_every == 0:
            parts.append(f'<text x="{L + i * gw + gw / 2:.1f}" y="{H - 8}" class="tick" text-anchor="middle">{s}s</text>')
    parts.append(f'<line x1="{L}" x2="{W - 8}" y1="{T + ph}" y2="{T + ph}" class="axis"/></svg>')
    return "".join(parts)


def _when(incident: dict) -> str:
    """Time of day on a live stream (seconds since the program started would mean little), else t=N s."""
    return html.escape(incident["at"]) if incident.get("at") else f't={incident["time_s"]} s'


def write_dashboard(out: Path, stats: dict, report_md: str) -> Path:
    peak_zone, peak = max(stats["occupancy_peak"].items(), key=lambda kv: kv[1]) if stats["occupancy_peak"] else ("-", 0)
    rows = "".join(
        f'<div class="inc"><img src="{_img(out / "snapshots" / i["snapshot"])}" alt="snapshot of incident {i["id"]}">'
        f'<div><div class="sev {i["severity"]}">{i["severity"].upper()}</div><h3>#{i["id"]} {html.escape(i["title"])}</h3>'
        f'<p>{html.escape(i["summary"])}</p><p class="muted">Next step: {html.escape(i["recommended_action"])} '
        f'&middot; {_when(i)} &middot; written by {i["written_by"]}{_alert_note(i.get("alert", ""))}</p></div></div>'
        for i in stats["incidents"]
    ) or "<p class='muted'>No incidents.</p>"
    table = "".join(f"<tr><td>{s}s</td><td>{v['in']}</td><td>{v['out']}</td></tr>" for s, v in stats["counts_by_bucket"].items())
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(stats['camera'])} dashboard</title>
<style>
.viz-root{{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e6e6e6;
--s-in:#257de0;--s-out:#f47230;--warn:#c26a00;--crit:#c62828;--ok:#2e7d32}}
@media (prefers-color-scheme:dark){{.viz-root{{color-scheme:dark;--surface-0:#111;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;--s-in:#338ced;--s-out:#e76624}}}}
body{{margin:0;font:14px/1.45 system-ui,sans-serif}} .viz-root{{background:var(--surface-0);color:var(--text-primary);min-height:100vh;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 12px}} h3{{font-size:14px;margin:4px 0}}
.muted{{color:var(--text-secondary)}} .grid4{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}}
.card{{background:var(--surface-1);border-radius:10px;padding:16px;box-shadow:0 1px 2px #0001}}
.kpi .v{{font-size:28px;font-weight:600}} .two{{display:grid;grid-template-columns:3fr 2fr;gap:12px}}
svg{{width:100%;height:auto}} .grid{{stroke:var(--grid);stroke-width:1}} .axis{{stroke:var(--text-secondary);stroke-width:1}}
.tick{{fill:var(--text-secondary);font-size:11px}} .s-in{{fill:var(--s-in)}} .s-out{{fill:var(--s-out)}}
.legend span{{display:inline-flex;align-items:center;gap:6px;margin-right:14px}} .legend i{{width:10px;height:10px;border-radius:2px;display:inline-block}}
.inc{{display:grid;grid-template-columns:200px 1fr;gap:14px;margin-bottom:12px}} .inc img{{width:200px;border-radius:6px}}
.sev{{display:inline-block;font-size:11px;font-weight:700;padding:1px 6px;border-radius:4px;color:#fff}}
.fail{{color:var(--crit)}} .sev.low{{background:var(--ok)}} .sev.medium{{background:var(--warn)}} .sev.high{{background:var(--crit)}}
img.heat{{width:100%;border-radius:6px}} table{{border-collapse:collapse;width:100%}} td,th{{padding:2px 8px;text-align:right;border-bottom:1px solid var(--grid)}}
pre{{white-space:pre-wrap;font:inherit}}
</style></head><body><div class="viz-root">
<h1>{html.escape(stats['camera'])}</h1><div class="muted">{stats['duration_s']} s of {"the stream" if stats.get("live") else "video"} analysed</div>
<div class="grid4">
<div class="card kpi"><div class="muted">People in</div><div class="v">{stats['entered']}</div></div>
<div class="card kpi"><div class="muted">People out</div><div class="v">{stats['exited']}</div></div>
<div class="card kpi"><div class="muted">Peak in one area</div><div class="v">{peak}</div><div class="muted">{html.escape(peak_zone)}</div></div>
<div class="card kpi"><div class="muted">Incidents</div><div class="v">{len(stats['incidents'])}</div></div>
</div>
<div class="two">
<div class="card"><h2>Traffic per {stats['bucket_s']} seconds</h2>
<div class="legend muted"><span><i style="background:var(--s-in)"></i>In</span><span><i style="background:var(--s-out)"></i>Out</span></div>
{_traffic_svg(stats)}
<details><summary class="muted">Table view</summary><table><tr><th>From</th><th>In</th><th>Out</th></tr>{table}</table></details></div>
<div class="card"><h2>Where people walked</h2><img class="heat" src="{_img(out / 'heatmap.png')}" alt="movement heatmap"></div>
</div>
<div class="card" style="margin-top:12px"><h2>Incidents</h2>{rows}</div>
<div class="card" style="margin-top:12px"><h2>Shift report</h2><pre>{html.escape(report_md)}</pre></div>
</div></body></html>"""
    path = out / "dashboard.html"
    path.write_text(page, encoding="utf-8")
    return path
