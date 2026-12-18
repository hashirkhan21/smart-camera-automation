# Smart Camera Automation: video analytics that acts on what it sees

[![tests](https://github.com/hashirkhan21/smart-camera-automation/actions/workflows/tests.yml/badge.svg)](https://github.com/hashirkhan21/smart-camera-automation/actions/workflows/tests.yml)

Turns a fixed camera feed into business signals and automated follow-up. The system detects and tracks
people, counts who goes in and out through a line, watches zones (a staff-only area, a doorway), and when a
rule fires it takes action: saves a snapshot, writes an incident report (with an LLM when configured), logs
it, posts an alert to Slack or any webhook, and produces a dashboard and an end-of-shift report.

Typical uses: retail foot traffic and queue alerts, restricted-area monitoring in warehouses, occupancy
limits for venues, and staff dispatch when a crowd builds.

![Annotated output](docs/demo.gif)

## What it does

- **Detection**: background subtraction (MOG2) with morphology and distance-transform blob splitting, so
  touching people are separated. No model weights needed for fixed overhead cameras. An optional YOLO
  detector (`--detector yolo`, needs `ultralytics`) plugs in for real-world street or store footage; it is
  not exercised by the tests or the numbers below.
- **Multi-object tracking**: a constant-velocity Kalman filter per person, matched to detections with the
  Hungarian algorithm (implemented in the repo), with track confirmation and short-occlusion survival.
- **Analytics**: directional line counting with hysteresis (jitter on the line is not double counted;
  `in_direction` is `down`/`up` for a mostly horizontal line and `left`/`right` for a mostly vertical one),
  zone occupancy, dwell time per person, traffic per time bucket, and a movement heatmap.
- **Rules to events**: "someone has stayed in the restricted zone longer than N seconds" and "at least K
  people in the doorway for T seconds". Each event fires once and re-arms when the situation clears; a
  crowd zone also waits `cooldown_s` (default 60) before alerting again, so a crowd that thins out for a
  moment and comes back does not send a second alert.
  Dwell time counts one continuous visit (more than 1 s outside starts a new one), and state for people
  who left over a minute ago is dropped, so memory stays flat on a stream that runs for days.
- **Automation**: per incident, a snapshot with the person boxed, a short write-up (title, severity,
  summary, next step) from an LLM or a template, a row in `incidents.csv`, and a webhook alert. If the
  webhook is busy or the connection drops, the alert is tried once more two seconds later; if it still fails,
  the run carries on and the row's `alert` column says `failed`.
  On a live stream each incident also gets its wall-clock time (`at`, UTC), which the alert shows.
- **Outputs**: annotated video, heatmap, `events.jsonl`, `stats.json`, `shift_report.md`, and a
  single-file `dashboard.html` (KPIs, traffic chart, heatmap, incident cards).
- **Measured**: an evaluation script scores counting, tracking and alerts against ground truth.

## Architecture

```mermaid
flowchart LR
    V[Video file / RTSP stream] --> D[Detector<br/>MOG2 + blob split, or YOLO]
    D --> T[Tracker<br/>Kalman + Hungarian]
    T --> A[Analytics<br/>line counts, zones, dwell, heatmap]
    A --> R{Rules}
    R -- loitering / crowding --> I[Incident manager]
    I --> S[Snapshot]
    I --> L[LLM write-up<br/>or template]
    L --> C[incidents.csv]
    L --> W[Slack / Teams / n8n webhook]
    A --> O[Dashboard, stats.json,<br/>shift report, annotated video]
```

| Module | Role |
| --- | --- |
| `camops/detect.py` | Motion detector with blob splitting; optional YOLO detector |
| `camops/track.py` | Kalman filter tracks and a Hungarian assignment solver |
| `camops/analytics.py` | Counting lines, zones, dwell, crowding, heatmap, events |
| `camops/automation.py` | Incident write-ups, CSV log, webhook alerts, shift report |
| `camops/dashboard.py` | Self-contained HTML dashboard |
| `camops/pipeline.py` | Runs everything frame by frame and writes the outputs |
| `camops/synth.py` | Renders the synthetic sample clip and its ground truth |

## Run it

```bash
pip install -r requirements-dev.txt
python -m camops.synth                       # (re)creates sample_data/entrance.mp4 + ground truth
python -m camops sample_data/entrance.mp4 --config sample_data/entrance_config.json --out output
python scripts/evaluate.py                    # scores against ground truth
pytest -q
```

Lines and zones live in a JSON config (`sample_data/entrance_config.json`), so the same code works for any
camera: draw the polygons once in pixel coordinates. The config is checked before the video opens: a
missing polygon point, an unknown zone kind, a duplicate name or a misspelt `motion` / `tracker` setting
stops the run with a message naming the entry, and points outside the video frame print a warning (usually a config drawn for another resolution).

To have an LLM write the incident reports and the shift summary, and to send alerts:

```bash
export LLM_PROVIDER=anthropic       # or openai (also Groq, Together, Ollama, vLLM via LLM_BASE_URL)
export LLM_MODEL=<a model your provider offers>
export LLM_API_KEY=...
python -m camops rtsp://camera.local/stream --config my_camera.json --webhook https://hooks.slack.com/services/...
```

For a stream, a dropped connection is reopened up to 5 times in a row (with backoff) before the run ends,
and `--max-seconds 3600` stops after an hour of video so the dashboard and shift report get written.
Stopping with Ctrl+C also writes them, for the frames processed so far.
If the stream reports an impossible frame rate (0, or a clock rate like 90000), timing falls back to 20 fps
with a warning.
Reconnects and the frame-rate fallback are tested with simulated streams, not against a real camera.

## About the sample data

There is no real footage in this repo. `camops/synth.py` renders a 30-second overhead clip of a shop
entrance (640x480, 20 fps): 22 people walking in and out, a group that bunches up in the doorway, and one
person who lingers in a staff-only area. Every person's position is recorded per frame, which is what makes
exact scoring possible. Synthetic scenes are easier than real cameras, so treat the numbers below as a
regression baseline for this code, not as a claim about real-world accuracy.

## Sample output

```
camops: detector=motion llm=offline
  ! incident #1 [medium] Person lingering in staff-only at 15.1s
  ! incident #2 [low] Crowd building at doorway at 18.6s

600 frames in 3.2s (185 fps) | counts {'entrance': {'in': 15, 'out': 6}} | incidents 2
  annotated.mp4    output/annotated.mp4
  heatmap.png      output/heatmap.png
  events.jsonl     output/events.jsonl
  incidents.csv    output/incidents.csv
  stats.json       output/stats.json
  shift_report.md  output/shift_report.md
  dashboard.html   output/dashboard.html
```

`output/incidents.csv` (template write-ups, offline mode):

| id | type | zone | time | severity | title | next step |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | loitering | staff-only | 15.1 s | medium | Person lingering in staff-only | Ask a staff member to check the staff-only area. |
| 2 | crowding | doorway | 18.6 s | low | Crowd building at doorway | Open another till or send a greeter to the entrance. |

| Movement heatmap | Incident snapshot |
| --- | --- |
| ![heatmap](docs/heatmap.png) | ![snapshot](docs/incident_snapshot.jpg) |

## Evaluation

`python scripts/evaluate.py` against the synthetic clip's ground truth (25 px match radius for tracking):

```
video: 600 frames, processed at 161 fps (including writing the annotated video)
line counts   predicted in/out = 15/6   ground truth = 15/6
tracking      MOTA 0.841   recall 0.883   precision 0.965   ID switches 43   (3908 ground-truth boxes)
alert         loitering in staff-only: expected at 15.1 s, raised at 15.1 s (+0.0 s vs ground truth)
alert         crowding in doorway: expected at 18.5 s, raised at 18.6 s (+0.1 s vs ground truth)
false alerts  0
```

Counts and both alerts match ground truth. Most tracking errors come from people standing shoulder to shoulder
in the doorway, where blobs merge and IDs swap; line counts are unaffected because they use each track's side
of the line, not its identity. The motion detector's background history was set on this clip (1500 frames
scored better than 400, which let standing people fade into the background).
Processing speed is measured on a cloud CPU container and varies by machine.

## Tests

GitHub Actions runs the suite on Python 3.11 and 3.13 for every push and pull request (no API keys needed).

`pytest -q` covers the assignment solver, ID persistence through crossing paths and short
occlusion, line-count hysteresis, one-time loitering and crowding events, LLM incident write-ups with
fallback, and an end-to-end run on a freshly rendered clip. It also checks config validation, crowd
cooldowns, per-visit dwell time, webhook success and failure, the dashboard with missing images, and
stream reconnects with a simulated dead stream (not a real camera).
`tests/test_llm_client.py` fakes the HTTP layer to check the LLM client's retry rules: rate limits,
5xx errors and timeouts are retried, a bad key fails at once.


## Extending

- Vehicles or other classes: use `--detector yolo` and add a `"yolo"` block to the camera config, for example
  `"yolo": {"weights": "yolov8n.pt", "classes": [0, 2], "conf": 0.35}` (COCO class 0 is a person, 2 a car).
  The block is checked when the config loads; the YOLO detector itself is not run in this repo's tests or sample.
- New rules (wrong-way walking, after-hours presence, occupancy limits): add them in `Analytics.update`.
- Live dashboards: push `stats.json` to Google Sheets, Grafana or a FastAPI endpoint.
