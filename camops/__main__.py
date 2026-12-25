"""CLI: python -m camops VIDEO --config CONFIG --out OUTPUT_DIR"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

from .llm import LLMClient, LLMError
from .pipeline import ConfigError, load_config, redact, run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Video analytics with automated incident handling.")
    p.add_argument("video", help="video file (or an RTSP/HTTP stream URL OpenCV can open)")
    p.add_argument("--config", required=True, help="JSON with counting lines and zones")
    p.add_argument("--out", default="output")
    p.add_argument("--detector", default="motion", choices=["motion", "yolo"])
    p.add_argument("--webhook", default=os.getenv("CAMOPS_WEBHOOK_URL", ""), help="Slack/Teams/Zapier/n8n webhook for incidents")
    p.add_argument("--max-seconds", type=float, help="stop after this many seconds of video (useful for streams)")
    p.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    a = p.parse_args(argv)
    try:
        load_config(a.config)
    except ConfigError as exc:
        p.error(str(exc))
    if "://" not in a.video and not Path(a.video).is_file():
        p.error(f"video not found: {a.video}")
    if a.detector == "yolo" and importlib.util.find_spec("ultralytics") is None:
        p.error("--detector yolo needs the optional ultralytics package: pip install ultralytics")
    if a.webhook and not a.webhook.startswith(("https://", "http://")):
        p.error(f"--webhook must be an http(s) URL, got {a.webhook!r}")  # else every alert fails mid-run
    if a.max_seconds is not None and a.max_seconds <= 0:
        p.error("--max-seconds must be positive")
    try:
        llm = LLMClient()
    except LLMError as exc:
        p.error(str(exc))

    print(f"camops: detector={a.detector} llm={llm.config.provider}")
    try:
        r = run(a.video, a.config, a.out, llm, a.detector, a.webhook, not a.no_video, a.max_seconds)
    except FileNotFoundError:
        p.exit(1, f"camops: could not open {redact(a.video)} (check the path or stream URL)\n")
    print(f"\n{r.frames} frames in {r.seconds:.1f}s ({r.fps_processed:.0f} fps) | counts {r.counts} | incidents {r.incidents}")
    failed = sum(i.alert == "failed" for i in r.incident_list)
    if failed:
        print(f"  ! {failed} webhook alert(s) failed; see the alert column in incidents.csv")
    for name, path in r.outputs.items():
        print(f"  {name:<16} {path}")


if __name__ == "__main__":
    main()
