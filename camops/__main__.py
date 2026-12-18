"""CLI: python -m camops VIDEO --config CONFIG --out OUTPUT_DIR"""
from __future__ import annotations

import argparse
import os

from .llm import LLMClient
from .pipeline import ConfigError, load_config, run


def main() -> None:
    p = argparse.ArgumentParser(description="Video analytics with automated incident handling.")
    p.add_argument("video", help="video file (or an RTSP/HTTP stream URL OpenCV can open)")
    p.add_argument("--config", required=True, help="JSON with counting lines and zones")
    p.add_argument("--out", default="output")
    p.add_argument("--detector", default="motion", choices=["motion", "yolo"])
    p.add_argument("--webhook", default=os.getenv("CAMOPS_WEBHOOK_URL", ""), help="Slack/Teams/Zapier/n8n webhook for incidents")
    p.add_argument("--max-seconds", type=float, help="stop after this many seconds of video (useful for streams)")
    p.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    a = p.parse_args()
    try:
        load_config(a.config)
    except ConfigError as exc:
        p.error(str(exc))

    llm = LLMClient()
    print(f"camops: detector={a.detector} llm={llm.config.provider}")
    r = run(a.video, a.config, a.out, llm, a.detector, a.webhook, not a.no_video, a.max_seconds)
    print(f"\n{r.frames} frames in {r.seconds:.1f}s ({r.fps_processed:.0f} fps) | counts {r.counts} | incidents {r.incidents}")
    for name, path in r.outputs.items():
        print(f"  {name:<16} {path}")


if __name__ == "__main__":
    main()
