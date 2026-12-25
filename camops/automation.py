"""What happens after the camera sees something: incident write-up, logging, alerting, shift report."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import cv2
import httpx
import numpy as np

from .analytics import Event
from .llm import LLMClient, LLMError

INCIDENT_PROMPT = """You are the operations assistant for a retail store's camera system.
Given one detected event as JSON, return ONLY JSON:
{"title": "max 8 words", "severity": "low" | "medium" | "high",
 "summary": "2 sentences a store manager can act on, using only the facts given",
 "recommended_action": "one concrete next step"}
Do not guess identities, intent, or anything not in the data."""

REPORT_PROMPT = """Write a short end-of-shift report (Markdown, under 150 words) for a store manager from the
camera analytics JSON. Lead with foot traffic, then incidents, then one suggestion grounded in the data
(for example staffing at the busiest minute). Use only the numbers given."""


@dataclass
class Incident:
    id: int
    type: str
    zone: str
    time_s: float
    frame: int
    track_ids: str
    severity: str
    title: str
    summary: str
    recommended_action: str
    snapshot: str
    written_by: str
    alert: str = ""         # "sent", "failed" or "" when no webhook is set
    at: str = ""            # wall-clock time (UTC, ISO 8601) for live streams; "" for video files


def template_incident(e: Event, at: str = "") -> dict:
    """Write-up without a model. `at` is the wall-clock time on a live stream, where "N s into the
    recording" would mean time since the program started."""
    when = f"at {at}" if at else f"at {e.time_s} s into the recording"
    if e.type == "loitering":
        return {
            "title": f"Person lingering in {e.zone}",
            "severity": "medium",
            "summary": (f"Track {e.track_ids[0]} has stayed in the {e.zone} area for {e.details['dwell_s']} s "
                        f"(limit {e.details['limit_s']} s) {when}."),
            "recommended_action": f"Ask a staff member to check the {e.zone} area.",
        }
    if e.type == "crowding":
        return {
            "title": f"Crowd building at {e.zone}",
            "severity": "low",
            "summary": (f"{e.details['people']} people have been in the {e.zone} area for over {e.details['for_s']} s "
                        f"(limit {e.details['limit']}) {when}."),
            "recommended_action": "Open another till or send a greeter to the entrance.",
        }
    return {"title": e.type, "severity": "low", "summary": json.dumps(asdict(e)), "recommended_action": "Review footage."}


def _clean_write_up(reply) -> dict:
    """Keep only non-empty text fields from a model reply; normalise severity spelling."""
    if not isinstance(reply, dict):
        return {}
    out = {k: str(reply[k]).strip() for k in ("title", "summary", "recommended_action")
           if isinstance(reply.get(k), (str, int, float)) and str(reply[k]).strip()}
    if not out:
        return {}
    severity = str(reply.get("severity", "")).strip().lower()
    out["severity"] = severity if severity in ("low", "medium", "high") else "medium"
    return out


class IncidentManager:
    def __init__(self, out_dir: Path, llm: LLMClient, webhook_url: str = "", camera_name: str = "camera-1",
                 live: bool = False):
        self.out = Path(out_dir)
        snaps = self.out / "snapshots"
        snaps.mkdir(parents=True, exist_ok=True)
        for old in snaps.glob("incident_*.jpg"):  # a previous run's pictures would sit beside this run's
            old.unlink()
        self.llm, self.webhook_url, self.camera = llm, webhook_url, camera_name
        self._sleep = time.sleep
        self.live = live  # on a stream "18.6 s into the run" means little; say when it happened
        self.incidents: list[Incident] = []
        # Start the log with just a header, so a quiet run still leaves a readable incidents.csv.
        with (self.out / "incidents.csv").open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=[x.name for x in fields(Incident)]).writeheader()

    def handle(self, e: Event, frame: np.ndarray, boxes: dict[int, tuple[int, int, int, int]]) -> Incident:
        snap = frame.copy()
        for tid in e.track_ids:
            if tid in boxes:
                x, y, w, h = boxes[tid]
                cv2.rectangle(snap, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 0, 255), 3)
        name = f"incident_{len(self.incidents) + 1:03d}_{e.type}.jpg"
        cv2.imwrite(str(self.out / "snapshots" / name), snap)

        at = datetime.now(UTC).isoformat(timespec="seconds") if self.live else ""
        data, by = template_incident(e, at), "template"
        if not self.llm.is_offline:
            try:
                reply = self.llm.complete_json(INCIDENT_PROMPT, json.dumps({"camera": self.camera, **asdict(e)}), 400)
                written = _clean_write_up(reply)
                if written:
                    data, by = {**data, **written}, "llm"  # any field the model left out keeps the template text
                else:
                    print("  ! incident write-up had no usable fields, using template")
            except LLMError as exc:
                print(f"  ! incident write-up fell back to template: {exc}")
        inc = Incident(len(self.incidents) + 1, e.type, e.zone, e.time_s, e.frame, " ".join(map(str, e.track_ids)),
                       data["severity"], data["title"], data["summary"], data["recommended_action"], name, by)
        inc.at = at
        self.incidents.append(inc)
        if self.webhook_url:
            inc.alert = "sent" if self._alert(inc) else "failed"
        self._log(inc)
        print(f"  ! incident #{inc.id} [{inc.severity}] {inc.title} at {inc.time_s}s")
        return inc

    def _log(self, inc: Incident) -> None:
        with (self.out / "incidents.csv").open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=list(asdict(inc))).writerow(asdict(inc))

    def _alert(self, inc: Incident) -> bool:
        """Slack-compatible payload; works with Teams/Discord/Zapier/n8n webhooks that accept JSON.

        Returns False when the post fails; the incident is still logged, and its alert column says so.
        """
        when = f"at {inc.at}" if inc.at else f"t={inc.time_s}s"
        text = f"*[{inc.severity.upper()}] {inc.title}* ({self.camera}, {when})\n{inc.summary}\nNext step: {inc.recommended_action}"
        for attempt in (1, 2):  # one retry, for a dropped connection or a busy receiver
            try:
                httpx.post(self.webhook_url, json={"text": text, "incident": asdict(inc)}, timeout=10).raise_for_status()
                return True
            except httpx.HTTPError as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if attempt == 1 and (status is None or status == 429 or status >= 500):
                    self._sleep(2)
                    continue
                # The webhook URL is a secret (anyone with it can post), so it is never printed.
                reason = f"HTTP {status}" if status else type(exc).__name__
                print(f"  ! webhook failed: {reason}")
                return False
        return False

    def shift_report(self, stats: dict) -> str:
        if not self.llm.is_offline:
            try:
                text = self.llm.complete(REPORT_PROMPT, json.dumps(stats), 500).strip()
                if text:
                    return text
                print("  ! report came back empty, using template")
            except LLMError as exc:
                print(f"  ! report fell back to template: {exc}")
        busiest = max(stats["occupancy_peak"].items(), key=lambda kv: kv[1]) if stats["occupancy_peak"] else ("-", 0)
        lines = [
            f"**Foot traffic:** {stats['entered']} people in, {stats['exited']} out over {stats['duration_s']} s of "
            + ("the stream." if self.live else "video."),
            f"**Busiest area:** {busiest[0]} with up to {busiest[1]} people at once.",
            f"**Incidents:** {len(self.incidents)}"
            + ("".join(f"\n- #{i.id} [{i.severity}] {i.title} at {i.at or f'{i.time_s} s'}: {i.recommended_action}"
                       for i in self.incidents) or " (none)"),
        ]
        return "\n\n".join(lines)
