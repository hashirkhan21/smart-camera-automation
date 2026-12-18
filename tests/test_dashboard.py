from camops.dashboard import _traffic_svg, write_dashboard


def test_traffic_chart_handles_a_run_with_no_frames():
    svg = _traffic_svg({"bucket_s": 5, "duration_s": 0, "counts_by_bucket": {}})
    assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_traffic_chart_draws_one_group_per_bucket():
    svg = _traffic_svg({"bucket_s": 5, "duration_s": 12.0,
                        "counts_by_bucket": {"0": {"in": 2, "out": 0}, "10": {"in": 0, "out": 1}}})
    assert [f">{s}s</text>" in svg for s in (0, 5, 10)] == [True, True, True]
    assert "0-5 s: 2 in" in svg and "10-15 s: 1 out" in svg


def test_dashboard_survives_missing_images_and_shows_alert_status(tmp_path):
    incident = {"id": 1, "snapshot": "gone.jpg", "severity": "high", "title": "<b>Visitor</b>", "summary": "s",
                "recommended_action": "a", "time_s": 3.0, "written_by": "template", "alert": "failed"}
    stats = {"camera": "cam", "duration_s": 5.0, "entered": 1, "exited": 0, "bucket_s": 5,
             "counts_by_bucket": {}, "occupancy_peak": {}, "incidents": [incident]}
    page = write_dashboard(tmp_path, stats, "report").read_text()  # no heatmap.png, no snapshot
    assert "alert failed" in page and "&lt;b&gt;Visitor" in page
