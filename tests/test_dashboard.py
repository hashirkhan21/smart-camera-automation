from camops.dashboard import _traffic_svg


def test_traffic_chart_handles_a_run_with_no_frames():
    svg = _traffic_svg({"bucket_s": 5, "duration_s": 0, "counts_by_bucket": {}})
    assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_traffic_chart_draws_one_group_per_bucket():
    svg = _traffic_svg({"bucket_s": 5, "duration_s": 12.0,
                        "counts_by_bucket": {"0": {"in": 2, "out": 0}, "10": {"in": 0, "out": 1}}})
    assert [f">{s}s</text>" in svg for s in (0, 5, 10)] == [True, True, True]
    assert "0-5 s: 2 in" in svg and "10-15 s: 1 out" in svg
