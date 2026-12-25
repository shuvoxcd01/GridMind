"""Report for the regression suite, written with ``--regression-report DIR``.

DIR gets report.md (summary table), scores.json (mean score per case, in the
format of baseline.json) and one learning-curve plot per control case. To accept
new scores as the baseline, copy scores.json over baseline.json.
"""

import json
from pathlib import Path

import numpy as np
import pytest

BASELINE_FILE = Path(__file__).with_name("baseline.json")
RESULTS = []


def pytest_addoption(parser):
    parser.addoption(
        "--regression-report", metavar="DIR", help="write a regression report to DIR"
    )


def _report_dir(config):
    # The default covers runs that don't name tests/regression: pytest then
    # loads this file too late to register the option.
    path = config.getoption("--regression-report", None)
    if path is None:
        return None
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def record_case(record_property):
    """Record a case's scores (one per seed) for the report."""

    def record(name, environment, metric, scores, threshold, higher_is_better):
        record_property(
            "case",
            {
                "name": name,
                "environment": environment,
                "metric": metric,
                "scores": scores,
                "threshold": threshold,
                "higher_is_better": higher_is_better,
            },
        )

    return record


@pytest.fixture
def save_learning_curves(request):
    """Plot the smoothed training returns, one line per seed."""
    report_dir = _report_dir(request.config)

    def save(name, environment, curves):
        if report_dir is None:
            return

        from matplotlib.figure import Figure

        figure = Figure(figsize=(7, 4), layout="tight")
        axes = figure.subplots()
        for seed, returns in enumerate(curves):
            window = max(len(returns) // 50, 1)
            smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
            axes.plot(np.arange(len(smoothed)) + window, smoothed, label=f"seed {seed}")
        axes.set(
            title=f"{name} on {environment}",
            xlabel="training episode",
            ylabel="return (smoothed)",
        )
        axes.legend()
        figure.savefig(report_dir / f"{name}.png", dpi=120)

    return save


def pytest_runtest_logreport(report):
    if "regression" not in report.keywords:
        return
    if report.when == "call" or report.failed:
        RESULTS.append(report)


def _row(report, baseline):
    case = dict(report.user_properties).get("case")
    seconds = f"{report.duration:.0f}s"
    if case is None:  # crashed before it could be scored
        name = report.nodeid.split("::")[-1]
        return f"| {name} | | | ❌ {report.outcome}, no score | | | | | {seconds} |"

    score, threshold = float(np.mean(case["scores"])), case["threshold"]
    expected = baseline.get(case["name"])
    status = "✅ pass" if report.passed else "❌ FAIL"
    # Still passing, but over half of the room down to the threshold is gone.
    if report.passed and expected is not None:
        if (expected - score) / (expected - threshold) > 0.5:
            status = "⚠️ pass, below baseline"

    limit = f"{'≥' if case['higher_is_better'] else '≤'} {threshold:g}"
    expected = "new" if expected is None else f"{expected:.4g}"
    seeds = ", ".join(f"{s:.3g}" for s in case["scores"])
    return (
        f"| {case['name']} | {case['metric']} | {case['environment']} "
        f"| {status} | {score:.4g} | {expected} | {limit} | {seeds} | {seconds} |"
    )


def pytest_sessionfinish(session):
    report_dir = _report_dir(session.config)
    if report_dir is None:
        return

    baseline = json.loads(BASELINE_FILE.read_text()) if BASELINE_FILE.exists() else {}
    failed = sum(r.failed for r in RESULTS)
    if not RESULTS:
        headline = "❌ No regression test ran"
    elif failed:
        headline = f"❌ {failed} of {len(RESULTS)} regression tests failed"
    else:
        headline = f"✅ All {len(RESULTS)} regression tests passed"

    lines = [
        f"## {headline}",
        "",
        "| Algorithm | Metric | Environment | Status | Score | Baseline | Limit "
        "| Per seed | Time |",
        "|---|---|---|---|---|---|---|---|---|",
        *(_row(r, baseline) for r in RESULTS),
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cases = [dict(r.user_properties).get("case") for r in RESULTS]
    scores = {c["name"]: round(float(np.mean(c["scores"])), 4) for c in cases if c}
    (report_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
