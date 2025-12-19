import time

from rlfp.config import CostConfig
from rlfp.tracking.cost import CostTracker


def test_cost_tracker_reports_gpu_hours():
    cfg = CostConfig(gpu_type="A10", gpu_cost_map={"A10": 1.0})
    tracker = CostTracker(cfg, num_gpus=2)
    tracker._start = time.time() - 1800  # simulate 30 minutes
    duration = tracker.stop()
    report = tracker.build_report(duration)
    assert round(report.gpu_hours, 2) == 1.0  # 0.5h * 2 gpus
    assert report.estimated_gpu_cost_usd == 1.0
    assert report.total_estimated_cost_usd == report.estimated_gpu_cost_usd
