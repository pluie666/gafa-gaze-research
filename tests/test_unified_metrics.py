import math
import pytest
import torch
from evaluation.metrics import DualMetrics


def test_tail_batch_has_different_weight():
    metric = DualMetrics()
    target = torch.tensor([[[1., 0., 0.]]]).expand(32, 7, 3)
    metric.update(target.clone(), target)
    metric.update(torch.tensor([[[0., 1., 0.]]]).expand(1, 7, 3), target[:1])
    result = metric.report()
    assert result['official_batch_mean_window_front']['all_3d'] == pytest.approx(45)
    assert result['frame_weighted_per_frame_front']['all_3d'] == pytest.approx(90/33)
    assert result['frame_counts']['all_3d'] == 33 * 7


def test_front_is_window_first_for_official_but_per_frame_for_weighted():
    target = torch.tensor([[[0.6, 0., -0.8], [0.6, 0., 0.8]]])
    prediction = target.clone()
    prediction[:, 1] *= -1
    metric = DualMetrics()
    metric.update(prediction, target)
    report = metric.report()
    assert report['official_batch_mean_window_front']['front_3d'] == pytest.approx(90)
    assert report['official_batch_mean_window_front']['back_3d'] is None
    assert report['frame_weighted_per_frame_front']['front_3d'] == pytest.approx(0)
    assert report['frame_weighted_per_frame_front']['back_3d'] == pytest.approx(180)


def test_official_formula_and_empty_groups():
    torch.manual_seed(42)
    pred = torch.nn.functional.normalize(torch.randn(3, 7, 3), dim=-1)
    target = torch.nn.functional.normalize(torch.randn(3, 7, 3), dim=-1)
    expected = torch.rad2deg(torch.acos((pred.reshape(-1, 3)*target.reshape(-1, 3)).sum(1).clamp(-1,1)).mean()).item()
    metric = DualMetrics()
    metric.update(pred, target)
    assert metric.report()['official_batch_mean_window_front']['all_3d'] == expected
    with pytest.raises(ValueError, match='Non-finite'):
        metric.update(torch.full_like(pred, float('nan')), target)


def test_undefined_2d_is_reported_not_hidden():
    metric = DualMetrics()
    vertical = torch.tensor([[[0., 0., 1.]]])
    metric.update(vertical, vertical)
    result = metric.report()
    assert result['official_invalid_nonempty_batches']['all_2d'] == 1
    assert result['official_batch_mean_window_front']['all_3d'] == 0
    assert result['official_batch_mean_window_front']['all_2d'] is None
