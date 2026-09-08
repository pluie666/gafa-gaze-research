import hashlib
import json
from pathlib import Path
import pytest
import torch
from evaluation.metrics import DualMetrics


def test_vendored_sources_only_change_import_prefixes():
    root = Path(__file__).resolve().parents[1] / 'vendor/gafa_official'
    manifest = json.loads((root / 'SOURCE.json').read_text())
    for name, entry in manifest['files'].items():
        source = (root / name).read_bytes().replace(b'\r\n', b'\n')
        source = source.replace(b'from vendor.gafa_official.models.', b'from models.')
        source = source.replace(b'from vendor.gafa_official.dataloader.', b'from dataloader.')
        assert hashlib.sha256(source).hexdigest() == entry['upstream_sha256'], name


def test_batch_metric_matches_actual_official_function():
    pytest.importorskip('pytorch_lightning')
    from vendor.gafa_official.models.utils import compute_mae
    torch.manual_seed(9)
    pred = torch.nn.functional.normalize(torch.randn(32, 7, 3), dim=-1)
    target = torch.nn.functional.normalize(torch.randn(32, 7, 3), dim=-1)
    metric = DualMetrics()
    metric.update(pred, target)
    report = metric.report()['official_batch_mean_window_front']
    front = target[:, 0, 2] <= 0
    for name, mask in [('all', torch.ones(32, dtype=torch.bool)), ('front', front), ('back', ~front)]:
        assert report[name + '_3d'] == compute_mae(pred[mask], target[mask]).item()
        p2 = pred[..., :2] / pred[..., :2].norm(dim=-1, keepdim=True)
        t2 = target[..., :2] / target[..., :2].norm(dim=-1, keepdim=True)
        assert report[name + '_2d'] == compute_mae(p2[mask], t2[mask]).item()
