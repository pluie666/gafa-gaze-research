# GAFA Gaze Research

Experimental temporal and pose-aware 3D gaze estimation based on Dynamic 3D Gaze From Afar (Soma Nonaka et al., CVPR 2022). Original copyright and MIT license are preserved in LICENSE.

## Status

- V2 cloud experiment: 21.7396 degrees all-3D MAE without TTA; 22.0400 with horizontal-flip TTA (user-provided logs).
- V3: implemented confidence-aware BODY_25 features and bounded temporal residuals; no trained result yet.
- Below 19.5 degrees is a research target, not an achieved result or guarantee.
- These models are not official UAGE/GazeD reproductions. Publication comparisons require matching evaluation and pretraining protocols.

## Setup

Use the existing working cloud environment (PyTorch 2.3 CUDA 12.1), or install additional dependencies with `pip install -r requirements-cloud.txt`.
Data and pretrained weights are not included in Git. Put GAFA recordings under `data/preprocessed/` and the original checkpoint at `models/weights/gazenet_GAFA.pth`.

```bash
python -m pytest tests/test_pose_residual.py tests/test_temporal_context.py -q
python train_v3.py --output output/v3_smoke --smoke --batch_size 8 --num_workers 4
```

See [V3 experiment guide](V3_GUIDE_CN.md) for the split, ablation, training, resume and evaluation commands. V3 keeps annotated 3D positions out of prediction inputs. Holdout recordings are excluded from the new head's training but may have been seen by the pretrained HBNet.

Legacy modules remain for reference. Use the documented V3 entry points for new experiments; not all legacy paths support Lightning 2.x.
Synthetic tests do not replace cloud end-to-end validation.

## Unified evaluation

See [统一评估说明](UNIFIED_EVAL_CN.md) for a fixed-batch comparison of official GAFA, HBNet head direction, and V3. The pinned upstream snapshot retains its license and forward semantics; both official batch-mean and frame-weighted metrics are reported.
