# 云 GPU 部署与训练

## 推荐配置

- 平台：AutoDL（国内上传和计费更直接）
- GPU：RTX 4090 24GB；预算优先可选 RTX 3090 24GB
- 系统镜像：PyTorch 2.2 或 2.3、Python 3.10、CUDA 12.1
- 数据盘：至少 100GB，建议 150GB
- GPU 数量：1；当前实验没有必要先租多卡

不建议第一次使用 RTX 5090。旧项目依赖较老，5090 对 CUDA 和 PyTorch 版本要求更高，排错成本大于训练收益。

## 本地需要上传的两个文件

1. `gazestatenet-refactor-cloud.zip`（已包含 GAFA 预训练权重）
2. 原项目的 `data/preprocessed/preprocessed.tar.gz`

将它们上传到云服务器的持久化数据盘，例如 `/root/autodl-tmp/`。大文件优先使用平台网盘；也可以复制控制台提供的 SCP 命令。

## 云服务器初始化

```bash
cd /root/autodl-tmp
unzip gazestatenet-refactor-cloud.zip
cd gazestatenet-refactor
bash scripts/cloud_setup.sh "$PWD"
```

放置数据和权重：

```bash
mkdir -p data/preprocessed
tar -xzf /root/autodl-tmp/preprocessed.tar.gz -C data/preprocessed
```

压缩包内部目录可能已经包含 `preprocessed`。解压后运行 `find data/preprocessed -maxdepth 2 -type d | head` 检查；若路径变成 `data/preprocessed/preprocessed/...`，把内层内容上移一级。

## 先做小规模检查

```bash
python -m pytest tests/test_temporal_context.py -q
python train.py --v2 --quick --epoch 1 --batch_size 8 --num_workers 4 \
  --data_root ./data/preprocessed \
  --weights ./models/weights/gazenet_GAFA.pth \
  --checkpoint ./output/smoke
```

这个步骤应确认数据路径正确、GPU 正常工作、损失可以反向传播。通过后再开始正式训练。

## 正式训练

先采用 7 帧、批量 32；如果显存不足，依次降到 24、16：

```bash
tmux new -s gaze
python train.py --v2 --epoch 20 --n_frames 7 --batch_size 32 --num_workers 8 \
  --data_root ./data/preprocessed \
  --weights ./models/weights/gazenet_GAFA.pth \
  --checkpoint ./output/v2_t7_b32 2>&1 | tee logs/v2_t7_b32.log
```

按 `Ctrl+B`，再按 `D` 可退出 tmux 而不中断训练。重新连接后运行 `tmux attach -t gaze`。

查看 GPU：

```bash
nvidia-smi
```

查看训练日志：

```bash
tail -f logs/v2_t7_b32.log
```

## 训练结束与计费

保存最佳 `.ckpt`、完整日志和实验参数。确认文件已下载或仍在持久化数据盘后，在平台控制台关机。AutoDL 从实例进入运行状态开始计费；仅停止训练程序不会停止 GPU 计费。

建议第一次充值 30–50 元，只跑一次小规模检查和一条 20 epoch 基线。拿到单次耗时后再规划多随机种子与消融实验。
