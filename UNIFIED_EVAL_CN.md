# 统一评估：不需要重新训练

## 目的与固定条件

一次依次评估官方完整GAFA模型、其HBNet预测头方向、已有V3检查点。
使用官方加载器，将6个目录拼接后按相机名排序，7帧、步长7、批量32、不打乱、不TTA。
002和003均保留。原始预处理包MD5已确认与官方85b64a64c7f8c367bf0d3cffbaf3d693一致。

官方源码固定为c999927e19282e873379bd80656dc01fdee52055，放在vendor/gafa_official。
仅改变导入模块前缀，计算保持原样，SOURCE.json记录原始文件SHA-256，LICENSE保留。
不使用本项目旧版GazeNet类代替官方模型。
原始模型LSTM的batch语义也保留，不能为了修正它直接改变预训练模型的前向计算。

## 本次输出的两种指标

- official_batch_mean_window_front：各批次MAE等权平均；正背面由窗口首帧确定。对应官方源代码的计算方式。
- frame_weighted_per_frame_front：预测帧按数量加权，正背面逐帧判定。

两者使用同一批预测、同一目标、同一精度；均不额外归一化目标。
这与以前eval_v3.py归一化目标和FP32的设置不同，因此不应强求复算值与21.1451完全一致。
官方代码对空组/无效2D批次做nanmean；本脚本输出跳过数量。非有限3D预测会直接报错而不是静默忽略。
每录像只输出逐帧加权结果，避免将跨录像边界的批次错误重新平均。

## 运行

在GitHub推送完成后，在AutoDL运行：

```bash
cd /root/autodl-tmp/gafa-gaze-research
git pull --ff-only
python -m pytest tests/test_unified_metrics.py tests/test_official_snapshot.py -q
```

先做2批次检查，输出明确标记为不完整，不作为研究结果：

```bash
python -u eval_unified.py --v3_checkpoint "output/v3_no_pose_s42/checkpoints/epoch=00-val_mae=8.3129.ckpt" --max_batches 2 --output output/unified_smoke.json
```

检查成功后，完整运行（无需训练）：

```bash
python -u eval_unified.py --v3_checkpoint "output/v3_no_pose_s42/checkpoints/epoch=00-val_mae=8.3129.ckpt" --output output/unified_no_pose.json
```

也可后台运行：

```bash
mkdir -p logs
nohup python -u eval_unified.py --v3_checkpoint "output/v3_no_pose_s42/checkpoints/epoch=00-val_mae=8.3129.ckpt" --output output/unified_no_pose.json > logs/unified_no_pose.log 2>&1 &
```

不要同时运行前台和后台版本。选择一种即可。
输出文件存在会拒绝覆盖，重跑时更换output名称。
默认CUDA混合精度；如需精度对照可用--precision 32，但不得只选择更低的结果报告。

## 如何解读

先查看complete必须为true。metrics包含official_gafa、hbnet_head、v3。
先检查官方完整模型与README参考值21.688675的差距；现代PyTorch/CUDA可能引入数值差异，
来源一致不等于已复现论文数值。若差距明显，先诊断环境/权重/数据而不是继续训练。
其次比较同一聚合下V3与official_gafa及hbnet_head的误差。
HBNet头方向只是诊断，不能代替官方完整GAFA基线。
报告还保存权重指纹、骨干权重是否一致、数据顺序、各annotation指纹、样本数和运行精度。
无需修改服务器数据、旧检查点或环境。
