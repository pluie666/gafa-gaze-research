# V3 实验说明

状态：已实现候选模型，尚无云端训练结果，不保证低于19.5度。

## 已知结果与本次目的

用户云端 V2 结果：无TTA all_3d=21.7396；TTA=22.0400。
这不是官方 GAFA 权重在同一评估器下的重现结果，不能据此宣布优于/等于官方基线。
已查看过测试结果，后续设计应记录为受此结果启发的探索，不应宣称测试集从未用于开发。

## 候选模型

冻结原始 HBNet，输出预测头/身体方向和置信度；新增 BODY_25 姿态分支，
将二维坐标按置信度加权中心和尺度归一化，并将检测置信度用于特征门控。
局部一维卷积和双向 GRU 结合短时与长时信息，以预测头方向为起点输出切平面修正。
修正零初始化、限制在60度以内，并以弱正则抑制过大偏移。
训练采用弦长损失，使小角度误差仍有足够梯度。

这是待验证的组合设计，不是 UAGE 复现，也尚未完成创新性文献核对。
60度上限本身可能限制大幅头眼偏离样本；必须通过验证数据检查。
没有用原始标注 head_pos/body_pos、真实 head_dir/body_dir 或 gaze_dir 作为预测输入。
预处理脚本和首个真实 annotation.pickle 确认 keypoins 为 [N,25,3]，不是旧模块假设的17点。
BODY_25 左右映射采用标准顺序；若另换检测器，必须重新检查映射。

## 验证协议

新分支训练从头开始，仅载入原始 HBNet；不载入已看过这些录像的 V2 时序权重。
验证：library/1028_5、living_room/005；训练：既有训练列表的其他9段录像。
这两段不参与新分支训练，但预训练 HBNet 可能已见过它们，因此是条件于预训练骨干的验证，
不是整个系统完全独立的验证。不要把它称为官方协议或全新场景泛化测试。
验证和测试 interval=7；训练 interval=1；始终7帧。
无姿态对照必须使用相同划分、种子、批量和优化器。
按 val_mae 选模型；不能按测试误差挑种子/轮数或不断调参。
本次改了结构、损失与划分，V2/V3差异不等于姿态模块贡献，必须做 no_pose 对照。
测试输出逐录像结果、样本数和逐帧加权总误差。
V3 front/back按每一帧划分，旧V2按窗口首帧划分，二者分组误差不能直接比较。
all_3d保持逐预测帧加权，但相邻有效窗口仍可能因帧缺失而重叠；不宣称覆盖所有唯一帧。
发表前还需对齐官方代码的窗口、帧覆盖、聚合规则与预训练条件。

## 云端安装更新

将 v3-update.zip 上传到 /root/autodl-tmp，在现有项目目录运行：

```bash
cd /root/autodl-tmp/gazestatenet-refactor
unzip -o /root/autodl-tmp/v3-update.zip
python -m pytest tests/test_pose_residual.py tests/test_temporal_context.py -q
```

不用重新上传数据或权重，也不用重装已成功运行V2的环境。
先运行20个训练batch和5个验证batch的检查：

```bash
python train_v3.py --output output/v3_smoke --smoke --batch_size 8 --num_workers 4
```

该检查只证明流程运行，不能用它的验证结果选择模型。
失败后重跑请换新的output目录，避免覆盖记录。

## 正式配对实验

先无姿态对照，结束后再训练姿态版本；不要同时启动占用GPU：

```bash
mkdir -p logs
nohup python -u train_v3.py --output output/v3_no_pose_s42 --no_pose --seed 42 > logs/v3_no_pose_s42.log 2>&1 &
```

对照结束后：

```bash
nohup python -u train_v3.py --output output/v3_pose_s42 --seed 42 > logs/v3_pose_s42.log 2>&1 &
```

查看日志：

```bash
tail -f logs/v3_pose_s42.log
```

程序最后会输出 Best checkpoint；指标CSV在对应output的metrics目录。
训练支持恢复，例如：

```bash
python train_v3.py --output output/v3_pose_s42 --seed 42 --resume output/v3_pose_s42/checkpoints/last.ckpt
```

恢复时必须保持所有训练参数一致，不要用smoke检查点恢复正式训练。

## 测试

先看验证对照是否有改善，再按预先确定的方案评估测试集。
将下面 CHECKPOINT_PATH 替换成程序输出的最佳文件路径，不要使用 last.ckpt 代替：

```bash
python eval_v3.py --checkpoint "CHECKPOINT_PATH" --output output/v3_pose_s42/test.json
```

单次结果不能证明稳定提升。若验证结果支持继续，使用42、43、44三个种子报告均值和标准差。
本地已跑独立数学/梯度测试；完整GPU数据读取与训练仍需云端smoke检查确认。
