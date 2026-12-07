# C 任务 · 交通标志亮度增强实验

## B 的训练与验证核查

B 的训练代码使用 A 的图像预处理和按拍摄轨迹分开的数据划分。训练读取 `train` 图片，每轮在未经调暗的 `val` 上计算准确率和损失。模型保存与提前停止都监控最高的 `val_accuracy`，`val_loss` 用于调低学习率。B 默认保留旋转、平移、缩放、对比度增强和类别权重。

`PartB` 分支包含 `model.py`、`train.py` 和 `README_partB.txt`。`python train.py` 是实际入口，脚本开头的 `train_b_only.py` 示例使用了旧文件名。A 的 `load_splits()` 会读测试集标签并检查测试图片路径。分支版 B 只解码训练和验证图片，其选模符合约定。

本地最新的 `models(1).zip` 和 `curves(1).zip` 含有同一份 `models/base_cnn.keras`，文件的 SHA-256 完全一致。`curves(1).zip` 还包含 B 的训练曲线和逐轮 CSV。最高原亮度验证准确率是 **98.8123%**，出现在第 **18** 轮。checkpoint 的优化器计数为 8,838 步，按每轮 491 步也对应第 18 轮。

A 最新 README 对应 39,209 张官方训练原图。本地用最新版数据实测得到 31,379 张训练图、7,830 张验证图和 12,630 张测试图。A 分支中上传的早期 `splits/val.csv` 有 5,280 行样本。C 使用最新版数据生成的 7,830 张验证图。B 随附材料没有逐图验证清单，C 对 B 和 C 两个 checkpoint 的六次评估使用同一份 `validation_manifest.csv` 对应的图像和标签。

- [A 的数据准备说明](https://github.com/Yannnnni/ait102-low-light-traffic-signs/tree/qijingwen777-patch-1)
- [B 的训练代码](https://github.com/Yannnnni/ait102-low-light-traffic-signs/blob/ccf9c718110810e706f2fa058b4853ee2a839b53/train.py)

## 实验方法

1. 加载 `models(1).zip` 中最新版 B 的 `base_cnn.keras`，在同一份验证图和标签上依次计算 100%、70%、50% 的准确率。亮度系数直接乘在 A 预处理得到的 `[0, 1]` RGB 浮点像素上。
2. 用 B 的工厂函数新建同一个 CNN，从头训练。每张训练图在每轮独立地以 50% 的概率乘以从 0.50 到 0.90 均匀抽取的亮度系数，其余样本保留原亮度。原亮度验证数据直接交给 `fit`。训练默认复用 B 的 20 轮上限、批量 64、Adam 初始学习率 0.001、类别权重和训练增强。保存最佳轮次、早停和调学习率直接复用 B 的回调。
3. 重新读取 C 的最佳 checkpoint，在第 1 步留下的同一个验证数组和标签上，按同样的三个系数计算准确率。差值为 C 准确率减 B 准确率，单位是百分点。100% 反映原亮度上的变化，70% 和 50% 分别反映两个调暗条件下的变化。

50% 的增强概率、0.50–0.90 的随机乘数范围和 C 的随机种子 42 是这次选定的实验参数。如 B 提供自己的 TensorFlow 环境和训练设置，以该环境和设置运行 C。若 B 只训练了 `--limit` 快速检查版，需要先拿到 B 完整训练的 checkpoint。

## 本地运行

把 A 的 `data_utils.py`、`utils.py`、`class_names.json` 与 B 的 `train.py`、`model.py` 放在同一个目录。准备 B 使用的 GTSRB 数据根目录和原始最佳 checkpoint。由于 A 的加载接口会检查测试集文件，数据根目录还需要官方测试图和标签。脚本需要 Python 3.11 或更新版本，以及与 B 兼容的 TensorFlow、NumPy、Matplotlib 和 Pillow。

从 `C_experiment` 目录运行。示例采用 PowerShell，使用本地已从 `models(1).zip` 解出的 checkpoint。若有 B 的验证清单，可以追加 `--b-validation` 和清单路径，核对当前验证集中的路径和标签与 B 是否一致。

```powershell
python code/run_experiment.py --project-dir ../tmp/c-project --data-dir ../tmp/c-project/data_full --baseline ../tmp/c-project/models/base_cnn_latest.keras --output ../C_results_reproduction
```

如果 B 改过默认训练参数，继续传入相同的 `--epochs`、`--batch-size`、`--learning-rate`、`--no-augment` 或 `--no-class-weight`。每次运行选择一个新的输出目录，以便保留上一次的数据和图。

## 最新一轮对比结果

使用最新版 B 和独立从头训练的 C 模型，每档都评估完全相同的 7,830 张验证图片和标签。B 在原亮度答对 7,737 张，复现了 `curves(1).zip` 中第 18 轮记录的 98.8123%。C 在第 18 轮触发早停，前 18 轮中第 12 轮的原亮度验证准确率最高，因此用于对比。

| 亮度 | B 最新模型 | C 增强模型 | C − B（百分点） | C 比 B 多答对 |
| --- | ---: | ---: | ---: | ---: |
| 100% | 98.8123% | 98.6590% | −0.1533 | −12 |
| 70% | 98.4163% | 98.5313% | +0.1149 | +9 |
| 50% | 97.3691% | 98.1098% | +0.7407 | +58 |

这次运行中，增强模型在 100% 亮度下略有下降，在两档调暗条件下均提高，50% 亮度的提升最大。这些结果来自一次训练和指定的验证集。

## 输出

- `baseline_accuracy.json` 在第 1 步写入 B 的三个准确率及正确图片数。
- `accuracy_comparison.csv` 在第 3 步写入两组准确率及三个逐档差值。
- `validation_manifest.csv` 和 `settings.json` 记录验证样本、checkpoint 指纹和训练设置。
- `images/` 保存亮度示例、C 的训练曲线和两模型准确率对比图。
- `models/enhanced_cnn.keras` 和 `logs/training_log.csv` 保存 C 的最佳模型和逐轮训练日志。

使用最新版 B 的运行文件保存在项目根目录的 `C_results_latest_B/`。实验脚本和这份 README 单独放在 `C_experiment/`。
