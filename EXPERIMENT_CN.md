# 正式实验运行指南（SG3–SG4）

本包新增 6 个脚本，放进 `EuroSAT_Code/scripts/` 即可，不修改已有的 pilot 文件。
协议全部读取 `scripts/project_config.py` 的 `PROTOCOL`，与 proposal 第 4 节一致。

| 文件 | 作用 | 需要 PyTorch |
| --- | --- | --- |
| `protocol_utils.py` | 九个条件、范围分组、增强随机数、协议哈希、按类裁剪统计 | 否 |
| `experiment_common.py` | 设备选择（C1）、按 (seed, epoch, index) 派生增强的 Dataset（C2）、模型加载 | 是 |
| `train.py` | 训练一个 regime × seed，按 clean 验证 macro-F1 保存最佳 checkpoint | 是 |
| `evaluate.py` | 6 个模型 × 9 个条件的逐图预测；测试集保护与重叠审查 | 是 |
| `analyze.py` | 范围内/外汇总、种子差值、配对 bootstrap、热力图、混淆矩阵 | 否 |
| `test_protocol_utils.py` | 无需 PyTorch 的单元测试 | 否 |

额外依赖：`pip install seaborn`（见 `requirements-final.txt`）。

## 0. 先确认设备（C1）

如果是新环境，先准备数据和权重（与 pilot 相同）：`python scripts/prepare_preliminary.py`、`python scripts/download_resnet_weights.py`。

```bash
python -c "import torch; print('MPS', torch.backends.mps.is_available(), 'CUDA', torch.cuda.is_available())"
```

`train.py` 默认按 CUDA → MPS → CPU 选择，也可以用 `--device cpu` 指定。
**6 次训练必须在同一种设备上完成**：`evaluate.py` 会检查这一点，设备不一致时拒绝运行测试集。

## 1. 单元测试（几秒）

```bash
python scripts/test_protocol_utils.py
```

## 2. 冒烟测试（几分钟）：先把整条流程跑通

```bash
python scripts/train.py --regime plain     --seed 507 --epochs 1 --limit-per-class 20 --smoke
python scripts/train.py --regime augmented --seed 507 --epochs 1 --limit-per-class 20 --smoke
python scripts/evaluate.py --split validation --smoke
python scripts/analyze.py  --split validation --smoke
```

冒烟测试的输出写在 `analysis/final/smoke*`、`data/checkpoints/final/smoke/` 下，不会和正式结果混在一起。
最后一行应显示 `seed 507: sample orders identical`，这表示两种训练方式的配对正确。

## 3. 六次正式训练（SG3）

```bash
for seed in 507 508 509; do
  for regime in plain augmented; do
    python scripts/train.py --regime $regime --seed $seed
  done
done
```

- 每次训练记录：每个 epoch 的 loss、clean 验证准确率和 macro-F1、耗时、设备、协议哈希，以及每个 epoch 样本顺序的 SHA256（用来证明配对）。记录写在 `analysis/final/runs/<regime>_seed<seed>.json`，每个 epoch 都会更新，中断后已有进度不会丢。
- 耗时估算：按 pilot 推算，在 CPU 上每次约 1.8 小时，6 次共约 11 小时，适合通宵运行；MPS 通常会快很多。
- 想用多进程加载可以加 `--num-workers 4`。C2 修复后，worker 数不再影响增强结果。

## 4. 验证集评估与分析（随时可跑）

```bash
python scripts/evaluate.py --split validation
python scripts/analyze.py  --split validation
```

## 5. 测试集：协议冻结后只跑一次

```bash
python scripts/evaluate.py --split test --confirm-frozen
python scripts/analyze.py  --split test
```

`evaluate.py` 的保护措施：
- 6 个训练记录必须齐全，checkpoint 的哈希与训练时一致，协议哈希相同，设备相同，每个种子的两种训练方式样本顺序一致。
- 读取测试图像之前，先写入 `analysis/final/test_freeze.json`（保存每个 checkpoint 的 SHA256）。之后若 checkpoint 有任何改动，再跑测试会被拒绝；同一批 checkpoint 中途崩溃后重跑是允许的。
- 下载固定 revision 的测试集，审查它与 train/val 的完全重复（image_id 和解码像素），按预先声明的规则剔除，结果写入 `test_overlap_audit.json`。

## 6. 输出与报告的对应

`analysis/final/<split>/` 下的文件：

| 文件 | 报告中的用途 |
| --- | --- |
| `headline.csv` | 主结果表：两组的 clean、范围内、范围外、八条件均值 ± SD，逐种子差值，bootstrap 95% CI（回答 RQ3） |
| `fig_robustness_curves.png` | RQ1 的性能曲线（灰色带为训练增强范围） |
| `fig_recall_change_heatmap.png`、`recall_change.csv` | RQ2：10 类 × 8 条件的召回变化 |
| `fig_confusion.png` | 预先指定条件（亮度 0.5、饱和度 0）下的混淆矩阵 |
| `metrics_by_condition.csv`、`per_class_recall.csv`、`group_by_seed.csv` | 附表与正文中的具体数字 |
| `results_summary.json` | 汇总以上内容，并记录配对检查结果 |
| `../clipping_<split>.csv` | 按类别统计的新增裁剪比例 |

图按 IEEE 双栏宽度（7.16 in）、300 dpi 生成，可以直接放进报告。

## 已验证与未验证

以下检查于 2026-11-23 在云端 Linux CPU 上完成（PyTorch 2.15.0+cpu），记录见交接包中的 `verification/cloud_verification.json`：
- 数据审查与 proposal 完全一致（16,200/5,400，无重复）；权重 SHA256 一致；RGB 基线复现到 71.63%（proposal 为 71.54%，差异来自库版本）。
- 单元测试 5/5 通过；冒烟测试（训练 → 评估 → 分析）全流程通过；同一种子的两种训练方式样本顺序一致。
- 同一配置重跑，checkpoint 逐位相同；`--num-workers 0` 和 `2` 得到逐位相同的 checkpoint（C2 修复已验证）。
- 测试集保护生效：未加 `--confirm-frozen`、或 6 次训练不齐时拒绝运行，且没有下载测试图像。
- 配对小规模运行（种子 507，每类 100 张，2 个 epoch）已跑通。这只用于检查代码，不能作为研究结论。

本机补充验证（2026-11-23）：PyTorch 2.15.0 在 Codex 沙盒内 MPS=False，获准在沙盒外运行时 MPS=True。每类 20 张、单种子、各一轮的 MPS 冒烟流程通过，两组样本顺序一致。相同 MPS plain 命令重复两次，checkpoint SHA256 一致；仅支持本次配置的逐位复现，不能推广到全部 MPS 工作负载。命令、哈希与实际耗时见 `verification/local_verification.json`，原始日志见 `verification/local_smoke.log`。正式六模型训练及测试尚未执行。
