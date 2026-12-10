EuroSAT 项目：代码、预实验和正式流程

当前已完成数据审查、RGB 基线、两轮 ResNet-18 pilot，以及本机 MPS 冒烟流程；正式六模型实验尚未执行。
新增正式训练、评估、分析脚本来自交接包；本机冒烟验证记录见 verification/local_verification.json。
云端记录保留在 verification/cloud_verification.json，属于交接材料，不代替本机测试。

依赖安装
python -m pip install -r requirements-final.txt
requirements-final.txt 包含 pilot 依赖，并增加 seaborn。

预实验
python scripts/prepare_preliminary.py
python scripts/download_resnet_weights.py
python scripts/resnet_pilot.py --epochs 2 --train-per-class 200 --val-per-class 100 --batch-size 32 --threads 4 --regime full
python scripts/plot_revised_pilot.py
python scripts/validate_revision.py

正式流程（运行参数、保护措施及完整说明见 EXPERIMENT_CN.md）
python scripts/test_protocol_utils.py

冒烟：只用 train/validation 的每类 20 张，一轮、种子 507。
python scripts/train.py --regime plain --seed 507 --epochs 1 --limit-per-class 20 --smoke --threads 4
python scripts/train.py --regime augmented --seed 507 --epochs 1 --limit-per-class 20 --smoke --threads 4
python scripts/evaluate.py --split validation --smoke
python scripts/analyze.py --split validation --smoke
冒烟输出位于 analysis/final/smoke* 和 data/checkpoints/final/smoke/，不作为研究结论。

以下正式命令仅供 proposal 提交后使用，本轮不执行（任务 C）：
对 seed=507、508、509 和 regime=plain、augmented 各运行一次：
python scripts/train.py --regime <regime> --seed <seed> --device <同一种设备>
python scripts/evaluate.py --split validation
python scripts/analyze.py --split validation
六次正式训练完成、协议冻结后才能运行：
python scripts/evaluate.py --split test --confirm-frozen
python scripts/analyze.py --split test

设备与确定性
初次沙盒内探测 MPS=False；随后沙盒外张量与完整冒烟测试通过，具体记录如下。原两轮 pilot 的 CPU 结果保持不变。

两份 PDF 共用 scripts/project_config.py 的协议与文献，源为 scripts/build_revised_documents.py。
生成 PDF 需 ReportLab 和该文件指定的字体路径；研究脚本不依赖这些字体。
测试集不应在正式训练与协议冻结之前下载或加载。
更详细的预实验来源和结果路径见 REPRODUCE.txt。

MPS 本机验证（2026-11-23）
同一 /opt/anaconda3/bin/python 在 Codex 沙盒内 MPS=False，在获得许可后于沙盒外 MPS=True，张量运算与冒烟训练成功。无需重装 PyTorch。今后可在 Mac 本机终端中运行 EXPERIMENT_CN.md 的命令；Codex 中 GPU 执行需要沙盒外权限。
单元测试 5/5 通过；200 张训练、200 张验证，种子 507，plain/augmented 各一轮，九条件评价、bootstrap 和制图均跑通，样本顺序一致。
同一 MPS plain 冒烟命令重复两次，checkpoint SHA256 分别为：
9c388d9f565c2e24049f021d3b8bbf33a7adf92753b4c41fa3b8874ce5c7e2a4
9c388d9f565c2e24049f021d3b8bbf33a7adf92753b4c41fa3b8874ce5c7e2a4
本次两次 checkpoint 逐位相同。此结果仅针对这一配置、设备、软件环境及两次运行，不保证所有 MPS 任务均逐位可复现。
完整命令、原始耗时和验证记录见 verification/local_verification.json；输出见 analysis/final/smoke*，已加入 .gitignore。
任务 C 未执行，测试图像未下载或加载。
