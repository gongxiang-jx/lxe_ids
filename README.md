# LXE-IDS

本仓库提供论文 **LXE-IDS: Leakage-Controlled Evaluation for Explainable and
Calibrated IoT/IIoT Intrusion Detection** 的实验代码与可复现结果。

LXE-IDS 面向第一阶段二分类 IoT/IIoT 入侵检测，重点约束数据泄漏、训练/验证/测试边界、
混合类型特征冗余、验证集特征预算、概率校准和部署先验偏移。仓库不包含原始数据、训练后模型或论文源文件。

## 数据集角色

| `dataset_key` | 数据集 | 评估角色 |
|---|---|---|
| `main` | TON-IoT | 主要的紧凑检测基准 |
| `aux` | UNSW-NB15 | 保留官方测试集的先验偏移困难场景 |
| `edge` | Edge-IIoTset | 协议字段可分性诊断场景 |

二分类标签统一为：`0` 表示正常流量，`1` 表示攻击流量。

## 仓库结构

```text
src/                         核心数据处理、特征选择、训练、校准和解释代码
scripts/                     主实验与汇总脚本
scripts/revision_experiments/论文补充实验的独立复现脚本
tests/                       单元测试与性质测试
outputs/tables/              论文使用的结构化结果
outputs/figures/             论文使用的图形结果
notebooks/                   EDA 与预处理示例
```

## 环境安装

建议使用 Python 3.12，并在项目根目录执行：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 数据准备

原始文件放置路径：

```text
data/raw/ton_iot/train_test_network.csv
data/raw/UNSW_NB15_training-set.csv
data/raw/UNSW_NB15_testing-set.csv
data/raw/edge/*.csv
```

Edge-IIoTset 仅处理 CSV/表格文件，不处理 PCAP。原始数据和生成的划分均由 `.gitignore` 排除。

依次执行：

```bash
python src/download_data.py

python src/eda.py --dataset main
python src/eda.py --dataset aux
python src/eda.py --dataset edge

python src/preprocess.py --dataset main
python src/preprocess.py --dataset aux
python src/preprocess.py --dataset edge
```

TON-IoT 与 Edge-IIoTset 使用 `train/val_select/val_calib/test = 60/15/10/15`；
UNSW-NB15 保留官方测试文件，仅在官方训练文件内部构造三个训练侧划分。

## 主流程

对每个 `dataset_key` 依次运行：

```bash
python src/feature_selection.py --dataset main
python src/shap_ranking.py --dataset main
python src/topk_selection.py --dataset main
python src/final_model.py --dataset main
python src/calibration.py --dataset main
python src/shap_explanation.py --dataset main
```

将 `main` 替换为 `aux` 或 `edge` 可运行另外两个独立实例。所有预处理器、特征统计、
校准器和候选预算仅使用相应训练侧数据；测试标签只用于最终一次评估。

## 论文补充实验

下列脚本对应论文中的主要诊断和消融：

```bash
# 等预算特征选择与 mRMR 基线
python scripts/day16_equal_budget_fs.py
python scripts/day16_mrmr_baseline.py

# 类型感知冗余的合成压力测试
python scripts/synth_categorical_hypothesis.py

# Top-k、alpha 和 tau 敏感性
python scripts/redraw_figure5_main.py
python scripts/revision_experiments/run_alpha_sensitivity_multibench.py
python scripts/revision_experiments/run_per_metric_tau.py

# 延迟、同协议基线与显著性
python scripts/revision_experiments/run_latency_profile.py
python scripts/revision_experiments/run_leakage_aware_baseline_kasongo.py
python scripts/revision_experiments/run_leakage_aware_baseline_disha.py
python scripts/revision_experiments/run_round2_significance.py

# 校准、阈值和协议字段诊断
python scripts/run_shift_calibration_round3.py --dataset unsw
python scripts/revision_experiments/run_threshold_val_select.py
python scripts/revision_experiments/run_shortcut_feature_diagnostics.py
```

部分脚本需要先完成主流程并生成 `data/splits/` 与 `outputs/models/`。随机种子、单线程推理和输出路径均在代码中显式记录。

## 测试

```bash
python -m pytest -q
```

测试覆盖数据发现、字段规范化、禁用字段审计、仅训练集拟合、分层划分、类型感知冗余、
Top-k 选择、最终模型、概率校准和 SHAP 输出。

## 数据与泄漏控制

- 标签、攻击类别、记录标识符以及数据集特定的泄漏字段不会进入模型输入。
- 缺失值填充器、类别编码器和类型注册表只在训练划分上拟合。
- `val_select` 仅用于特征预算和阈值选择；`val_calib` 仅用于校准器选择。
- UNSW-NB15 官方测试标签不参与校准器拟合或 EM/MLLS 目标先验估计。
- Edge-IIoTset 的 MQTT 字段结果应与 no-MQTT 压力测试共同解读。

## 代码可用性

公开仓库：<https://github.com/gongxiang-jx/lxe_ids>
