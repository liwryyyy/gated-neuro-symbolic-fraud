# Gated Fuzzy-Logic Neuro-Symbolic Fraud Detection

基于真实欧洲信用卡交易数据（ULB / Kaggle Credit Card Fraud Detection，284,807 笔真实交易、492 笔欺诈）的**门控模糊逻辑神经符号反欺诈系统**。模型在 100% 真实数据（无人工过采样）上训练，在前向推理的同时以毫秒级速度输出稳定、可验证的规则解释与反事实风控建议。

---

## 核心特性

1. **100% 真实数据、无泄露评测协议（P0）**
   - 移除 SMOTE 人工合成样本，改用 `FocalLossWithLogits` 直接在真实 0.17% 极度不平衡分布上训练，并在独立验证集上寻优决策阈值。
   - 激活交易时间与金额特征（`LogAmount`、`Hour_sin`、`Hour_cos`），支持**按时间先后切分（Temporal，预测未来 8 小时交易）**与**分层切分（Stratified）**双协议。
2. **门控模糊逻辑神经符号架构 `GatedFuzzyNeuroSymbolicDetector`（P1）**
   - **双向自适应单规则层**：基于训练集统计自动确定特征正负方向（修正 `V4/V11` 正向信号），同时学习每条规则的阈值与陡度。
   - **归一化几何平均组合规则层（Soft-AND）**：自动发现 6 条多条件并发高危组合规则，并通过可学习权重与单规则融合（训练后自动收敛至约 17% 补充权重）。
   - **动态门控融合与防失衡约束**：按每笔交易动态计算符号分支占比 $\alpha(x)$，辅以符号分支监督与权重熵正则，避免规则权重坍塌或被神经网络绕过。
3. **多基线公平对比、模块消融与深度忠实度检验（P2 / Ablation / P3）**
   - 同口径对比 Logistic Regression、Baseline MLP、Random Forest、HistGradientBoosting 及内部单分支/模块消融；
   - 通过**规则屏蔽测试**与**端到端输入特征反事实干预**量化证明规则解释的真实忠实度，并自动生成中文风控审核报告。

---

## 核心实验结果（最终定稿模型）

### 1. Temporal 未来测试集（按时间先后切分，75 笔未来真实欺诈）

| 模型 / 消融分支 | PR-AUC | ROC-AUC | F1 (Val-Opt) | Precision | Recall | Recall@FPR≤0.1% | 在线单笔解释延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression | 0.7373 | 0.9839 | 0.7812 | 0.9434 | 0.6667 | 0.8000 | — |
| Baseline MLP (FocalLoss) | 0.8070 | 0.9717 | 0.7805 | 1.0000 | 0.6400 | 0.8133 | 238.41 ms (KernelSHAP) |
| RandomForest | 0.8112 | 0.9747 | 0.7917 | 0.8261 | 0.7600 | 0.8000 | 52.30 ms (TreeSHAP) |
| HistGradientBoosting | 0.7867 | 0.9767 | 0.7752 | 0.9259 | 0.6667 | 0.8000 | 2.94 ms (TreeSHAP) |
| └ *NS Symbolic-Only（纯规则）* | 0.7730 | 0.9623 | 0.7463 | 0.8475 | 0.6667 | 0.8000 | < 0.50 ms |
| └ *NS Neural-Only（纯神经）* | 0.6283 | 0.9680 | 0.6406 | 0.7736 | 0.5467 | 0.6667 | — |
| **GatedFuzzyNS (Ours)** | **0.8062** | **0.9817** | **0.8092** | **0.9464** | **0.7067** | **0.8267** | **1.69 ms（内生确定性）** |

- **Stratified 分层测试集**：`GatedFuzzyNS` 取得全部模型第 1 的 **ROC-AUC = `0.9854`** 与 **Precision = `0.9059`**，**F1 = `0.8415`**，**PR-AUC = `0.8602`**。
- **解释稳定性**：同一笔真实欺诈交易重复解释 10 次，模型输出标准差严格为 **`0.000000`**（KernelSHAP 最大标准差 `0.0566`）。
- **解释忠实度（P3）**：屏蔽触发规则后完整模型概率平均下降 **`0.3083`**；将规则指出的关键特征恢复至正常均值后概率平均下降 **`0.5952`**（随机特征的 **6.1 倍**），仅恢复前 1 / 3 条特征即可使 **70% / 100%（53/53）** 的欺诈拦截翻转。

---

## 目录结构

```text
gated-neuro-symbolic-fraud/
├── src/
│   ├── config.py                  # 路径、随机种子与全局超参
│   ├── data.py                    # 真实数据加载、无泄露特征工程与双切分协议
│   ├── losses.py                  # FocalLoss / WeightedBCE 原生不平衡损失
│   ├── metrics.py                 # PR-AUC / ROC-AUC / Recall@FPR / 阈值寻优
│   ├── trainer.py                 # 统一训练与验证集 PR-AUC 早停
│   ├── models/
│   │   ├── baseline_nn.py         # 黑盒 MLP 基线
│   │   └── neuro_symbolic.py      # 核心模型 GatedFuzzyNeuroSymbolicDetector
│   ├── run_p0.py                  # P0: 数据与损失验证
│   ├── run_p1.py                  # P1: 最终神经符号模型训练与诊断图
│   ├── run_p2_benchmark.py        # P2: 多基线公平对比、延迟与重复稳定性测试
│   ├── run_ablation.py            # 内部模块消融实验（组合规则 / 门控 / 正则）
│   └── run_p3_xai.py              # P3: 双维度忠实度检验与反事实中文报告
├── outputs/improved/              # 已生成的全部图表、JSON 结果、权重与中文审核报告
├── IMPROVEMENT_PLAN.md            # 完整改进方案、迭代记录与全套实验表格
├── requirements.txt
└── README.md
```

---

## 快速复现

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```
2. **下载真实数据集**
   - 从 Kaggle 下载 [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) 的 `creditcard.csv`（遵循 ODbL 协议，本仓库不包含原始数据文件）。
   - 放置于 `work/data/kaggle/creditcard.csv`（或在 `src/config.py` 中修改 `DATA_PATH`）。
3. **按阶段运行实验**
   ```bash
   python -m src.run_p0
   python -m src.run_p1
   python -m src.run_p2_benchmark
   python -m src.run_ablation
   python -m src.run_p3_xai
   ```

详细设计思路、消融发现与完整实验结论请参阅 [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md)。
