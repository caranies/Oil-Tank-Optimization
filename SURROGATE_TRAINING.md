# 代理模型训练说明

适用范围：`models/small/` 下五个单量代理模型的训练与验收。

---

## 1. 模型与文件

| 项目 | 要求 |
|---|---|
| 结构 | 每类量一个独立网络：`Linear(23→128)` + LayerNorm + SiLU，3 个残差块（块内 256，Dropout 0.1），`LayerNorm + SiLU + Linear(128→1)` |
| 参数 | 203,777 个/模型，五个合计 1,018,885 |
| 输入 / 输出 | 23 维 → 1 维，`gm`、`maxsfp`、`maxbmp`、`trim`、`heel` 各一个模型 |
| 文件 | `models/small/w_<metric>_<tag>.pt`，内含权重、输入 scaler、输出 scaler、结构参数 |
| 加载 | `small_surrogate.SmallSurrogate`（五模型合批前向） |

---

## 2. 数据集

### 2.1 格式

parquet，一行 = 一个经求解器计算的装载状态。

| 列 | 类型 | 说明 |
|---|---|---|
| `oil_fill` | list[10] float | 货舱填充率，0–1 |
| `ballast_fill` | list[13] float | 压载舱填充率，0–1 |
| `gm` | float | 初稳性高度 |
| `maxsfp` | float | 艏部静水弯矩 |
| `maxbmp` | float | 艉部静水弯矩 |
| `trim` | float | 纵倾 |
| `heel` | float | 横倾 |

样例：`greedy/examples/dataset_sample.parquet`（200 行）。

放置位置：

| 文件 | 路径 |
|---|---|
| 主集 | `data/dataset.parquet` |
| 增强集 | `data/dataset_enhanced.parquet` |
| 极端集 | `data/dataset_extreme.parquet` |
| 清洗版 | 同名加 `_clean`（`--clean` 自动切换） |
| `--extra` 数据 | 从 `data_old/` 读取 |

### 2.2 规模

| 层 | 要求 | 交付版实际 |
|---|---|---|
| 均匀主集 | 约 20 万行 | 199,968 |
| 近限增强集 | 3k–5k 行（限值内 20% 的带内） | 3,286 |
| 极端集 | 约 1k 行 | 761 |
| 轨迹样本 | 1k–5k 行（推荐） | — |

### 2.3 覆盖要求

按满油舱个数统计主集：

| 满舱个数 | 0 | 1 | 2 | ≥3 |
|---|---|---|---|---|
| 行数 | 198,019 | 1,972 | 9 | 0 |

真实轨迹后段为 8–9 个满舱、压载接近排空，主集不含该区域。训练集须补齐：

1. 从候选轨迹中采样（优先）；
2. 采样"低压载 + 满货舱"角点；
3. 加密增强集在限值附近的网格。

### 2.4 清洗要求

求解器对部分条件无解，返回值为拒答而非物理量，整行须剔除：

* `maxsfp > 200`（正常上限 90）；
* 或 `maxbmp == 0` 且 `gm < 0`（正常 gm ≥ 1、maxbmp ≥ 0）。

实测极端集中此类占 240/1001 = 24%。同批行对照（maxsfp）：清洗后 MAE 0.073 / p95 0.213，清洗前 0.367 / 1.017。

### 2.5 划分

* 主划分 `train_test_split(test_size=0.2, random_state=42)`，holdout 固定；
* 训练内部再切 15% 用于早停；
* holdout 仅用于验收，不参与选模。

---

## 3. 输入参数要求

### 3.1 维度顺序

| 位置 | 含义 |
|---|---|
| 0–9 | 货舱 No.1–5 左右舱：1P, 1S, 2P, 2S, 3P, 3S, 4P, 4S, 5P, 5S |
| 10–19 | 压载舱 No.1–5 左右舱：同上 P/S 交替 |
| 20 | No.1 W.B.T.(C) |
| 21 | AFT PEAK |
| 22 | FORE PEAK |

与导出方案 CSV 列名一致（`NO.xC.O.T.(P/S)`、`NO.xW.B.T.(P/S)`、`NO.1W.B.T.(C)`、`AFT PEAK`、`FORE PEAK`）。

### 3.2 数值与归一化

* 填充率为 0–1 的比值；若数据源为体积，先除以舱容；
* 输入、输出各自标准化，scaler 随权重存入 `.pt`，训练与推理须使用同一份。

### 3.3 限值（取自 `config_ver1.yaml` 的 `safety` 段）

| 量 | 限值 |
|---|---|
| `gm` | 1.0 – 100.0 |
| `maxsfp` | 0 – 90 |
| `maxbmp` | 0 – 90 |
| `trim` | ±2.0 |
| `heel` | ±2.0 |

近限带：限值内 20%（即 `0.8 × 限值` 之外），带内样本损失加权 4×。

---

## 4. 训练配置

| 项目 | 取值 |
|---|---|
| 损失 | `smooth_l1`（标准化空间，β=1）+ 近限 4× 加权 |
| 优化器 | AdamW，lr 5e-4，weight_decay 1e-3 |
| 调度 | 线性 warmup + 余弦退火至 1% |
| batch | 1024 |
| epochs | 200（上限 400） |
| 早停 | patience 40 |
| 梯度裁剪 | 1.0 |
| 精度 | CUDA autocast |
| 种子 | 每量单种子；交付不取平均 |

### 训练命令

```bash
for m in gm maxsfp maxbmp trim heel; do
  python small_res.py --metric $m --arms small --width 128 --hidden 256 --blocks 3 \
         --epochs 200 --clean \
         --extra dataset_enhanced.parquet:6,dataset_extreme.parquet:8 \
         --save models/small/w_${m}_b4x6c.pt --out out/train_${m}.json
done
```

参数说明：`--arms small` 只训交付结构；`--clean` 切换到 `*_clean.parquet`；`--extra` 填不带 `_clean` 的基名，脚本自动补后缀。

已知限制：近限加权的判定为 `|y| > 0.8 × 限值`，`gm` 的下限侧不会触发加权。

---

## 5. 验收标准

三层全部通过方可交付。

### L1 离线精度（同一份 holdout）

| 量 | MAE ≤ | p95 ≤ | p99 ≤ | \|bias\| ≤ |
|---|---|---|---|---|
| gm | 0.03 | 0.08 | 0.15 | 0.01 |
| maxsfp | 0.10 | 0.30 | 0.60 | 0.02 |
| maxbmp | 0.15 | 0.40 | 0.80 | 0.01 |
| trim | 0.01 | 0.03 | 0.06 | 0.005 |
| heel | 0.03 | 0.08 | 0.15 | 0.005 |

阈值取实测值的 1.3~1.5 倍后向上取整：换数据重训后只要不劣于表内数值即可接收，明显劣化则退回重训。

交付版实测（主集 holdout 39,994 行）：

| 量 | MAE | p95 | p99 | bias |
|---|---|---|---|---|
| gm | 0.0206 | 0.0502 | 0.0957 | −0.0048 |
| maxsfp | 0.0755 | 0.2232 | 0.4296 | −0.0110 |
| maxbmp | 0.1003 | 0.3018 | 0.6094 | −0.0033 |
| trim | 0.0067 | 0.0180 | 0.0388 | −0.0006 |
| heel | 0.0225 | 0.0601 | 0.0930 | +0.0010 |

### L2 判定一致性（边界样本，margin < 15%）

| 指标 | 要求 | 交付版（主集） | 交付版（主+增强+极端） |
|---|---|---|---|
| 安全贴边被判违规 | ≤ 1.5% | 11/1,143 = 0.96% | 11/1,601 = 0.69% |
| 危险贴边被判安全 | ≤ 0.10% | 7/38,851 = 0.02% | 18/43,554 = 0.04% |
| 全量误判 | ≤ 15 | 11 | 11 |
| 全量漏判 | ≤ 25 | 7 | 18 |

复现命令：

```bash
python work/surrogate_eval/eval_small_models.py
# 输出 work/surrogate_eval/eval_main.json、eval__enhanced_extreme.json
```

### L3 端到端（须开孪生）

| 指标 | 要求 | 交付版实测 |
|---|---|---|
| 认证成功率 | 3 个种子里 ≥ 2 个 rank-1 30/30 | 3/3 |
| 单方案孪生调用 | ≤ 60 次 | 47 / 30 / 52 |
| 超预算阶段 | 0（`tank_limit = 4`） | 0 |
| 需修复阶段 | ≤ 4 | 3 / 0 / 2 |
| 单方案耗时 | ≤ 5 分钟 | 116 / 88 / 205 秒 |

判定口径：每阶段结束（含最后一次装载后状态）五个量全部在限内为通过；拒答记 `unknown`，不记为通过，单独计数。

**更换代理模型后，既有方案的认证结果作废，须重跑 L3。**

---

## 6. 交付物

| 文件 | 内容 |
|---|---|
| `models/small/w_<metric>_<tag>.pt` | 五个模型 |
| `out/train_<metric>.json` | 各量训练与验收指标 |
| `work/surrogate_eval/eval_*.json` | L1、L2 验收结果 |
| 原始数据集 | 单独保留，不入库 |
