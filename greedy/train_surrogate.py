"""
train_surrogate_v3.py

优化版混合代理模型（XGBoost + FNN + 元模型 XGBoost），GPU 加速。
目标：在保留 v2 精度改进的前提下，大幅缩短训练时间。

核心改进（相对 v2）：
- 正确的 XGBoost GPU 检测（不再依赖 cupy）
- 可配置的 K 折 / 种子数，默认更小
- 更大 batch + 多 worker DataLoader
- XGBoost early stopping
- 复用训练张量，减少重复拷贝
- 可选 torch.compile

输出：GM, MaxSFP, MaxBMP, Trim, Heel (5 个指标)
"""

import math
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
import yaml
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

METRIC_NAMES = ["GM", "MaxSFP", "MaxBMP", "Trim", "Heel"]


# ======================================================================
# 配置
# ======================================================================
def load_config(path="config_ver1.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _detect_xgb_device():
    """
    正确检测 XGBoost 是否支持 CUDA。
    不依赖 cupy，直接查看 build_info。
    """
    try:
        info = xgb.build_info()
        # 不同版本键名可能是 'USE_CUDA' 或 'USE_CUDA' 在 GPU 段
        use_cuda = info.get("USE_CUDA", False)
        if not use_cuda and "cuda" in str(info).lower():
            use_cuda = True
        return "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def get_xgb_params(config):
    """构造 XGBoost 参数，自动检测 GPU，并剥离旧键。"""
    params = dict(config["surrogate"]["xgboost_params"])
    for k in ("tree_method", "predictor", "device", "n_estimators",
              "objective", "early_stopping_rounds"):
        params.pop(k, None)

    n_estimators = config["surrogate"]["xgboost_params"].get("n_estimators", 500)
    early_stopping = config["surrogate"]["xgboost_params"].get("early_stopping_rounds", 30)

    params["device"] = _detect_xgb_device()
    return params, n_estimators, early_stopping


# ======================================================================
# 模型
# ======================================================================
class ResidualBlock(nn.Module):
    """Pre-norm 残差块。"""

    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x)
        z = torch.nn.functional.silu(self.fc1(z))
        return x + self.dropout(self.fc2(z))


class SafetyResNet(nn.Module):
    """多任务残差代理模型。"""

    def __init__(self, input_dim, width=256, depth=4, output_dim=5, dropout_rate=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(width, dropout_rate) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, output_dim)
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class SafetyWeightedHuber(nn.Module):
    """安全边界附近加权 Huber。"""

    def __init__(self, y_scaler, limits, tail_weight=4.0):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(y_scaler.mean_, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(y_scaler.scale_, dtype=torch.float32))
        self.limits = limits
        self.tail_weight = tail_weight

    def forward(self, pred_scaled, target_scaled):
        pred_scaled = pred_scaled.float()
        target_scaled = target_scaled.float()
        base = torch.nn.functional.smooth_l1_loss(
            pred_scaled, target_scaled, reduction="none"
        )
        y = target_scaled * self.scale + self.mean
        L = self.limits
        risk = (
            (y[:, 0] < L["gm_min"] * 1.20)
            | (y[:, 1] > L["maxsfp_max"] * 0.90)
            | (y[:, 2] > L["maxbmp_max"] * 0.90)
            | (torch.abs(y[:, 3]) > max(abs(L["trim_min"]), abs(L["trim_max"])) * 0.80)
            | (torch.abs(y[:, 4]) > max(abs(L["heel_min"]), abs(L["heel_max"])) * 0.80)
        )
        weights = 1.0 + risk.float().unsqueeze(1) * (self.tail_weight - 1.0)
        return (base * weights).mean()


# ======================================================================
# 学习率调度
# ======================================================================
def build_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    """线性 warmup + 余弦退火。"""

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ======================================================================
# 训练单个 FNN
# ======================================================================
def train_fnn_single(
    X_tr, y_tr, X_es, y_es, config, y_scaler, device, seed=0, verbose=False
):
    """
    训练一个 SafetyResNet。
    X_tr/y_tr 为拟合集，X_es/y_es 为早停验证集。
    数据以 float32 ndarray 传入，内部构建 DataLoader。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    fnn_cfg = config["surrogate"].get("resnet_params", {})
    input_dim = X_tr.shape[1]

    model = SafetyResNet(
        input_dim=input_dim,
        width=fnn_cfg.get("width", 256),
        depth=fnn_cfg.get("depth", 4),
        output_dim=5,
        dropout_rate=fnn_cfg.get("dropout_rate", 0.10),
    ).to(device)

    use_compile = (
        fnn_cfg.get("torch_compile", False)
        and hasattr(torch, "compile")
        and device.type == "cuda"
    )
    if use_compile:
        try:
            model = torch.compile(model)
        except Exception:
            use_compile = False

    lr = fnn_cfg.get("lr", 5e-4)
    weight_decay = fnn_cfg.get("weight_decay", 1e-3)
    batch_size = fnn_cfg.get("batch_size", 1024)
    epochs = fnn_cfg.get("epochs", 400)
    patience = fnn_cfg.get("early_stopping_patience", 40)
    grad_clip = fnn_cfg.get("grad_clip", 1.0)
    tail_weight = fnn_cfg.get("tail_weight", 4.0)
    num_workers = fnn_cfg.get("num_workers", 4)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(X_tr) / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(5 * steps_per_epoch, max(1, total_steps // 10))
    scheduler = build_scheduler(optimizer, warmup_steps, total_steps)

    criterion = SafetyWeightedHuber(y_scaler, config["safety"], tail_weight).to(device)

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    es_ds = TensorDataset(
        torch.tensor(X_es, dtype=torch.float32),
        torch.tensor(y_es, dtype=torch.float32),
    )

    pin = device.type == "cuda"
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        pin_memory=pin, num_workers=num_workers,
        persistent_workers=persistent, drop_last=False,
    )
    es_loader = DataLoader(
        es_ds, batch_size=batch_size, shuffle=False,
        pin_memory=pin, num_workers=num_workers,
        persistent_workers=persistent,
    )

    best_val = float("inf")
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred = model(bx)
                loss = criterion(pred, by)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for bx, by in es_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                pred = model(bx)
                l = criterion(pred, by)
                val_loss += l.item() * bx.size(0)
                n_val += bx.size(0)
        val_loss /= max(1, n_val)

        if verbose and (epoch + 1) % 20 == 0:
            print(f"    [seed={seed}] epoch {epoch+1:3d} | val={val_loss:.6f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # torch.compile 包装会带 _orig_mod. 前缀，保存前解包以便后续加载
    if use_compile and hasattr(model, "_orig_mod"):
        model = model._orig_mod

    model.eval()
    return model, best_val


def fnn_predict(model, X_scaled, device):
    model.eval()
    with torch.inference_mode():
        Xt = torch.tensor(X_scaled, dtype=torch.float32, device=device)
        return model(Xt).cpu().numpy()


# ======================================================================
# 推理封装
# ======================================================================
class HybridSurrogate:
    """
    - predict(oil, ballast)      -> 混合模型
    - predict_fnn(oil, ballast)  -> 仅 FNN 集成
    """

    def __init__(self, config, xgb_boosters, fnn_models, scaler, y_scaler,
                 meta_boosters, device):
        self.config = config
        self.xgb_boosters = xgb_boosters
        self.fnn_models = fnn_models
        self.scaler = scaler
        self.y_scaler = y_scaler
        self.meta_boosters = meta_boosters
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        for m in self.fnn_models:
            m.eval()
            m.to(self.device)

    @staticmethod
    def _build_features(oil_fill, ballast_fill):
        oil = np.asarray(oil_fill, dtype=np.float32)
        bal = np.asarray(ballast_fill, dtype=np.float32)

        if oil.ndim == 1 and bal.ndim == 1:
            oil = oil[None, :]
            bal = bal[None, :]
        elif oil.ndim < 2 or bal.ndim < 2:
            raise ValueError(f"输入维度不匹配: oil={oil.shape}, ballast={bal.shape}")

        oil_flat = oil.reshape(oil.shape[0], -1)
        bal_flat = bal.reshape(bal.shape[0], -1)
        if oil_flat.shape[0] != bal_flat.shape[0]:
            raise ValueError(
                f"样本数不一致: oil={oil_flat.shape[0]}, ballast={bal_flat.shape[0]}"
            )
        return np.concatenate([oil_flat, bal_flat], axis=1)

    def _raw_to_X(self, oil_fill, ballast_fill):
        X = self._build_features(oil_fill, ballast_fill)
        return self.scaler.transform(X).astype(np.float32)

    def predict(self, oil_fill, ballast_fill):
        Xs = self._raw_to_X(oil_fill, ballast_fill)
        dmat = xgb.DMatrix(Xs)
        xgb_pred = np.column_stack([b.predict(dmat) for b in self.xgb_boosters])
        fnn_pred = np.mean(
            [fnn_predict(m, Xs, self.device) for m in self.fnn_models], axis=0
        )
        meta_X = np.concatenate([xgb_pred, fnn_pred], axis=1).astype(np.float32)
        dmeta = xgb.DMatrix(meta_X)
        y_scaled = np.column_stack([b.predict(dmeta) for b in self.meta_boosters])
        return self.y_scaler.inverse_transform(y_scaled)

    def predict_fnn(self, oil_fill, ballast_fill):
        Xs = self._raw_to_X(oil_fill, ballast_fill)
        fnn_pred = np.mean(
            [fnn_predict(m, Xs, self.device) for m in self.fnn_models], axis=0
        )
        return self.y_scaler.inverse_transform(fnn_pred)


# ======================================================================
# 工具：带 early stopping 的 XGBoost 训练
# ======================================================================
def _fit_xgb_multioutput(
    X_tr, y_tr_s, X_val, y_val_s, xgb_params, n_estimators, early_stopping, device_str,
    verbose=False,
):
    """对 5 个目标各训练一个 XGBoost，返回 list[Booster]。"""
    boosters = []
    use_es = early_stopping and X_val is not None and len(X_val) > 0

    for t in range(5):
        params = dict(xgb_params)
        params["objective"] = "reg:squarederror"
        params["device"] = device_str

        dtrain = xgb.DMatrix(X_tr, label=y_tr_s[:, t])

        if use_es:
            # ⭐ 关键：dval 必须带对应目标的标签
            dval = xgb.DMatrix(X_val, label=y_val_s[:, t])
            evals = [(dval, f"val_{METRIC_NAMES[t]}")]
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                early_stopping_rounds=early_stopping,
                verbose_eval=False,
            )
        else:
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                verbose_eval=False,
            )
        boosters.append(booster)

    if verbose:
        print(f"    XGBoost 完成 ({5} 个目标)")
    return boosters


def _predict_xgb_multioutput(boosters, X_s, best_iteration=True):
    dmat = xgb.DMatrix(X_s)
    preds = []
    for b in boosters:
        # 使用早停后的最佳迭代数（若有）
        if best_iteration and getattr(b, "best_iteration", None) is not None:
            preds.append(b.predict(dmat, iteration_range=(0, b.best_iteration + 1)))
        else:
            preds.append(b.predict(dmat))
    return np.column_stack(preds)


# ======================================================================
# 主训练流程
# ======================================================================
def train_surrogate(config):
    t0 = time.time()
    print("=" * 66)
    print("训练优化版混合代理模型 v3（快速 + OOF + FNN 集成）")
    print("=" * 66)

    # ---------- 0. 环境信息 ----------
    print(f"XGBoost 版本: {xgb.__version__}")
    try:
        info = xgb.build_info()
        print(f"XGBoost build_info: USE_CUDA={info.get('USE_CUDA', '?')}")
    except Exception:
        pass

    # ---------- 1. 数据 ----------
    df = pd.read_parquet(config["dataset"]["save_path"])
    X_oil = np.vstack(df["oil_fill"].values)
    X_ballast = np.vstack(df["ballast_fill"].values)
    X = np.concatenate([X_oil, X_ballast], axis=1).astype(np.float32)
    y = df[["gm", "maxsfp", "maxbmp", "trim", "heel"]].values.astype(np.float32)
    print(f"特征维度: {X.shape[1]}, 样本数: {X.shape[0]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"训练: {X_train.shape[0]} | 测试: {X_test.shape[0]}")

    # ---------- 2. 标准化 ----------
    scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)

    X_train_s = scaler.transform(X_train).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)
    y_train_s = y_scaler.transform(y_train).astype(np.float32)

    # ---------- 3. 设备 & XGBoost 参数 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch 设备: {device}")

    xgb_params, n_estimators, early_stopping = get_xgb_params(config)
    print(f"XGBoost device: {xgb_params.get('device')} | "
          f"n_estimators={n_estimators} | early_stopping={early_stopping}")

    # ---------- 4. K 折 OOF ----------
    sur_cfg = config["surrogate"]
    n_folds = sur_cfg.get("n_folds", 3)
    seeds_per_fold = sur_cfg.get("fnn_seeds_per_fold", 1)

    print(f"\n开始 {n_folds} 折 OOF（每折 FNN 种子数={seeds_per_fold}）...")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    oof_xgb = np.zeros((len(X_train_s), 5), dtype=np.float32)
    oof_fnn = np.zeros((len(X_train_s), 5), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train_s)):
        t_fold = time.time()
        print(f"\n--- Fold {fold + 1}/{n_folds} ---")
        X_tr, X_va = X_train_s[tr_idx], X_train_s[va_idx]
        y_tr, y_va = y_train_s[tr_idx], y_train_s[va_idx]

        # 划出 XGBoost 的内部早停验证集
        X_tr_x, X_es_x, y_tr_x, y_es_x = train_test_split(
            X_tr, y_tr, test_size=0.1, random_state=fold
        )

        # XGBoost 基模型
        xgb_fold = _fit_xgb_multioutput(
            X_tr_x, y_tr_x, X_es_x, y_es_x,
            xgb_params, n_estimators, early_stopping,
            xgb_params["device"],
        )
        oof_xgb[va_idx] = _predict_xgb_multioutput(xgb_fold, X_va)
        print(f"  XGBoost OOF 完成 ({time.time() - t_fold:.1f}s)")

        # FNN 多种子集成
        t_fnn = time.time()
        preds_sum = np.zeros((len(va_idx), 5), dtype=np.float32)
        for s in range(seeds_per_fold):
            X_fit, X_es, y_fit, y_es = train_test_split(
                X_tr, y_tr, test_size=0.15, random_state=42 + s
            )
            model, bv = train_fnn_single(
                X_fit, y_fit, X_es, y_es, config, y_scaler, device, seed=s
            )
            preds_sum += fnn_predict(model, X_va, device)
        oof_fnn[va_idx] = preds_sum / seeds_per_fold
        print(f"  FNN OOF 完成 ({time.time() - t_fnn:.1f}s)")

    # 评估基模型 OOF 精度
    oof_xgb_raw = y_scaler.inverse_transform(oof_xgb)
    oof_fnn_raw = y_scaler.inverse_transform(oof_fnn)
    mae_xgb = mean_absolute_error(y_train, oof_xgb_raw, multioutput="raw_values")
    mae_fnn = mean_absolute_error(y_train, oof_fnn_raw, multioutput="raw_values")
    print("\nOOF 基模型 MAE:")
    for i, name in enumerate(METRIC_NAMES):
        print(f"  {name:8s} | XGB={mae_xgb[i]:.4f} | FNN={mae_fnn[i]:.4f}")

    # ---------- 5. 元模型 ----------
    print("\n训练元模型（基于 OOF 元特征）...")
    t_meta = time.time()
    meta_X_train = np.concatenate([oof_xgb, oof_fnn], axis=1).astype(np.float32)

    meta_params = {
        "objective": "reg:squarederror",
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "device": xgb_params["device"],
    }

    # 元模型也用一个小 holdout 做早停
    meta_X_tr, meta_X_es, meta_y_tr, meta_y_es = train_test_split(
        meta_X_train, y_train_s, test_size=0.1, random_state=0
    )

    meta_boosters = []
    for t in range(5):
        # ⭐ 每个目标单独构建 DMatrix（标签不同）
        dmeta_tr = xgb.DMatrix(meta_X_tr, label=meta_y_tr[:, t])
        dmeta_es = xgb.DMatrix(meta_X_es, label=meta_y_es[:, t])

        booster = xgb.train(
            meta_params,
            dmeta_tr,
            num_boost_round=meta_params["n_estimators"],
            evals=[(dmeta_es, f"meta_val_{METRIC_NAMES[t]}")],
            early_stopping_rounds=30,
            verbose_eval=False,
        )
        meta_boosters.append(booster)
    print(f"元模型训练完成 ({time.time() - t_meta:.1f}s)")

    # ---------- 6. 用完整训练集重训基模型 ----------
    print("\n用完整训练集重训基模型（用于测试集）...")
    t_final = time.time()
    X_tr_full, X_es_full, y_tr_full, y_es_full = train_test_split(
        X_train_s, y_train_s, test_size=0.1, random_state=42
    )
    xgb_boosters = _fit_xgb_multioutput(
        X_tr_full, y_tr_full, X_es_full, y_es_full,
        xgb_params, n_estimators, early_stopping,
        xgb_params["device"],
    )
    print(f"最终 XGBoost 训练完成 ({time.time() - t_final:.1f}s)")

    final_seeds = sur_cfg.get("fnn_seeds_final", 2)
    print(f"训练最终 FNN 集成（种子数={final_seeds}）...")
    t_fnn_final = time.time()
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train_s, y_train_s, test_size=0.15, random_state=42
    )
    fnn_models = []
    for s in range(final_seeds):
        m, bv = train_fnn_single(
            X_fit, y_fit, X_es, y_es, config, y_scaler, device, seed=100 + s
        )
        fnn_models.append(m)
        print(f"  seed={100+s} 最佳早停损失={bv:.6f}")
    print(f"最终 FNN 训练完成 ({time.time() - t_fnn_final:.1f}s)")

    # ---------- 7. 测试集评估 ----------
    print("\n" + "=" * 66)
    print("测试集评估")
    print("=" * 66)

    xgb_test = _predict_xgb_multioutput(xgb_boosters, X_test_s)
    fnn_list = [fnn_predict(m, X_test_s, device) for m in fnn_models]
    fnn_test = np.mean(fnn_list, axis=0)

    meta_X_test = np.concatenate([xgb_test, fnn_test], axis=1).astype(np.float32)
    dmeta = xgb.DMatrix(meta_X_test)
    y_pred_scaled = np.column_stack([
        b.predict(dmeta, iteration_range=(0, b.best_iteration + 1))
        if getattr(b, "best_iteration", None) is not None
        else b.predict(dmeta)
        for b in meta_boosters
    ])
    y_pred = y_scaler.inverse_transform(y_pred_scaled)
    y_pred_fnn = y_scaler.inverse_transform(fnn_test)

    mae_hybrid = mean_absolute_error(y_test, y_pred, multioutput="raw_values")
    mae_only_fnn = mean_absolute_error(y_test, y_pred_fnn, multioutput="raw_values")

    print(f"{'指标':<8s} | {'混合':>10s} | {'仅FNN':>10s}")
    print("-" * 36)
    for i, name in enumerate(METRIC_NAMES):
        print(f"{name:<8s} | {mae_hybrid[i]:>10.4f} | {mae_only_fnn[i]:>10.4f}")
    print("-" * 36)
    print(f"{'平均':<8s} | {mae_hybrid.mean():>10.4f} | {mae_only_fnn.mean():>10.4f}")

    # ---------- 8. 保存 ----------
    model_dir = Path(config["model_paths"]["surrogate"])
    model_dir.mkdir(parents=True, exist_ok=True)

    for t, b in enumerate(xgb_boosters):
        b.save_model(model_dir / f"xgb_model_{t}.ubj")
    for t, b in enumerate(meta_boosters):
        b.save_model(model_dir / f"meta_model_{t}.ubj")
    for s, m in enumerate(fnn_models):
        torch.save(m.state_dict(), model_dir / f"safety_resnet_{s}.pth")

    joblib.dump(scaler, model_dir / "scaler.pkl")
    joblib.dump(y_scaler, model_dir / "y_scaler.pkl")

    residual_q = np.quantile(np.abs(y_test - y_pred), 0.995, axis=0)
    joblib.dump(residual_q.astype(np.float32), model_dir / "safety_residual_q995.pkl")

    with open(model_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f)

    print(f"\n模型已保存到：{model_dir}")
    print(f"总耗时：{time.time() - t0:.1f}s")

    return HybridSurrogate(
        config=config,
        xgb_boosters=xgb_boosters,
        fnn_models=fnn_models,
        scaler=scaler,
        y_scaler=y_scaler,
        meta_boosters=meta_boosters,
        device=device,
    )


# ======================================================================
# 入口
# ======================================================================
if __name__ == "__main__":
    config = load_config("config_ver1.yaml")
    surrogate = train_surrogate(config)