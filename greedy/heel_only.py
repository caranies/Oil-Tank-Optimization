"""heel_only.py - 单输出 heel 代理 vs 现有多任务代理（同数据、同切分、同超参）。

问的是：把 heel 单独拎出来训一个模型，误差会不会变小。所以两个臂只差两件事——
输出维度（1 vs 5）和损失里的风险带掩码（只看 heel vs 看全部五个量），
数据、切分、随机种子、网络结构、优化器、学习率、早停全部相同。

第三个参照是当前交付的 finetuned 集成（models_old/surrogate/finetuned），
它带 XGB+元模型，架构上和这两个臂不完全可比，只作为"生产模型处在什么水平"的参照。

用法：
  python work/new_interface/heel_only.py                 # 两个臂 seed 0
  python work/new_interface/heel_only.py --seeds 0 1     # 两个种子
  python work/new_interface/heel_only.py --epochs 120    # 快速跑通
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from train_surrogate import SafetyResNet, build_scheduler  # noqa: E402

METRICS = ["gm", "maxsfp", "maxbmp", "trim", "heel"]
HEEL = METRICS.index("heel")


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
DATA_SUFFIX = ""


def _load_one(path):
    df = pd.read_parquet(path)
    X = np.concatenate(
        [np.vstack(df["oil_fill"].values), np.vstack(df["ballast_fill"].values)], axis=1
    ).astype(np.float32)
    y = df[METRICS].values.astype(np.float32)
    return df, X, y


def load_data(cfg):
    path = ROOT / cfg["dataset"]["save_path"]
    if not path.exists():
        alt = ROOT / "data_old" / "dataset.parquet"
        if not alt.exists():
            raise FileNotFoundError(f"没有数据集：{path} 也不存在 {alt}")
        path = alt
    if DATA_SUFFIX:
        # 清洗版：去掉 maxbmp==0 / gm<0 / maxsfp>400 的拒答标签
        path = path.with_name(path.name.replace(".parquet", DATA_SUFFIX + ".parquet"))
    df, X, y = _load_one(path)
    print(f"[data] {path.name}: X{X.shape} y{y.shape}")

    # 增强集与极端集：主集里几乎没有满舱状态（一行最多 2 个满油舱），而真实装舱轨迹会装满十个。
    # 用重复采样提高占比，不改采样器和 epoch 定义。
    extra = cfg.get("dataset", {}).get("extra_sets") or []
    for name, repeat in extra:
        if DATA_SUFFIX:
            name = name.replace(".parquet", DATA_SUFFIX + ".parquet")
        p = ROOT / "data_old" / name
        if not p.exists():
            print(f"[data] skip missing extra set {name}")
            continue
        _, Xe, ye = _load_one(p)
        if repeat > 1:
            Xe = np.tile(Xe, (int(repeat), 1))
            ye = np.tile(ye, (int(repeat), 1))
        X = np.concatenate([X, Xe], axis=0)
        y = np.concatenate([y, ye], axis=0)
        print(f"[data] + {name} x{repeat}: {Xe.shape[0]} rows -> total {X.shape[0]}")
    return X, y


# ----------------------------------------------------------------------
# 损失：与 SafetyWeightedHuber 同构，但风险带只看指定的输出
# ----------------------------------------------------------------------
class BandHuber(nn.Module):
    """smooth_l1 + 风险带加权。cols 为空时按原版"任一个量进带"判定。"""

    def __init__(self, y_mean, y_scale, heel_lim, tail_weight=4.0, cols=(HEEL,)):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(y_scale, dtype=torch.float32))
        self.heel_lim = float(heel_lim)
        self.tail_weight = float(tail_weight)
        self.single = len(np.atleast_1d(y_mean)) == 1  # 单输出时 heel 就是第 0 列
        self.cols = tuple(cols)

    def forward(self, pred, target):
        pred = pred.float()
        target = target.float()
        base = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none")
        y = target * self.scale + self.mean
        if self.single:
            risk = y[:, 0].abs() > self.heel_lim * 0.80
        elif self.cols:
            risk = torch.zeros(y.shape[0], dtype=torch.bool, device=y.device)
            for c in self.cols:
                if c == HEEL:
                    risk |= y[:, HEEL].abs() > self.heel_lim * 0.80
                else:
                    risk |= y[:, c].abs() > self.scale[c] * 0
        else:
            risk = (
                (y[:, 0] < 1.0 * 1.20)
                | (y[:, 1] > 85.0 * 0.90)
                | (y[:, 2] > 85.0 * 0.90)
                | (y[:, 3].abs() > 1.5 * 0.80)
                | (y[:, HEEL].abs() > 1.5 * 0.80)
            )
        w = 1.0 + risk.float().unsqueeze(1) * (self.tail_weight - 1.0)
        return (base * w).mean()


# ----------------------------------------------------------------------
# 训练一个臂
# ----------------------------------------------------------------------
def train_arm(X_tr, y_tr_s, X_es, y_es_s, out_dim, y_mean, y_scale, cfg, seed,
              heel_lim, device, epochs=None):
    p = cfg["surrogate"]["resnet_params"]
    epochs = int(epochs or p.get("epochs", 400))
    bs = int(p.get("batch_size", 1024))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = SafetyResNet(
        input_dim=X_tr.shape[1],
        width=p.get("width", 256),
        depth=p.get("depth", 4),
        output_dim=out_dim,
        dropout_rate=p.get("dropout_rate", 0.10),
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=p.get("lr", 5e-4),
                      weight_decay=p.get("weight_decay", 1e-3))
    steps = math.ceil(len(X_tr) / bs)
    total = epochs * steps
    warm = min(5 * steps, max(1, total // 10))
    sched = build_scheduler(opt, warm, total)
    cols = (HEEL,) if out_dim == 1 else ()
    crit = BandHuber(y_mean, y_scale, heel_lim, p.get("tail_weight", 4.0), cols).to(device)

    tr = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr_s)),
                    batch_size=bs, shuffle=True, drop_last=False)
    es = DataLoader(TensorDataset(torch.tensor(X_es), torch.tensor(y_es_s)),
                    batch_size=bs, shuffle=False)

    best, wait, best_state = float("inf"), 0, None
    clip = p.get("grad_clip", 1.0)
    patience = int(p.get("early_stopping_patience", 40))
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for bx, by in tr:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = crit(model(bx), by)
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for bx, by in es:
                bx, by = bx.to(device), by.to(device)
                tot += crit(model(bx), by).item() * bx.size(0)
                n += bx.size(0)
        v = tot / max(1, n)
        if v < best - 1e-6:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
        if (ep + 1) % 20 == 0:
            print(f"    ep {ep+1:3d} val={v:.6f} best={best:.6f} waited={wait} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if wait >= patience:
            print(f"    早停于 ep {ep+1}（{time.time()-t0:.0f}s）", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


# ----------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------
def heel_metrics(pred, true, band=1.2):
    """pred/true 都是原始量纲的 (N,) heel。"""
    err = pred - true
    a = np.abs(err)
    out = {
        "n": int(len(err)),
        "mae": float(a.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "bias": float(err.mean()),
    }
    m = np.abs(true) > band
    if m.sum() > 100:
        ab = np.abs(err[m])
        out.update({
            "band_n": int(m.sum()),
            "band_mae": float(ab.mean()),
            "band_p95": float(np.percentile(ab, 95)),
            "band_bias": float(err[m].mean()),
        })
    pos = true > band
    neg = true < -band
    if pos.sum() > 100:
        out["band_bias_pos"] = float(err[pos].mean())
    if neg.sum() > 100:
        out["band_bias_neg"] = float(err[neg].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default="work/new_interface/out/heel_only.json")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config_ver1.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heel_lim = float(cfg["safety"]["heel_max"])
    print(f"[dev] {device} | heel 限 ±{heel_lim}")

    X, y = load_data(cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    xs = StandardScaler().fit(X_tr)
    X_tr_s = xs.transform(X_tr).astype(np.float32)
    X_te_s = xs.transform(X_te).astype(np.float32)

    # 早停集从训练集里切，比例和 train_surrogate 一致（15%）
    idx_fit, idx_es = train_test_split(np.arange(len(X_tr_s)), test_size=0.15, random_state=42)
    X_fit, X_es = X_tr_s[idx_fit], X_tr_s[idx_es]

    results = {"band_threshold": 0.8 * heel_lim, "seeds": args.seeds, "arms": {}}

    for seed in args.seeds:
        # ---- 臂 A：五输出多任务（对照）----
        print(f"\n=== 臂 A 多任务(5输出) seed={seed} ===", flush=True)
        ys5 = StandardScaler().fit(y_tr)
        y_fit5 = ys5.transform(y_tr[idx_fit]).astype(np.float32)
        y_es5 = ys5.transform(y_tr[idx_es]).astype(np.float32)
        mA, _ = train_arm(X_fit, y_fit5, X_es, y_es5, 5, ys5.mean_, ys5.scale_,
                          cfg, seed, heel_lim, device, args.epochs)
        with torch.no_grad():
            pA = mA(torch.tensor(X_te_s, device=device)).cpu().numpy()
        pA = pA * ys5.scale_ + ys5.mean_
        results["arms"][f"multitask5_seed{seed}"] = heel_metrics(pA[:, HEEL], y_te[:, HEEL],
                                                                 0.8 * heel_lim)

        # ---- 臂 B：单输出 heel ----
        print(f"\n=== 臂 B 单输出(heel) seed={seed} ===", flush=True)
        ys1 = StandardScaler().fit(y_tr[:, [HEEL]])
        y_fit1 = ys1.transform(y_tr[idx_fit][:, [HEEL]]).astype(np.float32)
        y_es1 = ys1.transform(y_tr[idx_es][:, [HEEL]]).astype(np.float32)
        mB, _ = train_arm(X_fit, y_fit1, X_es, y_es1, 1, ys1.mean_, ys1.scale_,
                          cfg, seed, heel_lim, device, args.epochs)
        with torch.no_grad():
            pB = mB(torch.tensor(X_te_s, device=device)).cpu().numpy()
        pB = pB[:, 0] * ys1.scale_[0] + ys1.mean_[0]
        results["arms"][f"heel_only_seed{seed}"] = heel_metrics(pB, y_te[:, HEEL],
                                                                0.8 * heel_lim)

    # ---- 参照：交付的 finetuned 集成 ----
    try:
        sd = ROOT / "models_old" / "surrogate" / "finetuned"

        def _load_pkl(p):
            """厂商脚本有时用 torch.save 写 scaler，有时用 pickle，两种都试。"""
            try:
                return pickle.loads(p.read_bytes())
            except Exception:
                return torch.load(p, map_location="cpu", weights_only=False)

        xs_o = _load_pkl(sd / "scaler.pkl")
        ys_o = _load_pkl(sd / "y_scaler.pkl")
        p_sum, cnt = np.zeros(len(X_te_s), dtype=np.float64), 0
        for i in range(2):
            f = sd / f"safety_resnet_{i}.pth"
            if not f.exists():
                continue
            mk = SafetyResNet(input_dim=X_te_s.shape[1], width=256, depth=4, output_dim=5)
            state = torch.load(f, map_location="cpu")
            mk.load_state_dict(state if not isinstance(state, dict) or "state_dict" not in state
                               else state["state_dict"])
            mk.to(device).eval()
            with torch.no_grad():
                pr = mk(torch.tensor(xs_o.transform(X_te).astype(np.float32), device=device))
            p_sum += pr.cpu().numpy()[:, HEEL]
            cnt += 1
        if cnt:
            pO = (p_sum / cnt) * ys_o.scale_[HEEL] + ys_o.mean_[HEEL]
            results["arms"]["shipped_finetuned_ensemble"] = heel_metrics(
                pO, y_te[:, HEEL], 0.8 * heel_lim)
    except Exception as e:  # 参照失败不影响主结论
        print(f"[warn] 交付模型参照失败：{type(e).__name__}: {e}")
        results["shipped_error"] = f"{type(e).__name__}: {e}"

    # ---- 汇总 ----
    print("\n" + "=" * 74)
    print(f"{'臂':28s} {'MAE':>8s} {'p95':>8s} {'p99':>8s} {'bias':>8s} "
          f"{'带MAE':>8s} {'带p95':>8s} {'带bias':>8s}")
    print("-" * 74)
    for k, v in results["arms"].items():
        print(f"{k:28s} {v['mae']:8.4f} {v['p95']:8.4f} {v['p99']:8.4f} {v['bias']:+8.4f} "
              f"{v.get('band_mae', float('nan')):8.4f} {v.get('band_p95', float('nan')):8.4f} "
              f"{v.get('band_bias', float('nan')):+8.4f}")
    print("=" * 74)

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[out] {outp}")


if __name__ == "__main__":
    main()
