"""metric_override.py - 给任意一个量单独训一个代理，并套在现有多任务代理外面。

动机：多任务共享一个 256×4 干，损失里的风险带是"五个量任一个进带就加权 4 倍"，
于是最难的那个量分不到容量。实测 heel 单训后 p95 从 0.384 降到 0.213（-45%），
孪生复核里 heel 类违规全部消失，天花板随即被 maxsfp 顶住（代理 88.90 / 孪生 91.71）。
所以对 maxsfp 照做一遍。

用法：
  # 训练（每个量 2 个种子取平均）
  python work/new_interface/metric_override.py --train maxsfp
  python work/new_interface/metric_override.py --train heel

  # 在复核脚本里用
  python work/new_interface/top3_plan.py ... --override heel=... --override maxsfp=...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from heel_only import METRICS, load_data, train_arm  # noqa: E402
from train_surrogate import SafetyResNet  # noqa: E402

OUT_DIR = HERE / "out"


# ----------------------------------------------------------------------
# 风险带：和 SafetyWeightedHuber 的定义逐项对齐
# ----------------------------------------------------------------------
def band_rule(metric: str, safety: dict, x: torch.Tensor) -> torch.Tensor:
    if metric == "gm":
        return x < float(safety["gm_min"]) * 1.20
    if metric == "maxsfp":
        return x > float(safety["maxsfp_max"]) * 0.90
    if metric == "maxbmp":
        return x > float(safety["maxbmp_max"]) * 0.90
    if metric == "trim":
        lim = max(abs(float(safety["trim_min"])), abs(float(safety["trim_max"])))
        return x.abs() > lim * 0.80
    if metric == "heel":
        lim = max(abs(float(safety["heel_min"])), abs(float(safety["heel_max"])))
        return x.abs() > lim * 0.80
    raise ValueError(metric)


class MetricHuber(torch.nn.Module):
    """单输出的 smooth_l1 + 风险带加权（带只看这一个量）。"""

    def __init__(self, y_mean, y_scale, metric, safety, tail_weight=4.0):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(y_mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(y_scale, dtype=torch.float32))
        self.metric = metric
        self.safety = safety
        self.tail_weight = float(tail_weight)

    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        base = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none")
        y = target * self.scale + self.mean
        risk = band_rule(self.metric, self.safety, y[:, 0])
        w = 1.0 + risk.float().unsqueeze(1) * (self.tail_weight - 1.0)
        return (base * w).mean()


def _train_one(X_fit, y_fit, X_es, y_es, metric, cfg, seed, device, epochs, y_stats):
    """复用 heel_only.train_arm 的循环，但换成本量的风险带。

    y_stats=(mean, scale) 必须传进来：风险带要在**原始量纲**上判，
    而模型看到的是归一化后的目标。
    """
    import math

    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    from train_surrogate import build_scheduler

    p = cfg["surrogate"]["resnet_params"]
    epochs = int(epochs or p.get("epochs", 400))
    bs = int(p.get("batch_size", 1024))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = SafetyResNet(
        input_dim=X_fit.shape[1], width=p.get("width", 256), depth=p.get("depth", 4),
        output_dim=1, dropout_rate=p.get("dropout_rate", 0.10),
    ).to(device)
    opt = optim.AdamW(model.parameters(), lr=p.get("lr", 5e-4),
                      weight_decay=p.get("weight_decay", 1e-3))
    steps = math.ceil(len(X_fit) / bs)
    sched = build_scheduler(opt, min(5 * steps, max(1, epochs * steps // 10)), epochs * steps)
    crit = MetricHuber(np.asarray([y_stats[0]]), np.asarray([y_stats[1]]), metric,
                       cfg["safety"], p.get("tail_weight", 4.0)).to(device)

    tr = DataLoader(TensorDataset(torch.tensor(X_fit), torch.tensor(y_fit)),
                    batch_size=bs, shuffle=True)
    es = DataLoader(TensorDataset(torch.tensor(X_es), torch.tensor(y_es)),
                    batch_size=bs, shuffle=False)
    best, wait, best_state, clip = float("inf"), 0, None, p.get("grad_clip", 1.0)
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
            best, wait, best_state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
        if (ep + 1) % 20 == 0:
            print(f"    ep {ep+1:3d} val={v:.6f} best={best:.6f} waited={wait}", flush=True)
        if wait >= int(p.get("early_stopping_patience", 40)):
            print(f"    早停于 ep {ep+1}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


def train_metric(metric: str, seeds=(0, 1), epochs=None, out=None):
    assert metric in METRICS, metric
    cfg = yaml.safe_load((ROOT / "config_ver1.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dev] {device} | metric={metric}")

    X, y = load_data(cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    xs = StandardScaler().fit(X_tr)
    X_tr_s = xs.transform(X_tr).astype(np.float32)
    idx_fit, idx_es = train_test_split(np.arange(len(X_tr_s)), test_size=0.15, random_state=42)

    col = METRICS.index(metric)
    ys = StandardScaler().fit(y_tr[:, [col]])
    y_fit = ys.transform(y_tr[idx_fit][:, [col]]).astype(np.float32)
    y_es = ys.transform(y_tr[idx_es][:, [col]]).astype(np.float32)

    states = []
    for s in seeds:
        print(f"\n=== {metric} seed={s} ===", flush=True)
        m, bv = _train_one(X_tr_s[idx_fit], y_fit, X_tr_s[idx_es], y_es, metric, cfg, s,
                           device, epochs, (ys.mean_[0], ys.scale_[0]))
        print(f"  val={bv:.6f}")
        states.append({k: v.detach().cpu() for k, v in m.state_dict().items()})

    # 留出集自检
    X_te_s = xs.transform(X_te).astype(np.float32)
    with torch.no_grad():
        ps = [m2(torch.tensor(X_te_s, device=device)).cpu().numpy()[:, 0] for m2 in [
            _load_one(st, X_te_s.shape[1], cfg, device) for st in states]]
    pred = np.mean(ps, axis=0) * ys.scale_[0] + ys.mean_[0]
    err = np.abs(pred - y_te[:, col])
    print(f"  [holdout] {metric}: MAE {err.mean():.4f} p95 {np.percentile(err,95):.4f} "
          f"p99 {np.percentile(err,99):.4f} bias {(pred - y_te[:, col]).mean():+.4f}")

    out = Path(out or (OUT_DIR / f"{metric}_only_ens.pt"))
    torch.save({
        "states": states, "x_mean": xs.mean_, "x_scale": xs.scale_,
        "y_mean": ys.mean_, "y_scale": ys.scale_, "input_dim": int(X_tr_s.shape[1]),
        "width": int(cfg["surrogate"]["resnet_params"].get("width", 256)),
        "depth": int(cfg["surrogate"]["resnet_params"].get("depth", 4)),
        "metric": metric, "seeds": list(seeds),
    }, out)
    print(f"[out] {out}")
    return out


def _load_one(state, input_dim, cfg, device):
    p = cfg["surrogate"]["resnet_params"]
    m = SafetyResNet(input_dim=input_dim, width=p.get("width", 256), depth=p.get("depth", 4),
                     output_dim=1)
    m.load_state_dict(state)
    m.to(device).eval()
    return m


# ----------------------------------------------------------------------
# 套在现有代理外面
# ----------------------------------------------------------------------
class MetricOverride:
    """把若干个量的预测换成单训模型，其余列原样透传。"""

    def __init__(self, base, bundles: dict, device=None, verbose=True):
        self.base = base
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.heads = {}
        for metric, path in bundles.items():
            p = torch.load(path, map_location="cpu", weights_only=False)
            # 老版本（heel_override.py 保存的）没有 metric 字段，按传入的名字认
            got = p.get("metric", metric)
            assert got == metric, f"{path} is a {got} model, not {metric}"
            models = [_load_one(st, p["input_dim"], {"surrogate": {"resnet_params": {
                "width": p["width"], "depth": p["depth"]}}}, self.device) for st in p["states"]]
            # stack the ensemble once: one vmapped call replaces a per-member Python loop
            from torch.func import functional_call, stack_module_state, vmap

            _params, _bufs = stack_module_state(models)
            _params = {k: v.to(self.device) for k, v in _params.items()}
            _bufs = {k: v.to(self.device) for k, v in _bufs.items()}
            _proto = models[0]

            def _fwd(pp, bb, x, _proto=_proto):
                return functional_call(_proto, (pp, bb), (x,)).reshape(-1)

            self.heads[metric] = {
                "models": models,
                "stacked": vmap(_fwd, in_dims=(0, 0, None)),
                "params": _params,
                "bufs": _bufs,
                "x_mean": np.asarray(p["x_mean"], np.float32),
                "x_scale": np.asarray(p["x_scale"], np.float32),
                "y_mean": float(np.ravel(p["y_mean"])[0]),
                "y_scale": float(np.ravel(p["y_scale"])[0]),
                "col": METRICS.index(metric),
            }
        if verbose:
            print(f"  [override] {sorted(self.heads)} 用单训模型，其余列走 base")

    def _one(self, metric, X):
        h = self.heads[metric]
        Xs = ((X - h["x_mean"]) / h["x_scale"]).astype(np.float32)
        n = Xs.shape[0]
        # pad to a fixed multiple so the result cannot depend on how many rows arrived together
        pad = (-n) % 256
        if pad:
            Xs = np.concatenate([Xs, np.repeat(Xs[-1:], pad, axis=0)], axis=0)
        with torch.inference_mode():
            t = torch.tensor(Xs, device=self.device)
            out = h["stacked"](h["params"], h["bufs"], t).mean(dim=0)[:n]
        return out.cpu().numpy() * h["y_scale"] + h["y_mean"]

    def predict(self, X):
        X = np.asarray(X, np.float32)
        out = np.array(self.base.predict(X), dtype=np.float32, copy=True)
        if out.ndim == 1:
            out = out.reshape(1, -1)
        for metric, h in self.heads.items():
            out[:, h["col"]] = self._one(metric, X)
        return out

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=METRICS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.train:
        train_metric(a.train, tuple(a.seeds), a.epochs, a.out)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
