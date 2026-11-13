"""small_res.py - 按导师意见做的小代理：128 维 + 两个残差块、块内 FNN 256，单指标训练。

对比三个臂，数据/切分/种子/损失/优化器完全相同，只换网络：
  A 现状单任务   SafetyResNet  width=256 depth=4          （之前的 heel 单任务基线）
  B 小模型       SmallResNet   128 维 + 2 个残差块(block 内 256)
  C 参照         交付的 finetuned 集成（不可比，只标定"生产模型什么水平"）

用法：
  python work/new_interface/small_res.py                      # heel，seed 0
  python work/new_interface/small_res.py --metric gm --seeds 0 1
  python work/new_interface/small_res.py --epochs 60          # 快速看趋势
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_surrogate import SafetyResNet, build_scheduler          # noqa: E402
from heel_only import load_data, BandHuber, heel_metrics, METRICS  # noqa: E402


# ----------------------------------------------------------------------
# 小模型：(23 -> 128) 两个残差块，块内 128 -> 256 -> 128
# ----------------------------------------------------------------------
class Block(nn.Module):
    """残差块：先升到 256 再降回 128，跳连在 128 维上相加。"""

    def __init__(self, width=128, hidden=256, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, width)
        self.norm2 = nn.LayerNorm(width)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.act(self.norm1(self.fc1(x)))
        h = self.drop(h)
        return self.act(self.norm2(self.fc2(h)) + x)


class SmallResNet(nn.Module):
    def __init__(self, input_dim, width=128, hidden=256, blocks=2,
                 output_dim=1, dropout_rate=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.blocks = nn.Sequential(
            *[Block(width, hidden, dropout_rate) for _ in range(blocks)]
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, output_dim))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


TAIL_WEIGHT = None                                   # --tail-weight 会覆盖
SIZE = {"width": 128, "hidden": 256, "blocks": 2}   # --width/--hidden/--blocks 会覆盖


def build(kind, input_dim, output_dim, cfg):
    p = cfg["surrogate"]["resnet_params"]
    if kind == "small":
        return SmallResNet(input_dim, width=SIZE["width"], hidden=SIZE["hidden"],
                           blocks=SIZE["blocks"], output_dim=output_dim,
                           dropout_rate=p.get("dropout_rate", 0.10))
    return SafetyResNet(input_dim=input_dim, width=p.get("width", 256),
                        depth=p.get("depth", 4), output_dim=output_dim,
                        dropout_rate=p.get("dropout_rate", 0.10))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------
# 训练（与 heel_only.train_arm 同流程，只把模型换成工厂）
# ----------------------------------------------------------------------
def train_model(kind, X_fit, y_fit, X_es, y_es, out_dim, y_mean, y_scale,
                cfg, seed, lim, device, epochs):
    p = cfg["surrogate"]["resnet_params"]
    epochs = int(epochs or p.get("epochs", 400))
    bs = int(p.get("batch_size", 1024))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build(kind, X_fit.shape[1], out_dim, cfg).to(device)
    opt = optim.AdamW(model.parameters(), lr=p.get("lr", 5e-4),
                      weight_decay=p.get("weight_decay", 1e-3))
    steps = math.ceil(len(X_fit) / bs)
    total = epochs * steps
    sched = build_scheduler(opt, min(5 * steps, max(1, total // 10)), total)
    tw = TAIL_WEIGHT if TAIL_WEIGHT is not None else p.get("tail_weight", 4.0)
    crit = BandHuber(y_mean, y_scale, lim, tw, (0,)).to(device)

    # 整个训练集搬进显存（160k×23 只有 15 MB），逐批切片即可。
    # 用 DataLoader 走 CPU 时每个 epoch 要 2.8 s，全在等小批量拷贝；搬到卡上是数量级差别。
    Xf = torch.as_tensor(X_fit, device=device)
    Yf = torch.as_tensor(y_fit, device=device)
    Xe = torch.as_tensor(X_es, device=device)
    Ye = torch.as_tensor(y_es, device=device)
    n_tr = Xf.shape[0]

    best, wait, best_state, clip = float("inf"), 0, None, p.get("grad_clip", 1.0)
    patience = int(p.get("early_stopping_patience", 40))
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            j = perm[i:i + bs]
            bx, by = Xf[j], Yf[j]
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
            for i in range(0, Xe.shape[0], bs):
                bx, by = Xe[i:i + bs], Ye[i:i + bs]
                tot += crit(model(bx), by).item() * bx.shape[0]
                n += bx.shape[0]
        v = tot / max(1, n)
        if v < best - 1e-6:
            best, wait, best_state = v, 0, {k: t.detach().clone()
                                            for k, t in model.state_dict().items()}
        else:
            wait += 1
        if (ep + 1) % 20 == 0:
            print(f"    [{kind}] ep {ep+1:3d} val={v:.6f} best={best:.6f} "
                  f"wait={wait} {time.time()-t0:.0f}s", flush=True)
        if wait >= patience:
            print(f"    [{kind}] 早停 ep {ep+1}（{time.time()-t0:.0f}s）", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="heel", choices=METRICS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--arms", nargs="+", default=["big", "small"], choices=["big", "small"])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--tag", default=None, help="arm 名字后缀，便于区分不同尺寸")
    ap.add_argument("--tail-weight", type=float, default=None,
                    help="风险带加权倍数；1.0 = 不加权（均匀 Huber），用来检验加权本身有没有用")
    ap.add_argument("--limit", type=float, default=None,
                    help="覆盖接受限（默认取 config 的 safety.*_max）。heel/trim 的实际限是 ±2.0，"
                         "而 config 里写的是 ±1.5，风险带阈值 0.8*limit 差别很大")
    ap.add_argument("--clean", action="store_true", help="use the *_clean.parquet datasets")
    ap.add_argument("--extra", default=None,
                    help="额外数据集，形如 name:repeat,name:repeat，例如 dataset_enhanced.parquet:6")
    ap.add_argument("--save", default=None, help="保存单个模型权重到这个路径")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.clean:
        import heel_only
        heel_only.DATA_SUFFIX = "_clean"

    SIZE.update(width=args.width, hidden=args.hidden, blocks=args.blocks)
    global TAIL_WEIGHT
    TAIL_WEIGHT = args.tail_weight
    cfg = yaml.safe_load((ROOT / "config_ver1.yaml").read_text(encoding="utf-8"))
    if args.extra:
        cfg.setdefault("dataset", {})["extra_sets"] = [
            (name, int(rep)) for name, rep in (kv.split(":") for kv in args.extra.split(","))
        ]
        print(f"[data] extra sets: {cfg['dataset']['extra_sets']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    col = METRICS.index(args.metric)
    # gm 的风险侧是下限（过低危险），其余四个量的风险侧是上限
    _k = "gm_min" if args.metric == "gm" else f"{args.metric}_max"
    lim = float(cfg["safety"][_k]) if args.limit is None else float(args.limit)
    print(f"[dev] {device} | metric={args.metric} 限 ±{lim} | 臂={args.arms}")

    X, y = load_data(cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    xs = StandardScaler().fit(X_tr)
    X_tr_s = xs.transform(X_tr).astype(np.float32)
    X_te_s = xs.transform(X_te).astype(np.float32)
    idx_fit, idx_es = train_test_split(np.arange(len(X_tr_s)), test_size=0.15, random_state=42)

    out = {"metric": args.metric, "limit": lim, "seeds": args.seeds,
           "band_threshold": 0.8 * lim, "arms": {}}

    for seed in args.seeds:
        ys1 = StandardScaler().fit(y_tr[:, [col]])
        y_fit = ys1.transform(y_tr[idx_fit][:, [col]]).astype(np.float32)
        y_es = ys1.transform(y_tr[idx_es][:, [col]]).astype(np.float32)

        for kind in args.arms:
            print(f"\n=== {kind} seed={seed} ===", flush=True)
            m, best, secs = train_model(kind, X_tr_s[idx_fit], y_fit, X_tr_s[idx_es], y_es,
                                        1, ys1.mean_, ys1.scale_, cfg, seed, lim,
                                        device, args.epochs)
            with torch.no_grad():
                p = m(torch.tensor(X_te_s, device=device)).cpu().numpy()[:, 0]
            p = p * ys1.scale_[0] + ys1.mean_[0]
            # 固定用真实接受限 ±2.0 分带评估，这样不同 lim 的臂之间可直接比较
            r = heel_metrics(p, y_te[:, col], 1.6)
            r["err_at_1.9"] = float(np.abs(p[np.abs(y_te[:, col]) > 1.9]
                                           - y_te[np.abs(y_te[:, col]) > 1.9, col]).mean()) \
                if (np.abs(y_te[:, col]) > 1.9).sum() > 20 else None
            r["n_over_1.9"] = int((np.abs(y_te[:, col]) > 1.9).sum())
            r.update({"params": n_params(m), "train_secs": round(secs, 1),
                      "val_loss": round(best, 6)})
            name = f"{kind}{('_' + args.tag) if args.tag else ''}_{args.metric}_seed{seed}"
            if args.save:
                sp = Path(args.save)
                sp.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state": m.state_dict(), "x_mean": xs.mean_, "x_scale": xs.scale_,
                            "y_mean": ys1.mean_, "y_scale": ys1.scale_,
                            "input_dim": X_tr_s.shape[1], "metric": args.metric,
                            "width": SIZE["width"], "hidden": SIZE["hidden"],
                            "blocks": SIZE["blocks"]}, sp)
            out["arms"][name] = r
            print(f"    {kind}: params={r['params']:,} mae={r['mae']:.4f} "
                  f"p95={r['p95']:.4f} p99={r['p99']:.4f} bias={r['bias']:+.4f} "
                  f"({secs:.0f}s)", flush=True)

    dst = Path(args.out) if args.out else \
        ROOT / "work" / "new_interface" / "out" / f"small_res_{args.metric}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{args.metric}: 小模型 vs 现状单任务（holdout 全部 / 风险带）")
    print(f"{'arm':<22}{'params':>9}{'MAE':>9}{'p95':>9}{'p99':>9}{'bias':>9}{'bandMAE':>9}{'bandP95':>9}")
    for k, v in out["arms"].items():
        print(f"{k:<22}{v['params']:>9,}{v['mae']:>9.4f}{v['p95']:>9.4f}{v['p99']:>9.4f}"
              f"{v['bias']:>+9.4f}{v.get('band_mae', float('nan')):>9.4f}"
              f"{v.get('band_p95', float('nan')):>9.4f}")
    print(f"\n写入 {dst}")


if __name__ == "__main__":
    main()
