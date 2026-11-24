"""small_surrogate.py - 用"小代理"替换整张代理：五个量各一条 128 维 + 残差块的小网络。

训练在 work/new_interface/small_res.py，产出 w_<metric>_b3s0.pt（含 state / scaler / 结构参数）。
这里只负责加载和拼成一个和 base 同接口的对象（.predict(X) -> (N,5)）。

用法（在 top3_plan.py 里）：
  --small-dir work/new_interface/out --small-tag b3s0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

METRICS = ["gm", "maxsfp", "maxbmp", "trim", "heel"]


class Block(nn.Module):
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
    def __init__(self, input_dim, width=128, hidden=256, blocks=2, output_dim=1, dropout_rate=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.Sequential(*[Block(width, hidden, dropout_rate) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, output_dim))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def load_one(path, device):
    p = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallResNet(p["input_dim"], width=p["width"], hidden=p["hidden"],
                        blocks=p["blocks"], output_dim=1)
    model.load_state_dict(p["state"])
    model.to(device).eval()
    return {
        "model": model,
        "x_mean": np.asarray(p["x_mean"], np.float32),
        "x_scale": np.asarray(p["x_scale"], np.float32),
        "y_mean": float(np.ravel(p["y_mean"])[0]),
        "y_scale": float(np.ravel(p["y_scale"])[0]),
        "metric": p.get("metric"),
    }


class SmallSurrogate:
    """五个单任务小模型拼成的代理，接口与交付的多任务代理一致（只要 .predict）。"""

    def __init__(self, base, paths: dict, device=None, verbose=True):
        self.base = base
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.heads = {m: load_one(paths[m], self.device) for m in METRICS if m in paths}
        missing = [m for m in METRICS if m not in self.heads]
        if missing:
            raise SystemExit(f"缺少这些量的模型：{missing}")
        # 五个网络结构相同、只有权重不同，所以把它们叠成一份"一批五套权重"，一次前向算完。
        # 逐个网络调用时每次都要等主机，batch=78 时一次 8.5 ms，五路合批后约 2.5 ms。
        self._stack = None
        try:
            from torch.func import functional_call, stack_module_state, vmap
            models = [self.heads[m]["model"] for m in METRICS]
            params, buffers = stack_module_state(models)
            self._template = models[0]
            self._make_fwd = functional_call
            self._batched = vmap(
                lambda p, b, x: functional_call(self._template, (p, b), (x,)),
                in_dims=(0, 0, 0),
            )
            self._params, self._buffers = params, buffers
            self._stack = True
        except Exception as exc:  # 老版本 torch 没有 torch.func 时退回逐个调用
            print(f"  [small] vmap 合批不可用（{exc}），改为逐个调用")
        if verbose:
            n = sum(sum(t.numel() for t in h["model"].parameters()) for h in self.heads.values())
            print(f"  [small] 五个单任务模型，总参数 {n:,}（{len(self.heads)} 个文件）")

    def _one(self, metric, X):
        h = self.heads[metric]
        Xs = ((X - h["x_mean"]) / h["x_scale"]).astype(np.float32)
        with torch.inference_mode():
            out = h["model"](torch.tensor(Xs, device=self.device)).cpu().numpy()[:, 0]
        return out * h["y_scale"] + h["y_mean"]

    def predict(self, X):
        """五个量一次前向算完，只回一次主机。

        每个决策步要评估几十个候选动作，五路各自调用就是五次 GPU 往返；这里把五套权重叠起来，
        用一次 vmap 前向算完全部五个量。
        """
        X = np.asarray(X, np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if not self._stack:
            out = np.zeros((X.shape[0], len(METRICS)), dtype=np.float32)
            for i, m in enumerate(METRICS):
                out[:, i] = self._one(m, X)
            return out
        xs, ys, yb = [], [], []
        for m in METRICS:
            h = self.heads[m]
            xs.append(((X - h["x_mean"]) / h["x_scale"]).astype(np.float32))
            ys.append(h["y_scale"])
            yb.append(h["y_mean"])
        with torch.inference_mode():
            batch = torch.as_tensor(np.stack(xs), device=self.device)
            out = self._batched(self._params, self._buffers, batch).squeeze(-1)   # (5, N)
            out = out * torch.as_tensor(ys, device=self.device).unsqueeze(1) \
                + torch.as_tensor(yb, device=self.device).unsqueeze(1)
            return out.t().contiguous().cpu().numpy().astype(np.float32, copy=False)

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)


def resolve_paths(directory, tag="b3s0"):
    d = Path(directory)
    paths = {}
    for m in METRICS:
        p = d / f"w_{m}_{tag}.pt"
        if p.exists():
            paths[m] = p
    return paths
