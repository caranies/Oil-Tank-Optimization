import real_sim_eval as _rse


def _rse_spans(bounds):
    return _rse.spans_from_bounds(bounds)


def _rse_violations(metrics, bounds, spans):
    return _rse._violations(metrics, bounds, spans)

"""
test_evaluate_tail.py
- GPU + CPU 并发优化 + GA + coarse-to-fine beam search repair
- 支持 guidance 和 hybrid 两种模式
- GA evaluate 与 test_loading 动作选择一致
- beam search repair 采用 coarse-to-fine
- 后处理精修：progress-aware refinement + backward_repair
"""
import os
import shutil  # archive_real_confirmed：把真机 ρ=1 的轨迹复制到独立目录
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import sklearn  # noqa: F401
except ImportError:
    pass
try:
    import scipy  # noqa: F401
except ImportError:
    pass
try:
    import xgboost  # noqa: F401
except ImportError:
    pass

import argparse
import csv
import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from tqdm import tqdm

from rl_env_hybrid import (
    TankerLoadingEnv,
    compute_state_dim,
    compute_action_dim,
    build_stage_plan,
)
from train_rl import GaussianPolicy


# --------------------------------------------------------------------------------------------------------------
# top-k persistence
# --------------------------------------------------------------------------------------------------------------

def save_topk(path, sequences, metrics=None, limit=None):
    """Write the top-k sequences so a later run can reuse them.

    The file is a plain list of sequences, each a list of `[tank, stage]` pairs, in the order they are to be executed.
    `metrics`, when given, is a parallel list of dicts and is stored beside them under `_metrics`, which readers that
    only want the sequences can ignore. Ordered best first; `limit` truncates.
    """
    out = []
    for i, seq in enumerate(sequences):
        if limit is not None and i >= int(limit):
            break
        out.append([[int(t), int(s)] for t, s in seq])
    payload = out
    if metrics is not None:
        payload = {"sequences": out, "metrics": list(metrics)[:len(out)]}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return p


def load_topk(path):
    """Read what `save_topk` wrote, accepting either the bare list or the wrapped form."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    seqs = data.get("sequences") if isinstance(data, dict) else data
    out = []
    for seq in seqs or []:
        out.append([(int(t), int(s)) for t, s in seq])
    return out


def merge_topk(old, new, limit):
    """Union of two top-k lists, earlier entries first so a tie cannot displace established evidence."""
    seen, out = set(), []
    for seq in list(old) + list(new):
        key = tuple((int(t), int(s)) for t, s in seq)
        if key in seen:
            continue
        seen.add(key)
        out.append([(int(t), int(s)) for t, s in seq])
        if len(out) >= int(limit):
            break
    return out


def is_degenerate_reading(metrics):
    """The service's own failure signature, as observed: zero bending moment, or a negative metacentric height.

    A loaded vessel can produce neither. When this appears the row is a failed measurement, so it is counted separately
    instead of being judged as a violation or accepted as a pass.
    """
    return (float(metrics.get("maxbmp", 0.0)) == 0.0
            or float(metrics.get("gm", 0.0)) < 0.0)

from train_surrogate import SafetyResNet

try:
    from train_surrogate import FNN
except ImportError:
    FNN = None

try:
    from torch.func import stack_module_state, functional_call  # noqa: F401
    _HAS_TORCH_FUNC = True
except ImportError:
    _HAS_TORCH_FUNC = False

torch.set_float32_matmul_precision("high")

if torch.cuda.is_available():
    # Reproducibility. `benchmark = True` makes cuDNN pick a convolution algorithm by timing, which
    # differs between processes, and TF32 widens the arithmetic; the search selects actions by an
    # argmax over scores that are often within that noise, so the same seed returned different plans
    # (schedules_rho0 against schedules_c2 on seeds 1 and 2, identical config). See
    # fix_search_determinism.py.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

try:
    torch.set_num_threads(1)
except Exception:
    pass
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass


# ============================================================
# 全局动作选择模式
# ============================================================
ACTION_MODE = "hybrid"
HYBRID_GUIDANCE_WEIGHT = 3.0


def set_action_mode(mode, weight=0.3):
    global ACTION_MODE, HYBRID_GUIDANCE_WEIGHT
    mode = str(mode).lower()
    if mode not in ("guidance", "hybrid"):
        raise ValueError(f"Unknown action mode: {mode}")
    ACTION_MODE = mode
    HYBRID_GUIDANCE_WEIGHT = float(weight)
    print(f"[ACTION MODE] mode={ACTION_MODE}, weight={HYBRID_GUIDANCE_WEIGHT}")


# ============================================================
# Utility
# ============================================================
def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj


def repair_sequence(seq, n_oil=None, n_stages=None, stage_counts=None):
    """Turn any pair list into a legal order.

    `stage_counts` gives the per-tank number of stages (a tank loaded to a target below the full
    load needs fewer), while the older `n_stages` keeps the uniform behaviour for callers that
    still think in a fixed three steps per tank.
    """
    def cap(tank):
        if stage_counts is not None:
            return int(stage_counts[tank]) if 0 <= tank < len(stage_counts) else 0
        return n_stages

    counters = {}
    repaired = []
    for item in seq:
        try:
            tank = int(item[0])
        except (TypeError, ValueError, IndexError):
            continue
        if n_oil is not None and (tank < 0 or tank >= n_oil):
            continue
        count = counters.get(tank, 0)
        limit = cap(tank)
        if limit is not None and count >= limit:
            continue
        repaired.append((tank, count))
        counters[tank] = count + 1
    if n_oil is not None and (n_stages is not None or stage_counts is not None):
        for tank in range(n_oil):
            c = counters.get(tank, 0)
            limit = cap(tank)
            if limit is None:
                continue
            while c < limit:
                repaired.append((tank, c))
                c += 1
    return repaired


def generate_legal_sequence(n_o, tanks=None, stage_counts=None):
    """生成一条合法序列。

    tanks：可选，参与装载的油舱编号列表。给定时只对这些舱生成操作，其余舱
    保持初始充满率（不参与装载）。用于**规模实验**：企业只提供一个船型接口
    （n_oil=10 固定），因此通过限制参与装载的舱数来改变实例规模；状态维数与
    代理输入维数不变（未激活的舱只是不产生操作），同一个 actor/代理可直接复用。
    """
    active = np.arange(n_o, dtype=np.int16) if tanks is None else np.asarray(
        tanks, dtype=np.int16)
    counters = np.zeros(n_o, dtype=np.int8)
    seq = []
    # 每个活跃舱贡献 stage_counts[t] 个阶段操作；顺序随机，但同一舱的阶段保持递增。
    # 不传 stage_counts 时退回"每舱 3 段"，即满载的旧行为。
    if stage_counts is None:
        counts = np.full(n_o, 3, dtype=np.int16)
    else:
        counts = np.asarray(stage_counts, dtype=np.int16)
        if len(counts) != n_o:
            raise ValueError(f"stage_counts 需要 {n_o} 个，收到 {len(counts)} 个")
    operations = np.repeat(active, counts[active])
    np.random.shuffle(operations)
    for tank in operations:
        stage = counters[tank]
        seq.append((int(tank), int(stage)))
        counters[tank] += 1
    return seq


# ============================================================
# Beam search repair
# ============================================================
def _state_violation_from_pred(env, pred):
    gm, maxsfp, maxbmp, trim, heel = pred
    values = {'trim': trim, 'heel': heel, 'gm': gm,
              'maxsfp': maxsfp, 'maxbmp': maxbmp}
    total = 0.0
    is_safe = True
    for name, val in values.items():
        lo = getattr(env, f'{name}_min')
        hi = getattr(env, f'{name}_max')
        span = env.nominal_span[name]
        if name == 'gm':
            v = max(0.0, lo - val) / span
        else:
            v = (max(0.0, lo - val) + max(0.0, val - hi)) / span
        total += v
        if val < lo - 1e-9 or val > hi + 1e-9:
            is_safe = False
    return total, is_safe


def _build_action_options(levels, candidate_tanks, num_levels, level_indices=None):
    if level_indices is None:
        level_indices = list(range(len(levels)))
    options = []
    for tank in candidate_tanks:
        for level_idx in level_indices:
            for direction in (0, 1):
                options.append((tank, level_idx, direction))
    return options


def _beam_step(env, levels, candidate_tanks, beam, level_indices, depth,
               beam_width, total_budget, allow_cross_zero=False,
               force_same_direction=False, action_options=None):
    n_levels = env.num_levels
    surrogate = env.surrogate
    if action_options is None:
        action_options = _build_action_options(
            levels, candidate_tanks, n_levels, level_indices)
    if not action_options:
        return None, beam

    for _ in range(depth):
        cand_records = []
        for p_idx, (bf, ot, net, tm, _seq) in enumerate(beam):
            for (tank, level_idx, direction) in action_options:
                delta = levels[level_idx] * (1 if direction == 0 else -1)
                new_val = bf[tank] + delta
                if new_val < 0.0 or new_val > 1.0:
                    continue
                moved = abs(new_val - bf[tank])
                if moved <= 1e-6:
                    continue
                if ot + moved > total_budget + 1e-6:
                    continue
                if (env.max_tank_total_moved_per_phase > 0
                        and tm[tank] + moved >
                        env.max_tank_total_moved_per_phase + 1e-6):
                    continue
                net_old = net[tank]
                if force_same_direction:
                    if net_old > 1e-9 and direction == 1:
                        continue
                    if net_old < -1e-9 and direction == 0:
                        continue
                net_new = net_old + delta
                if not allow_cross_zero:
                    if net_old > 1e-9 and net_new < -1e-9:
                        continue
                    if net_old < -1e-9 and net_new > 1e-9:
                        continue
                new_bf = bf.copy()
                new_bf[tank] = new_val
                new_net = net.copy()
                new_net[tank] = net_new
                new_tm = tm.copy()
                new_tm[tank] = tm[tank] + moved
                cand_records.append(
                    (p_idx, tank, level_idx, direction,
                     new_bf, ot + moved, new_net, new_tm)
                )
        if not cand_records:
            return None, beam
        X = np.zeros((len(cand_records), env.n_o + env.n_b), dtype=np.float32)
        for i, rec in enumerate(cand_records):
            X[i] = np.concatenate([env.oil_fill, rec[4]])
        preds = surrogate.predict(X)
        next_beam = []
        for i, pred in enumerate(preds):
            total_viol, is_safe = _state_violation_from_pred(env, pred)
            (p_idx, tank, level_idx, direction,
             new_bf, new_total, new_net, new_tm) = cand_records[i]
            new_seq = beam[p_idx][4] + [(tank, level_idx, direction)]
            if is_safe:
                return [t * 2 * n_levels + d * n_levels + l
                        for (t, l, d) in new_seq], None
            next_beam.append(
                (new_bf, new_total, new_net, new_tm, new_seq, total_viol))
        next_beam.sort(key=lambda x: x[5])
        beam = [(bf, ot, net, tm, seq)
                for bf, ot, net, tm, seq, _v in next_beam[:beam_width]]
    return None, beam


def _best_beam_violation(env, beam):
    if not beam:
        return np.inf
    X = np.zeros((len(beam), env.n_o + env.n_b), dtype=np.float32)
    for i, (bf, _, _, _, _) in enumerate(beam):
        X[i] = np.concatenate([env.oil_fill, bf])
    preds = env.surrogate.predict(X)
    best = np.inf
    for pred in preds:
        v, _ = _state_violation_from_pred(env, pred)
        if v < best:
            best = v
    return best


def beam_search_repair(env, config, candidate_tanks=None,
                       max_depth=20, beam_width=8,
                       allow_budget_relax=1.5, coarse_to_fine=True):
    if candidate_tanks is None:
        candidate_tanks = sorted(env.used_tanks)
    tank_limit = env.tank_limit
    if len(candidate_tanks) < tank_limit:
        mask = env.get_action_mask()
        if np.any(mask):
            guidance = env.get_first_tank_guidance(mask)
            if not np.isfinite(guidance).any():
                guidance = env._fallback_guidance(mask)
            if np.isfinite(guidance).any():
                order = np.argsort(-guidance)
                for a in order:
                    if not np.isfinite(guidance[a]):
                        continue
                    tank = int(a) // (2 * env.num_levels)
                    if tank not in candidate_tanks:
                        candidate_tanks.append(tank)
                    if len(candidate_tanks) >= tank_limit:
                        break
    if not candidate_tanks:
        return None
    levels = np.asarray(env.quantum_levels, dtype=np.float32)
    n_levels = env.num_levels
    total_budget = env.max_total_ballast_per_oil * allow_budget_relax
    init_ballast = env.ballast_fill.copy()
    init_total = env.oil_step_total_ballast
    init_net = env.tank_net_delta.copy()
    init_moved = env.tank_total_moved.copy()
    init_beam = [(init_ballast, init_total, init_net, init_moved, [])]
    if not coarse_to_fine or n_levels == 1:
        opts = _build_action_options(levels, candidate_tanks, n_levels, [0])
        actions, _ = _beam_step(env, levels, candidate_tanks, init_beam,
                                level_indices=[0], depth=max_depth,
                                beam_width=beam_width, total_budget=total_budget,
                                allow_cross_zero=True, force_same_direction=False,
                                action_options=opts)
        return actions
    depth_coarse = max(2, int(max_depth * 0.4))
    depth_medium = max(2, int(max_depth * 0.3))
    depth_fine = max(1, max_depth - depth_coarse - depth_medium)
    opts_coarse = _build_action_options(levels, candidate_tanks, n_levels, [0])
    actions, beam_after_coarse = _beam_step(
        env, levels, candidate_tanks, init_beam, level_indices=[0],
        depth=depth_coarse, beam_width=beam_width, total_budget=total_budget,
        allow_cross_zero=True, force_same_direction=False,
        action_options=opts_coarse)
    if actions is not None:
        return actions
    if beam_after_coarse is None:
        return None
    X = np.concatenate([env.oil_fill, init_ballast]).reshape(1, -1).astype(np.float32)
    init_pred = env.surrogate.predict(X)[0]
    init_viol, _ = _state_violation_from_pred(env, init_pred)
    best_after_coarse = _best_beam_violation(env, beam_after_coarse)
    if best_after_coarse > init_viol + 1e-3:
        beam_after_coarse = init_beam
    medium_levels = [1] if n_levels >= 2 else [0]
    opts_medium = _build_action_options(levels, candidate_tanks, n_levels, medium_levels)
    actions, beam_after_medium = _beam_step(
        env, levels, candidate_tanks, beam_after_coarse,
        level_indices=medium_levels, depth=depth_medium,
        beam_width=beam_width, total_budget=total_budget,
        allow_cross_zero=False, force_same_direction=True,
        action_options=opts_medium)
    if actions is not None:
        return actions
    if beam_after_medium is None:
        return None
    fine_levels = [n_levels - 1] if n_levels >= 2 else [0]
    opts_fine = _build_action_options(levels, candidate_tanks, n_levels, fine_levels)
    actions, _ = _beam_step(
        env, levels, candidate_tanks, beam_after_medium,
        level_indices=fine_levels, depth=depth_fine,
        beam_width=beam_width, total_budget=total_budget,
        allow_cross_zero=False, force_same_direction=True,
        action_options=opts_fine)
    return actions


# ============================================================
# 统一动作选择
# ============================================================
def choose_action(env, agent, state, mask, attempt_count=0):
    """统一动作选择入口。

    agent 可以为 None：在 ACTION_MODE=="guidance" 且当前有 guidance 分数时，
    纯启发式控制不需要任何策略网络（guidance 预热阶段即如此）。只有在需要
    策略动作却没有 agent 时才会报错。
    """
    # A hybrid mode with a non-positive weight uses no guidance at all, so the scores are not computed: doing so
    # costs a surrogate batch over every legal action per step and the result is multiplied by zero. The skip sits
    # before the retry fallback below, because that fallback would otherwise reintroduce guidance under a zero
    # weight - which is exactly what "pure policy" must not do.
    if (ACTION_MODE == "hybrid" and agent is not None
            and float(HYBRID_GUIDANCE_WEIGHT) <= 0.0):
        _a = agent.select_action(state, deterministic=True, action_mask=mask,
                                 guidance_scores=None, guidance_weight=0.0)
        return int(_a) if not isinstance(_a, tuple) else int(_a[0]), None, False

    guidance = env.get_first_tank_guidance(mask)
    has_guidance = np.isfinite(guidance).any()
    if not has_guidance:
        guidance = env._fallback_guidance(mask)
        has_guidance = np.isfinite(guidance).any()

    # ★ attempt 过多时强制用 guidance
    force_guidance = attempt_count >= 8
    want_guidance_only = (ACTION_MODE == "guidance") or force_guidance

    if want_guidance_only and has_guidance:
        action = int(np.argmax(guidance))
    else:
        if agent is None:
            if not has_guidance:
                # 没有可用的 guidance，也没有策略：退回一个合法动作
                valid = np.where(mask)[0]
                action = int(valid[0]) if len(valid) else 0
                return action, guidance, has_guidance
            raise RuntimeError(
                "choose_action 需要策略网络，但 agent=None。"
                "纯 guidance 请使用 ACTION_MODE=='guidance'"
                "（set_action_mode('guidance')）。"
            )
        action = agent.select_action(
            state, deterministic=True, action_mask=mask,
            guidance_scores=guidance,
            guidance_weight=(HYBRID_GUIDANCE_WEIGHT if has_guidance else 0.0),
        )
    return action, guidance, has_guidance


# ============================================================
# Fast GPU surrogate
# ============================================================
class FastFNNSurrogate:
    def __init__(self, fnn_models, scaler, y_scaler, device, compile_model=False):
        self.fnn_models = list(fnn_models)
        self.scaler = scaler
        self.y_scaler = y_scaler
        self.device = device
        self.compiled = False
        self.x_mean = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
        self.x_scale = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)
        self.y_mean = torch.as_tensor(y_scaler.mean_, dtype=torch.float32, device=device)
        self.y_scale = torch.as_tensor(y_scaler.scale_, dtype=torch.float32, device=device)
        for m in self.fnn_models:
            m.eval()
            m.to(device)
        self._n_models = len(self.fnn_models)
        self._stacked = False
        if self._n_models > 1 and _HAS_TORCH_FUNC:
            try:
                params, buffers = stack_module_state(self.fnn_models)
                self._template = self.fnn_models[0]
                self._stacked_params = params
                self._stacked_buffers = buffers
                self._stacked = True
                print(f"[surrogate] vmap-stacked {self._n_models} FNN(s)")
            except Exception as e:
                print(f"[surrogate] stack_module_state failed ({e})")
                self._stacked = False
        if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                self.fnn_models = [
                    torch.compile(m, mode="reduce-overhead", dynamic=True)
                    for m in self.fnn_models]
                self.compiled = True
            except Exception:
                pass

    def predict_tensor(self, X):
        if not torch.is_tensor(X):
            X_np = np.ascontiguousarray(X, dtype=np.float32)
            X_t = torch.from_numpy(X_np)
        else:
            X_t = X
        if X_t.device != self.device:
            X_t = X_t.to(self.device, non_blocking=True)
        with torch.inference_mode():
            X_scaled = (X_t - self.x_mean) / self.x_scale
            if self._stacked:
                def _fwd(params, buffers, x):
                    return functional_call(self._template, (params, buffers), (x,))
                preds = torch.vmap(_fwd, in_dims=(0, 0, None))(
                    self._stacked_params, self._stacked_buffers, X_scaled)
                pred_scaled = preds.mean(dim=0)
            elif self._n_models == 1:
                pred_scaled = self.fnn_models[0](X_scaled)
            else:
                pred_scaled = torch.stack(
                    [m(X_scaled) for m in self.fnn_models], dim=0).mean(dim=0)
            pred = pred_scaled * self.y_scale + self.y_mean
        return pred

    def predict(self, X):
        return self.predict_tensor(X).cpu().numpy()


class FixedBatchSurrogate:
    """Wrap a surrogate so predictions do not depend on the batch shape.

    Measured problem: the SafetyResNet ensemble is batched through torch.vmap,
    and its output for a given row changes with the batch size (batch 1 -> 2/5/13
    differs by ~3.8e-6; batch >= 32 differs by ~5.9e-3). The padding CONTENT makes
    no difference; only the size does. That made rollouts depend on how calls
    happened to be grouped, which is why a batched rollout could not reproduce a
    scalar one (guidance uses argmax, so a 5.9e-3 shift flips actions).

    Fix: always run the model on a CONSTANT number of rows, zero-padded, and slice
    off the answer. Verified: with a fixed size, the same row gives bit-identical
    predictions whether evaluated alone or inside a batch of 64/256.
    """

    def __init__(self, inner, batch_size=None):
        self.inner = inner
        self.batch_size = int(batch_size) if batch_size else 256
        # pass through anything callers may use
        for attr in ("device", "scaler", "y_scaler", "x_mean", "x_scale",
                     "y_mean", "y_scale", "n_models"):
            if hasattr(inner, attr):
                setattr(self, attr, getattr(inner, attr))

    def predict_tensor(self, X):
        return self.inner.predict_tensor(X)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        if n == 0:
            return np.zeros((0, 5), dtype=np.float32)
        B = self.batch_size
        out = []
        for s in range(0, n, B):
            chunk = X[s:s + B]
            m = len(chunk)
            if m < B:
                chunk = np.concatenate(
                    [chunk, np.zeros((B - m, X.shape[1]), dtype=np.float32)],
                    axis=0)
            out.append(np.asarray(self.inner.predict(chunk))[:m])
        return np.concatenate(out, axis=0)


def _resolve_surrogate_dir(config):
    base = Path(config["model_paths"]["surrogate"])
    use_ft = bool(config.get("surrogate", {}).get("use_finetuned", False))
    ft_dir = Path(config["model_paths"].get("surrogate_finetuned", base / "finetuned"))
    if use_ft and ft_dir.exists() and (ft_dir / "scaler.pkl").exists():
        return ft_dir, "finetuned"
    if (base / "scaler.pkl").exists():
        return base, "base"
    if ft_dir.exists() and (ft_dir / "scaler.pkl").exists():
        return ft_dir, "finetuned-fallback"
    raise FileNotFoundError(f"未找到 scaler.pkl：{base} 或 {ft_dir}")


def _load_fnn_ensemble(model_dir, config, device):
    input_dim = config["ship"]["n_oil"] + config["ship"]["n_ballast"]
    params = config["surrogate"].get("resnet_params", {})
    paths = sorted(model_dir.glob("safety_resnet_*.pth"))
    if not paths:
        single = model_dir / "safety_resnet.pth"
        if single.exists():
            paths = [single]
    models = []
    if paths:
        for p in paths:
            m = SafetyResNet(input_dim=input_dim,
                              width=params.get("width", 256),
                              depth=params.get("depth", 4),
                              output_dim=5, dropout_rate=0.0)
            m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            m.eval().to(device)
            models.append(m)
        print(f"[surrogate] loaded {len(models)} FNN(s)")
        return models
    if FNN is None:
        raise FileNotFoundError(f"未找到任何 FNN 权重: {model_dir}")
    fnn_cfg = config["surrogate"].get("fnn_params", {})
    m = FNN(input_dim=input_dim, hidden_sizes=fnn_cfg["hidden_sizes"],
            output_dim=5, dropout_rate=0.0)
    m.load_state_dict(torch.load(model_dir / "fnn_model.pth",
                                   map_location="cpu", weights_only=True))
    m.eval().to(device)
    return [m]


def load_fnn_surrogate(config):
    model_dir, source = _resolve_surrogate_dir(config)
    print(f"[surrogate] using dir: {model_dir} ({source})")
    scaler = joblib.load(model_dir / "scaler.pkl")
    y_scaler = joblib.load(model_dir / "y_scaler.pkl")
    use_gpu = config.get("rl", {}).get("use_gpu", False) and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    fnn_models = _load_fnn_ensemble(model_dir, config, device)
    compile_model = config.get("rl", {}).get("compile_inference", False)
    surrogate = FastFNNSurrogate(fnn_models=fnn_models, scaler=scaler,
                                  y_scaler=y_scaler, device=device,
                                  compile_model=compile_model)
    # 统一包一层固定批量：否则预测值会随"调用被如何分组"而变化（见
    # FixedBatchSurrogate 的说明），导致同一策略在不同评估路径下轨迹不一致。
    fs = config.get("surrogate", {}).get("fixed_batch_size", 256)
    if fs:
        surrogate = FixedBatchSurrogate(surrogate, batch_size=fs)
        print(f"[surrogate] fixed batch padding -> {surrogate.batch_size} "
              f"(deterministic across batch shapes)")
    print(f"Surrogate device: {device}")
    return surrogate, y_scaler


# ============================================================
# Optimized Actor
# ============================================================
class FastAgentWrapper:
    def __init__(self, actor, device, compile_model=False, config=None):
        self.actor = actor
        self.device = device
        self.actor.eval()
        self.compiled = False

        # ★ 与 train_rl.SACAgent 完全一致的 logits 尺度 EMA。
        # 训练时引导权重是 w_eff = base * EMA(std(logits))；此前本包装器虽然定义了
        # effective_guidance_weight，但 select_action **从未调用它**，而是直接加
        # 原始权重（run_experiments 默认 0.3），于是部署/评测路径用了固定 0.3、
        # 训练路径用了自适应 3.0·σ̂ —— 两者差约 10 倍且机制不同。这会让"论文里的
        # 自适应权重"在任何实验结果中都不生效。
        rl = (config or {}).get("rl", {})
        self.logit_std = float(rl.get("logit_std_init", 1.0))
        self._ls_momentum = float(rl.get("logit_std_momentum", 0.8))
        self._ls_every = max(1, int(rl.get("logit_std_update_every", 20)))
        self._ls_calls = 0

        if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
            try:
                self.actor = torch.compile(self.actor, mode="reduce-overhead", dynamic=True)
                self.compiled = True
            except Exception:
                pass

    def _states_to_tensor(self, states):
        states = np.asarray(states, dtype=np.float32)
        tensor = torch.from_numpy(states)
        if self.device.type == "cuda":
            tensor = tensor.to(self.device, non_blocking=True)
        else:
            tensor = tensor.to(self.device)
        return tensor

    def select_actions(self, states, action_masks=None, deterministic=True):
        states_t = self._states_to_tensor(states)
        if action_masks is not None:
            masks_np = np.asarray(action_masks, dtype=np.bool_)
            masks_t = torch.from_numpy(masks_np).to(self.device)
        else:
            masks_t = None
        with torch.inference_mode():
            logits = self.actor.forward(states_t)
            if masks_t is not None:
                logits = logits.masked_fill(~masks_t, float("-inf"))
            if deterministic:
                actions = torch.argmax(logits, dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1)
        return actions.cpu().numpy()

    def effective_guidance_weight(self, base_weight):
        """与 train_rl.SACAgent.effective_guidance_weight 同一条规则。

        返回 base_weight * EMA(logits std)。这样评测路径与训练路径对同一个
        base_weight 的解释一致（都是"logits std 的倍数"），而不是一边自适应、
        一边用固定原始值。
        """
        if base_weight <= 0:
            return 0.0
        return float(base_weight) * max(float(self.logit_std), 1e-3)

    def select_action(self, state, deterministic=True, action_mask=None,
                      guidance_scores=None, guidance_weight=0.0,
                      force_guidance=False):
        # force_guidance 必须在此支持：否则 evaluate_policy / 训练验证传进来的
        # force_guidance 会被静默忽略（Python 不会报错，因为原来是 **kwargs 之外
        # 的参数——之前它直接 TypeError 被上层吞掉），使"强制跟随 guidance"
        # 的课程式训练变成空操作。
        if force_guidance and guidance_scores is not None \
                and np.isfinite(guidance_scores).any():
            g = np.asarray(guidance_scores, dtype=np.float32)
            if action_mask is not None:
                g = np.where(np.asarray(action_mask, dtype=bool), g, -np.inf)
            if np.isfinite(g).any():
                return int(np.nanargmax(g))
        states_t = self._states_to_tensor(np.asarray(state, dtype=np.float32)[None, :])
        masks_t = None
        if action_mask is not None:
            masks_np = np.asarray(action_mask, dtype=np.bool_)[None, :]
            masks_t = torch.from_numpy(masks_np).to(self.device)
        with torch.inference_mode():
            logits = self.actor.forward(states_t)
            if masks_t is not None:
                logits = logits.masked_fill(~masks_t, float("-inf"))

            # 维护 logits 尺度 EMA（与训练端同规则、同样只取有限项）
            self._ls_calls += 1
            if self._ls_calls % self._ls_every == 0:
                try:
                    sel = logits[torch.isfinite(logits)]
                    if sel.numel() > 1:
                        cur = float(sel.std())
                        if np.isfinite(cur) and cur > 0.0:
                            m = self._ls_momentum
                            self.logit_std = m * self.logit_std + (1.0 - m) * cur
                except Exception:
                    pass  # 尺度估计是辅助量，异常不应影响动作选择

            if (guidance_weight > 0
                    and guidance_scores is not None
                    and np.isfinite(guidance_scores).any()):
                g = np.asarray(guidance_scores, dtype=np.float32)
                finite = np.isfinite(g)
                if finite.any():
                    g_clean = np.where(finite, g, np.nanmin(g[finite]) - 1.0)
                    g_clean = g_clean - g_clean.max()
                    denom = np.abs(g_clean).max() + 1e-6
                    g_norm = g_clean / denom
                    g_t = (torch.FloatTensor(g_norm).unsqueeze(0).to(logits.device))
                    # ★ 用自适应权重（此前直接加 guidance_weight，导致评测路径
                    #   恒用固定 0.3，与训练的自适应 3.0·σ̂ 不一致）
                    logits = logits + self.effective_guidance_weight(
                        guidance_weight) * g_t
            if torch.isinf(logits).all():
                return 0
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                action = torch.multinomial(probs, 1).squeeze(-1)
        return int(action.item())


def load_agent(config, model_path=None, future_horizon=None):
    """Load an actor, sizing it to the observation the config implies.

    `future_horizon` must be passed whenever it is not the config default, because the observation
    width depends on it: `future_horizon=3` gives 58 and `future_horizon=0` gives 52. Previously this
    used `compute_state_dim(config)` unconditionally, so a checkpoint trained at horizon 0 could never
    be loaded here -- it failed with an action-dimension mismatch that named the wrong quantity, and
    that is what blocked the horizon-0 ablation on 2026-10-15 (`runs/horizon0_train.log`).
    """
    if future_horizon is None:
        future_horizon = int(config.get("rl", {}).get("future_horizon", 3))
    state_dim = compute_state_dim(config, future_horizon=future_horizon)
    action_dim = compute_action_dim(config)
    actor = GaussianPolicy(state_dim, action_dim)
    if model_path is None:
        model_path = config["model_paths"]["rl_actor"]
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    try:
        actor.load_state_dict(state_dict)
    except RuntimeError as e:
        ckpt_dim = None
        for k in ("mean.weight", "mean.bias"):
            if isinstance(state_dict, dict) and k in state_dict:
                ckpt_dim = int(state_dict[k].shape[0])
                break
        raise RuntimeError(
            f"actor checkpoint does not match the current configuration: {model_path}\n"
            f"  configured state_dim={state_dim} at future_horizon={future_horizon}, "
            f"action_dim={action_dim}\n"
            f"  checkpoint output width={ckpt_dim}\n"
            f"  The usual causes are a changed step_levels or ballast count, or a changed "
            f"future_horizon: the observation is "
            f"{compute_state_dim(config, future_horizon=0)} wide at horizon 0 and "
            f"{compute_state_dim(config, future_horizon=3)} at horizon 3. Pass future_horizon= to "
            f"load_agent when the checkpoint was not trained at the configured horizon.\n"
            f"  Otherwise delete or rename the old checkpoint and retrain (do not use --resume-from)."
        ) from e
    actor.eval()
    use_gpu = config.get("rl", {}).get("use_gpu", False) and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    actor.to(device)
    compile_model = config.get("rl", {}).get("compile_inference", False)
    agent = FastAgentWrapper(actor=actor, device=device,
                             compile_model=compile_model, config=config)
    print(f"Actor device: {device}")
    return agent


# ============================================================
# Fast action mask
# ============================================================
def fast_get_action_mask(env):
    """GA / 评估用的加速掩码。

    与 TankerLoadingEnv.get_action_mask 的差异（有意为之，不是 bug）：
    本函数省略了 _apply_critical_constraints，即"接近安全边界时把可行动作
    收窄到最小移动档"这一步。因此二者在临界状态下可能不一致，
    GeneticAlgorithm.evaluate 里的 [MASK CHECK] 打印正是用来观测这种差异。
    训练（train_rl）与 evaluate_policy 使用 env.get_action_mask()（完整掩码），
    GA 搜索使用本函数（快速掩码）。如需三者严格一致，改为调用 env 版本，
    但会显著变慢。
    """

    n_b = env.n_b
    num_levels = env.num_levels
    action_size = env.action_size
    delta = getattr(env, "_opt_delta", None)
    if delta is None:
        levels = np.asarray(env.quantum_levels, dtype=np.float32)
        delta = np.concatenate([levels, -levels])
        sign = np.concatenate([np.ones(num_levels, dtype=np.float32),
                                -np.ones(num_levels, dtype=np.float32)])
        env._opt_delta = delta
        env._opt_sign = sign
    sign = env._opt_sign
    if env.oil_step_total_ballast >= env.max_total_ballast_per_oil:
        return np.zeros(action_size, dtype=bool)
    old = env.ballast_fill.astype(np.float32, copy=False)
    new = old[:, None] + delta[None, :]
    # 容差必须与 env._build_base_mask 一致：float32 下 0.9+0.1 = 1.0000001，
    # 严格比较会让向量化路径剔掉标量路径接受的动作（曾造成 7/925 状态不一致）。
    base_mask = (new >= -1e-6) & (new <= 1.0 + 1e-6)
    if len(env.used_tanks) >= env.tank_limit:
        tank_allowed = np.array(
            [tank in env.used_tanks for tank in range(n_b)], dtype=bool)
        base_mask &= tank_allowed[:, None]
    if not base_mask.any():
        return base_mask.reshape(-1)
    net = env.tank_net_delta
    total_moved = env.tank_total_moved

    def build_strict(apply_total_moved=True, apply_cumulative=True,
                     apply_same_dir=True, apply_anti_reverse=True):
        strict = base_mask.copy()
        if apply_total_moved and env.max_tank_total_moved_per_phase > 0:
            abs_delta = np.abs(delta)
            new_total = total_moved[:, None] + abs_delta[None, :]
            strict &= new_total <= env.max_tank_total_moved_per_phase + 1e-6
        if apply_cumulative and env.max_tank_cumulative_delta > 0:
            same_dir = (net[:, None] * sign[None, :]) > 0
            over_limit = np.abs(net)[:, None] >= env.max_tank_cumulative_delta
            strict &= ~(same_dir & over_limit)
        if (apply_same_dir and env.max_same_tank_same_dir > 0
                and env.prev_ballast_tank >= 0
                and env.last_ballast_direction != 0
                and env.same_tank_repeat >= env.max_same_tank_same_dir):
            tank = env.prev_ballast_tank
            for direction_idx in range(2):
                d_sign = 1 if direction_idx == 0 else -1
                if d_sign == env.last_ballast_direction:
                    strict[tank, direction_idx * num_levels:(direction_idx + 1) * num_levels] = False
        if apply_anti_reverse and env.anti_reverse_mask:
            reverse_block = (net[:, None] * sign[None, :]) < 0
            strict &= ~reverse_block
        return strict

    def _apply_critical(flat):
        """与 TankerLoadingEnv._apply_critical_constraints 保持一致的临界限档。

        之前这里是缺口：GA 用本函数（无临界限档）搜索，而 validation /
        test_loading / SAC rollout 用 env.get_action_mask()（有临界限档），
        导致"搜索报 0.9、评估只有 0.12"的虚假差距。现在两边规则一致。
        """
        levels = np.asarray(env.quantum_levels, dtype=np.float32)

        def _bound(name):
            return max(abs(getattr(env, f'{name}_min')),
                       abs(getattr(env, f'{name}_max')))

        is_critical = (
            env.maxsfp > 0.90 * env.maxsfp_max
            or env.maxbmp > 0.90 * env.maxbmp_max
            or env.gm < 5.0
            or env.gm > 15.0
            or abs(env.trim) > 0.9 * _bound('trim')
            or abs(env.heel) > 0.9 * _bound('heel')
        )
        if not is_critical:
            return flat

        # 与 env._apply_critical_constraints 一致：已越界（违规）时不限制档位，
        # 否则 agent 只能以 0.01 微调，既修不回来也拖长 episode。
        if not env.is_safe():
            return flat

        min_level = int(np.argmin(levels))
        m = flat.reshape(n_b, 2, num_levels).copy()
        for li in range(num_levels):
            if li != min_level:
                m[:, :, li] = False
        out = m.reshape(-1)
        return out if out.any() else flat

    def _apply_bad(flat):
        """与 TankerLoadingEnv._apply_bad_action_mask 一致。

        直接复用 env 的坏动作集合（只依赖状态，且 env 内已按状态缓存），
        保证 GA 搜索与 validation/训练用同一个掩码，不会再次产生
        "搜索口径 ≠ 评估口径"的偏差。
        """
        if not getattr(env, "bad_mask_enabled", False):
            return flat
        bad = env._bad_actions(flat)
        if not bad:
            return flat
        idx = np.where(flat.reshape(-1))[0]
        allowed = [int(a) for a in idx if int(a) not in bad]
        if not allowed:
            return flat
        out = np.zeros(action_size, dtype=bool)
        out[allowed] = True
        return out

    strict = build_strict()
    if strict.any():
        return _apply_bad(_apply_critical(strict.reshape(-1)))
    strict = build_strict(apply_same_dir=False)
    if strict.any():
        return _apply_bad(_apply_critical(strict.reshape(-1)))
    strict = build_strict(apply_same_dir=False, apply_cumulative=False)
    if strict.any():
        return _apply_bad(_apply_critical(strict.reshape(-1)))
    strict = build_strict(apply_same_dir=False, apply_cumulative=False,
                          apply_anti_reverse=False)
    if strict.any():
        return _apply_bad(_apply_critical(strict.reshape(-1)))
    return np.zeros(action_size, dtype=bool)


# ============================================================
# Progress-aware refinement
# ============================================================
def _env_state_violation(env):
    total = 0.0
    worst = 0.0
    for name in env.metric_order:
        v = env._metric_violation(name)
        total += v
        if v > worst:
            worst = v
    return total, worst


def rho_from_first_unsafe(first_unsafe, T):
    """The canonical definition of rho_safe, and the only implementation.

    rho_safe is the fraction of the T terminal-operation boundaries reached BEFORE safety was
    first lost: with j the index of the first boundary at which some variable left its interval,

        rho_safe = (j - 1) / T,   and rho_safe = 1 when no boundary is unsafe.

    It is latched: it does not recover when later boundaries are safe again, because the question it
    answers is how far the plan held safety rather than whether safety ever returned. It is not a
    feasibility indicator; feasibility is a separate binary test.

    Callers pass j, or None when no boundary was unsafe. A sentinel larger than T is also accepted and
    treated as None, because two callers already use T + 1 for that.

    Do not reimplement this. A second copy is how the search and the tables came to disagree.
    """
    if T is None or int(T) <= 0:
        return 0.0
    T = int(T)
    if first_unsafe is None:
        return 1.0
    j = int(first_unsafe)
    if j <= 0:
        # j = 0 or negative means no boundary was recorded, which for a completed trajectory
        # cannot happen; treat it as "nothing safe yet" rather than raising.
        return 0.0
    if j > T:
        return 1.0
    return (j - 1) / T


# Measured p95 of the surrogate error in the region plans occupy, from 20000 paired samples. A plan can only be
# certified against the service if every stage end keeps this much distance from each limit; a plan that sits closer
# is decided by the model rather than by the vessel. Used to score robustness independently of whether the controller
# was asked to settle for it, so the two judgements stay separate.
_ROBUST_EPS = {"gm": 0.06, "trim": 0.19, "heel": 0.43, "maxbmp": 0.80, "maxsfp": 1.11}


def _rollout_sequence(config, surrogate, seq, choose_fn=None, agent=None,
                      collect_checkpoints=True):
    """**唯一的**序列执行实现，供 GA 适应度与报告指标共用。

    背景：此前 `GeneticAlgorithm.evaluate` 和 `_run_sequence_for_progress`
    是两份独立实现的执行循环，两者在终止条件与违规累加位置上的差异导致同一
    条轨迹给出不同的 V_acc 与 rho_safe（实测 GA 的 V_acc 约是报告值的 1.6~1.7
    倍）。把执行收敛到这一处之后，"优化目标"与"报告结果"必然同源。

    返回 dict：
      rho_safe, V_acc, V_max, V_final, hard_failures, total_ballast, steps,
      first_unsafe_step, env
    违规只在**油阶段检查点**（env.current_step 增加）累加，与
    real_sim_eval.replay_schedule 同口径。
    """
    env = TankerLoadingEnv(config, surrogate)
    state = env.reset(seq)
    rl = config.get("rl", {})
    max_noop_steps = int(rl.get("max_noop_steps", 5))
    ga_cfg = config.get("ga", {})
    repair_max_depth = int(ga_cfg.get("repair_max_depth", 20))
    repair_beam_width = int(ga_cfg.get("repair_beam_width", 8))
    repair_budget_relax = float(ga_cfg.get("repair_budget_relax", 1.5))

    if choose_fn is None:
        # choose_action returns (action, guidance, has_guidance). Returning that tuple here handed a tuple to
        # env.step, which then failed inside _tank_of with "unsupported operand type(s) for //: 'tuple' and 'int'".
        # Any caller relying on the default hit it, so the unwrapping lives here rather than in each caller.
        def choose_fn(_env, _st, _mask):
            _action, _g, _h = choose_action(_env, agent, _st, _mask)
            return _action

    T = int(env.T)
    total_ballast = 0.0
    hard_failures = 0
    v_acc = 0.0
    v_max = 0.0
    steps = 0
    noop_streak = 0
    # bounds how many stages may be closed by force, so a pathological plan cannot loop
    forced_advances = 0
    last_safe_step = 0
    first_unsafe_step = -1   # -1 = no unsafe boundary recorded yet
    prev_cp = int(env.current_step)
    if collect_checkpoints:
        env._executed_checkpoints = []
        # stage ends, recorded where a stage actually ends rather than by watching is_safe()
        env._stage_ends = []

    def _snap():
        if not collect_checkpoints:
            return
        env._executed_checkpoints.append({
            "oil_fill": np.array(env.oil_fill, dtype=np.float64, copy=True),
            "ballast_fill": np.array(env.ballast_fill, dtype=np.float64, copy=True),
            "step": int(env.current_step),
            "metrics": {n: float(getattr(env, n)) for n in env.metric_order},
        })

    done = False
    for _ in range(int(1e6)):
        if done:
            break
        if env.phase == 1 and env.current_step >= T:
            break
        if env.phase == 0:
            # Only stop once this operation's adjustments are done. `current_step` reaches T on the
            # last operation's oil load, so breaking on that alone would skip the adjustment for the
            # final operation and take the terminal measurement in a post-load, pre-adjustment state
            # that no checkpoint tests. The break happens below, after the adjustment. When phase 0
            # is entered with current_step already at T -- which the environment does to repair an
            # unsafe final state -- the adjustment still runs, so the terminal state is judged the
            # same way as every other checkpoint.
            pass
        if env.phase == 0:
            v_tot_here, v_wor_here = _env_state_violation(env)
            # A stage may end only if the state is inside the limits AND, when a margin is required, far enough
            # inside to be certifiable. This branch is the one that actually advances the phase - it sets
            # `env.phase = 1` below - so the environment's own gate never sees this decision. That is why tightening
            # `is_safe` alone changed nothing: thirty stage ends were still recorded, at the same ballast, for every
            # margin setting tried. `env.is_safe` is consulted here so the requirement has one definition.
            safe_here = v_wor_here <= 1e-12 and env.is_safe()
            if safe_here:
                # The checkpoint for the operation just finished: its ballast adjustments are
                # done and the next operation's oil has not been loaded. It is recorded here
                # rather than in the phase-1 branch, because that branch runs on loading the oil
                # and therefore sees the post-load, pre-adjustment state, which is the state that
                # made the operation unsafe in the first place.
                if env.current_step > 0:
                    _cp_step = int(env.current_step)
                    v_tot_cp, v_wor_cp = _env_state_violation(env)
                    # charged here: this is a stage end, so its numbers are what the accounting is about
                    v_acc += v_tot_cp
                    v_max = max(v_max, v_wor_cp)
                    if collect_checkpoints:
                        _snap()
                        env._stage_ends.append({
                            "step": _cp_step,
                            "oil_fill": np.array(env.oil_fill, dtype=np.float64, copy=True),
                            "ballast_fill": np.array(env.ballast_fill, dtype=np.float64, copy=True),
                            "metrics": {n: float(getattr(env, n)) for n in env.metric_order},
                            "failed": False,
                        })
                    # the verdict must come from the violation measure, not from env.is_safe():
                    # that call is what selected this branch, so testing it again would make the
                    # unsafe case unreachable and no checkpoint would ever latch
                    if first_unsafe_step >= 0:
                        pass                       # already latched at an earlier operation
                    elif v_tot_here > 1e-12:
                        first_unsafe_step = _cp_step
                    else:
                        last_safe_step = _cp_step
                # Every operation is now complete: its cargo is aboard, its adjustments are done and
                # its checkpoint is recorded. Only now is it correct to stop.
                if env.current_step >= T:
                    break
                env.phase = 1
                continue
            mask = fast_get_action_mask(env)
            if not np.any(mask):
                hard_failures += 1
                forced_advances += 1
                # Close this stage and carry on. The oil is aboard but cannot be secured, so this is that stage's end,
                # and it is recorded as such - flagged `failed` - rather than terminating the whole rollout. Aborting
                # here used to leave `current_step` at 30 with no stage-30 checkpoint, which made a deadlocked final
                # stage indistinguishable from a clean one.
                if env.current_step > 0:
                    _cp_step = int(env.current_step)
                    _vt, _vw = _env_state_violation(env)
                    if collect_checkpoints:
                        _snap()
                        env._stage_ends.append({
                            "step": _cp_step,
                            "oil_fill": np.array(env.oil_fill, dtype=np.float64, copy=True),
                            "ballast_fill": np.array(env.ballast_fill, dtype=np.float64, copy=True),
                            "metrics": {n: float(getattr(env, n)) for n in env.metric_order},
                            "failed": True,
                        })
                    v_acc += _vt
                    v_max = max(v_max, _vw)
                    if first_unsafe_step < 0:
                        # the stage that is loaded but could not be secured is the one that was lost
                        first_unsafe_step = _cp_step
                if int(env.current_step) >= T or forced_advances > T:
                    break
                # Force the load of the next operation. In phase 1 the environment performs the oil step and ignores
                # the action, which is how the rollout advances a stage it could not secure.
                try:
                    env.phase = 1
                    state, _r, done, info = env.step(0)
                    prev_cp = int(env.current_step)
                    if done:
                        break
                except Exception:
                    break
                continue
            action = choose_fn(env, state, mask)
            state, _r, done, info = env.step(action)
            moved = float(info.get("ballast_moved", 0.0))
            total_ballast += moved
            if env.current_step > prev_cp:
                # A boundary was crossed, but this is not a stage end: it is the moment the oil went aboard, and
                # the vessel is expected to be out of bounds there - correcting that is what the adjustment does.
                # Neither a checkpoint nor a violation is taken here. Stage ends are recorded in the phase-0 branch
                # above and in the deadlock branch below, which are the only two places a stage actually ends.
                prev_cp = env.current_step
            noop_streak = noop_streak + 1 if moved <= 0 else 0
            if noop_streak >= max_noop_steps:
                repair_actions = beam_search_repair(
                    env, config, max_depth=repair_max_depth,
                    beam_width=repair_beam_width,
                    allow_budget_relax=repair_budget_relax)
                if repair_actions:
                    for a in repair_actions:
                        if env.is_safe():
                            break
                        _s, _rr, done_r, info_r = env.step(a)
                        total_ballast += float(info_r.get("ballast_moved", 0.0))
                        steps += 1
                        if env.current_step > prev_cp:
                            v_tot, v_wor = _env_state_violation(env)
                            v_acc += v_tot
                            v_max = max(v_max, v_wor)
                            prev_cp = env.current_step
                            _snap()
                        if done_r:
                            done = True
                            break
                    state = env._get_state()
                    noop_streak = 0
                    continue
                hard_failures += 1
                forced_advances += 1
                # Same treatment as an empty mask: close the stage, record it, and carry on to the next one.
                if env.current_step > 0:
                    _cp_step = int(env.current_step)
                    _vt, _vw = _env_state_violation(env)
                    if collect_checkpoints:
                        _snap()
                        env._stage_ends.append({
                            "step": _cp_step,
                            "oil_fill": np.array(env.oil_fill, dtype=np.float64, copy=True),
                            "ballast_fill": np.array(env.ballast_fill, dtype=np.float64, copy=True),
                            "metrics": {n: float(getattr(env, n)) for n in env.metric_order},
                            "failed": True,
                        })
                    v_acc += _vt
                    v_max = max(v_max, _vw)
                    if first_unsafe_step < 0:
                        first_unsafe_step = _cp_step
                if int(env.current_step) >= T or forced_advances > T:
                    break
                try:
                    env.phase = 1
                    state, _r, done, info = env.step(0)
                    prev_cp = int(env.current_step)
                    if done:
                        break
                except Exception:
                    break
                continue
            steps += 1
            if info.get("failure_reason"):
                hard_failures += 1
        else:
            # phase == 1：加载当前油阶段
            if env.current_step >= T:
                break
            _prev = env.current_step
            state, _r, done, info = env.step(0)
            # the checkpoint is taken at the phase-0 -> phase-1 transition, after this operation's
            # ballast adjustments and before the next operation's oil, so nothing is recorded here
            prev_cp = env.current_step
            if env.current_step == _prev and env.current_step < T:
                if first_unsafe_step < 0:
                    first_unsafe_step = env.current_step + 1
                break
            if info.get("failure_reason"):
                break
            if done:
                break

    final_v_total, final_v_worst = _env_state_violation(env)

    # One set of books. The stage ends recorded by the environment are what rho and V_acc are about; the loop's own
    # accumulators were a second, disagreeing copy, which is how a warmstart generation could print rho = 1 alongside
    # a non-zero V_acc.
    _b = config.get("eval_bounds") or config.get("safety") or {}
    _spans = _rse_spans(_b)
    _ends = list(getattr(env, "_stage_ends", []) or []) if collect_checkpoints else []

    v_acc = 0.0
    v_max = 0.0
    first_unsafe_step = -1
    for _c in _ends:
        _t, _w = _rse_violations(_c["metrics"], _b, _spans)
        v_acc += float(_t)
        if float(_w) > v_max:
            v_max = float(_w)
        if first_unsafe_step < 0 and float(_w) > 1e-12:
            first_unsafe_step = int(_c["step"])

    done_stages = int(getattr(env, "current_step", 0))
    if first_unsafe_step < 0 and done_stages < T:
        # a stage that never ended is a lost stage, and the state it died in is what the plan produced
        v_acc += float(final_v_total)
        v_max = max(v_max, final_v_worst)
        first_unsafe_step = done_stages + 1

    v_max = max(v_max, final_v_worst)
    if first_unsafe_step < 0:
        first_unsafe_step = T + 1
    # Robust feasibility is a second, independent judgement on the same plan: a stage end counts only if every
    # quantity kept more than the surrogate's own p95 error from its limit. It is computed from the recorded
    # metrics rather than from `env.is_safe()`, so it can score a plan the controller was not asked to settle
    # for - otherwise the two numbers would always agree by construction and neither would say anything.
    _ends = list(getattr(env, "_stage_ends", []) or [])
    _eps = dict(_ROBUST_EPS)
    _eps.update(config.get("reward", {}).get("robust_eps") or {})
    _bounds = config.get("eval_bounds") or config.get("safety") or {}
    first_nonrobust = None
    for _c in _ends:
        _m = _c["metrics"]
        _ok = True
        for _name, _margin in _eps.items():
            _lo = float(_bounds.get(_name + "_min", float("-inf")))
            _hi = float(_bounds.get(_name + "_max", float("inf")))
            if min(_m[_name] - _lo, _hi - _m[_name]) < float(_margin):
                _ok = False
                break
        if not _ok:
            first_nonrobust = int(_c["step"])
            break
    if first_nonrobust is None:
        first_nonrobust = T + 1
    return {
        "rho_safe": rho_from_first_unsafe(first_unsafe_step, T),
        "rho_robust": rho_from_first_unsafe(first_nonrobust, T),
        "first_nonrobust_step": first_nonrobust,
        "V_acc": v_acc,
        "V_max": v_max,
        "V_final": final_v_total,
        "hard_failures": hard_failures,
        "total_ballast": total_ballast,
        "steps": steps,
        "first_unsafe_step": first_unsafe_step,
        "env": env,
    }


def _run_sequence_for_progress(config, surrogate, agent, seq, bounds=None):
    """一阶段一判定：只判每个阶段**结束**时的状态。

    阶段定义：装一次油 + 完成该阶段全部压载调整。阶段末 = 调整做完、下一次装油之前。
    阶段**调整过程中**（尤其是刚装完油）不安全不计入 —— 那正是压载要修正的东西。

    实现上不再有自己的循环，改为调用 `_rollout_sequence`：它的快照落在 phase-0 分支里，
    也就是"该操作调整完毕、下一次装油之前"那一刻，正是阶段末。此前这里用自己循环里的
    快照，那些不是阶段末，于是同一序列两条路径给出 rho 0.800 与 0.000、V_acc 0.02 与 10.14。

    rho 计入两种失守：
      * 某个阶段末的量越过限界；
      * 某个阶段根本没跑完（死锁 / 无合法动作）—— 卡在第 25 阶段就是只完成了 24 个。

    返回 (rho_safe, total_violation, first_unsafe_step, env)，签名与旧实现一致。
    """
    # The default choose_fn inside _rollout_sequence returns choose_action's whole three-tuple, so an action of
    # (int, array, bool) reaches env.step and _tank_of fails on it. Unwrap here.
    def _choose(env, _state, _mask):
        a, _g, _h = choose_action(env, agent, _state, _mask)
        return a

    r = _rollout_sequence(config, surrogate, seq, choose_fn=_choose, agent=agent,
                          collect_checkpoints=True)
    env = r["env"]
    b = bounds or config.get("eval_bounds") or config.get("safety") or {}
    spans = _rse_spans(b)
    # Recorded by the environment at each phase transition: once when a ballast adjustment brings the vessel back
    # inside, and once right after a load that left it inside with nothing to adjust. A stage that never reaches
    # either ends in the rollout's deadlock branch, which records the state it died in with `failed: True`.
    #
    # Two paths can describe the same stage, so the first record per step wins: a later duplicate at a higher step
    # number is the same moment and would otherwise shift the one-based stage index that rho is computed from.
    _seen, cps = set(), []
    for _c in getattr(env, "_stage_ends", []) or []:
        _m = _c["metrics"]
        # the state is the identity: the same measurements under two step numbers is one stage end recorded twice
        _sig = tuple(round(float(_m[k]), 4) for k in ("trim", "heel", "gm", "maxsfp", "maxbmp"))
        if _sig in _seen:
            continue
        _seen.add(_sig)
        cps.append(_c)


    total = 0.0
    first_bad = None
    for cp in cps:
        v_tot, v_wor = _rse_violations(cp["metrics"], b, spans)
        total += float(v_tot)
        if first_bad is None and float(v_wor) > 1e-12:
            first_bad = int(cp["step"])

    T = int(getattr(env, "T", len(seq)))
    done = int(getattr(env, "current_step", 0))
    if done < T:
        # The run stopped early, so the stage it died in has no completed stage end to judge. The state the
        # controller got stuck in is real and the plan produced it, so it is charged - but only when no stage end
        # already did. Charging both would count the same failure twice and inflate V_acc without moving rho.
        terminal = {n: float(getattr(env, n)) for n in env.metric_order}
        t_tot, _t_wor = _rse_violations(terminal, b, spans)
        if first_bad is None:
            total += float(t_tot)
            if float(t_tot) > 1e-12:
                first_bad = done + 1
            else:
                first_bad = done + 1

    if done < T and cps:
        # keep the stuck state in the record so a report can show why the count is short
        cps.append({
            "step": done + 1,
            "oil_fill": np.array(env.oil_fill, dtype=np.float64, copy=True),
            "ballast_fill": np.array(env.ballast_fill, dtype=np.float64, copy=True),
            "metrics": {n: float(getattr(env, n)) for n in env.metric_order},
            "failed": True,
        })
    env._stage_ends = cps

    rho = rho_from_first_unsafe(first_bad if first_bad is not None else T + 1, T)
    # T + 1 is the established sentinel for "no stage was unsafe". Returning None broke callers that compare the
    # value against T - refine_after_ga uses it to locate the tail worth permuting - so it is normalised here.
    return float(rho), float(total), (first_bad if first_bad is not None else T + 1), env
def _permute_tail_stages(seq, tail_start, n_oil, max_perms=100, seed=42):
    head = list(seq[:tail_start])
    tail_tanks = [int(item[0]) for item in seq[tail_start:]]
    n_tail = len(tail_tanks)
    if n_tail == 0:
        return []
    counter = Counter(tail_tanks)
    total_perms = math.factorial(n_tail)
    for v in counter.values():
        total_perms //= math.factorial(v)
    rng = random.Random(seed)
    seen = set()
    results = []
    if total_perms <= max_perms:
        for perm in permutations(tail_tanks):
            if perm in seen:
                continue
            seen.add(perm)
            raw = head + [(t, 0) for t in perm]
            results.append(repair_sequence(raw, n_oil, 3))
    else:
        max_attempts = max_perms * 20
        attempts = 0
        while len(results) < max_perms and attempts < max_attempts:
            attempts += 1
            shuffled = list(tail_tanks)
            rng.shuffle(shuffled)
            key = tuple(shuffled)
            if key in seen:
                continue
            seen.add(key)
            raw = head + [(t, 0) for t in shuffled]
            results.append(repair_sequence(raw, n_oil, 3))
    return results


def _real_tail_check(cfg, surrogate, agent, seq, real_query, bounds, spans,
                     tail_len=5, verbose=False):
    """用真实接口复核一条序列**尾部**若干油阶段的安全性。

    背景（实测）：代理模型在末端会把 maxsfp 顶到自己的训练上界附近（≈85）而
    看不到真实的跃变（真实接口同一状态给出 583~588），于是 GA 尾部重排会在
    代理上"成功"、在真机上失败。这里对候选序列的尾部用真接口直接算违规。

    返回 (ok, real_viol_total, first_unsafe_real)；真接口不可用/失败时返回
    (None, None, None)，调用方应视为"未复核"而不是"通过"。
    """
    if real_query is None:
        return None, None, None
    try:
        import real_sim_eval as _R
    except Exception:
        return None, None, None

    # 必须先真正执行一遍这条序列，才能拿到各阶段"压载整定后"的精确状态。
    # 执行由 _run_sequence_for_progress 完成（它会填充 _executed_checkpoints）。
    try:
        _rho, _viol, _fu, env = _run_sequence_for_progress(
            cfg, surrogate, agent, seq)
    except Exception:
        return None, None, None

    per_op = getattr(env, "_executed_checkpoints", None)
    if not per_op:
        return None, None, None

    T = len(seq)
    start = max(0, T - int(tail_len))
    tot = 0.0
    first_unsafe = None
    for i in range(start, min(T, len(per_op))):
        cp = per_op[i]
        try:
            st = real_query(list(cp["oil_fill"]), list(cp["ballast_fill"]))
        except Exception:
            return None, None, None   # 未复核，不等于通过
        v_tot, v_worst = _R._violations(st, bounds, spans)
        tot += float(v_tot)
        if v_worst > 1e-12 and first_unsafe is None:
            first_unsafe = i + 1
    return (first_unsafe is None), tot, first_unsafe


def refine_after_ga(config, surrogate, agent, topk_seqs,
                    topk_select=5, max_tail=5, max_perms=100, seed=42,
                    real_query=None, real_bounds=None, real_spans=None,
                    real_top_n=5, real_tail_len=5):
    """GA 后处理精修：尾部阶段重排 + **真接口复核**（两阶段）。

    两阶段设计（避免真接口调用爆炸）：
      阶段 1（代理）：用 _run_sequence_for_progress 全部候选各跑一遍，
                     得到 rho_safe / violation，按代理口径排序。
      阶段 2（真接口）：只对**代理前 real_top_n 名**的候选调用真接口，复核其
                     尾部 real_tail_len 个阶段，按真机结果重新决定最终胜者。

    为什么需要阶段 2：实测代理在末端会把 maxsfp 顶到自身训练上界（≈85）而看不到
    真实跃变（同状态真接口给 583~588），于是尾部重排会在代理上"成功"、真机失败。

    real_query 为 None（或真接口不可用）时，自动退化为"只用代理"，行为与原来一致。
    """
    if not topk_seqs:
        return None
    n_oil = int(config["ship"]["n_oil"])
    T = 3 * n_oil
    print(f"\n===== 后处理精修 =====")
    evaluated = []
    for i, seq in enumerate(topk_seqs):
        try:
            rho_safe, viol, first_unsafe, _ = _run_sequence_for_progress(
                config, surrogate, agent, seq)
        except Exception:
            continue
        evaluated.append({
            'seq': seq, 'rho_safe': rho_safe,
            'violation': viol, 'first_unsafe': first_unsafe,
        })
    if not evaluated:
        return None
    # 只按 rho_safe 排序（之前主键是推进比例，等于在优化"走了多远"而不是
    # "是否安全"，与论文目标不符）
    evaluated.sort(key=lambda x: (-x['rho_safe'], x['violation']))
    top_seqs = evaluated[:topk_select]
    all_candidates = list(top_seqs)
    for idx, e in enumerate(top_seqs):
        seq = e['seq']
        first_unsafe = e['first_unsafe']
        if first_unsafe > T:
            continue
        tail_start = max(first_unsafe - 1, T - max_tail)
        tail_len = T - tail_start
        if tail_len <= 0:
            continue
        perm_seqs = _permute_tail_stages(
            seq, tail_start, n_oil, max_perms=max_perms, seed=seed + idx)
        for new_seq in perm_seqs:
            try:
                rho_safe, viol, first_unsafe_new, _ = _run_sequence_for_progress(
                    config, surrogate, agent, new_seq)
            except Exception:
                continue
            all_candidates.append({
                'seq': new_seq, 'rho_safe': rho_safe,
                'violation': viol, 'first_unsafe': first_unsafe_new,
            })
    all_candidates.sort(key=lambda x: (-x['rho_safe'], x['violation']))

    # ---------- 阶段 2：只对代理前 N 名做真接口尾部复核 ----------
    if real_query is not None and real_bounds is not None:
        n_check = min(int(real_top_n), len(all_candidates))
        print(f"[精修] 真接口复核：对代理前 {n_check} 名各查尾部 "
              f"{real_tail_len} 个阶段（共约 {n_check * real_tail_len} 次调用）")
        for cand in all_candidates[:n_check]:
            ok, r_viol, r_fu = _real_tail_check(
                config, surrogate, agent, cand['seq'], real_query,
                real_bounds, real_spans, tail_len=real_tail_len)
            cand['real_ok'] = ok
            cand['real_violation'] = r_viol
            cand['real_first_unsafe'] = r_fu
        verified = [c for c in all_candidates[:n_check]
                    if c.get('real_ok') is not None]
        if verified:
            # 真机判定优先：先"真机通过"，再真机违规小，再代理 rho_safe 高
            all_candidates[:n_check] = sorted(
                verified,
                key=lambda x: (not x['real_ok'],
                               float(x['real_violation']),
                               -x['rho_safe']))
            print("[精修] 真机尾部复核结果（前 %d 名）:" % len(verified))
            for c in verified:
                _fu = c['real_first_unsafe']
                print(f"    真机{'通过' if c['real_ok'] else '不通过'} "
                      f"viol={float(c['real_violation']):.4f} "
                      f"首次不安全={('无' if _fu is None else _fu)} "
                      f"| 代理 rho={c['rho_safe']:.3f}")
        else:
            print("[精修] [warn] 真接口全部复核失败，退回代理口径")

    best = all_candidates[0]
    first_unsafe = best['first_unsafe']
    first_unsafe_txt = ("无" if first_unsafe > T else str(first_unsafe))
    print(f"精修最佳: rho_safe={best['rho_safe']:.3f} "
          f"(首次不安全阶段={first_unsafe_txt}), viol={best['violation']:.4f}")
    if best.get('real_ok') is not None:
        _fu = best.get('real_first_unsafe')
        print(f"          真机复核: {'通过' if best['real_ok'] else '不通过'} "
              f"viol={float(best['real_violation']):.4f} "
              f"首次不安全={('无' if _fu is None else _fu)}")
    return best['seq']


def archive_real_confirmed(config, sched_path, rep, archive_dir=None,
                           round_tag=None):
    """把一条**真接口确认 ρ=1（整条轨迹无违规）** 的轨迹永久留存。

    为什么需要独立归档：真接口确认的成本很高（每条 ~T+1 次调用），而迭代各轮
    互不继承 GA 产出——后一轮若被代理误导，前一轮那条已验证可行的轨迹就会随
    临时目录被覆盖或清理而**丢失**。因此这里把每一条通过真机验证的轨迹立即复制
    到独立目录并累积一份索引，与轮次无关。

    判据用**真机口径**：`real_feasible`（= rho_safe 达到 1 且无任何违规）。
    返回归档后的路径；写入失败时返回 None 且不抛异常（不阻断主流程）。
    """
    try:
        if not rep or not rep.get('real_feasible'):
            return None
        rho = rep.get('real_rho')
        if rho is not None and float(rho) < 1.0:
            return None
        if not sched_path or not Path(sched_path).exists():
            return None

        root = Path(archive_dir) if archive_dir else Path('runs/real_confirmed')
        root.mkdir(parents=True, exist_ok=True)

        src = Path(sched_path)
        # 归档文件名要能唯一标识来源。优先用调用方给的 round_tag / probe 标签，
        # 它本身通常已带轮次信息（如 "round1"），因此不再额外加 "round" 前缀，
        # 否则会出现 "roundround1" 这种重复。
        tag = (str(round_tag) if round_tag
               else (rep.get('method') or 'unknown'))
        tag = str(tag).replace('/', '_').replace(chr(92), '_')
        base = (f"{tag}_rank{rep.get('rank', 0)}_"
                f"vacc{float(rep.get('real_vacc', 0.0)):.4f}")
        dst = root / f"{base}.schedule.json"
        n = 1
        while dst.exists():
            dst = root / f"{base}_dup{n}.schedule.json"
            n += 1
        shutil.copyfile(src, dst)

        # 累积索引（跨轮追加）
        idx_path = root / 'confirmed_index.json'
        idx = []
        if idx_path.exists():
            try:
                with open(idx_path, 'r', encoding='utf-8') as f:
                    idx = json.load(f)
                if not isinstance(idx, list):
                    idx = []
            except Exception:
                idx = []
        entry = {
            'archive': str(dst.as_posix()),
            'source_schedule': str(src.as_posix()),
            'round': round_tag,
            'rank': rep.get('rank'),
            'real_rho': rep.get('real_rho'),
            'real_vacc': rep.get('real_vacc'),
            'real_vmax': rep.get('real_vmax'),
            'real_vfin': rep.get('real_vfin'),
            'proxy_rho': rep.get('proxy_rho'),
            'proxy_vacc': rep.get('proxy_vacc'),
            'proxy_feasible': rep.get('proxy_feasible'),
            'seq': [[int(t), int(s)] for t, s in (rep.get('seq') or [])],
        }
        idx.append(entry)
        with open(idx_path, 'w', encoding='utf-8') as f:
            json.dump(idx, f, indent=2, ensure_ascii=False)

        print(f"  [真机归档] ★ 真机 ρ=1 的轨迹已留存: {dst}")
        print(f"  [真机归档] 索引累计 {len(idx)} 条 -> {idx_path}")
        return dst
    except Exception as e:
        print(f"  [真机归档] [warn] 归档失败（不影响主流程）: {e}")
        return None


def real_confirm_topk(config, surrogate, agent, controller, topk_seqs, *,
                      real_query, real_bounds, real_spans, k=8,
                      schedule_dir=None, method='herlss', probe='realtopk',
                      round_tag=None, future_horizon=3, verbose=True):
    """对 GA top-k 逐条做**全轨迹**真接口复核，并按真机结果重新选优。

    为什么需要它（round3 实测）：代理在该方案上给出 FR=1.000、V_acc=0.000，
    而真接口给出 V_acc=11.507 且 GM 掉到 -15。这是一个**代理无法发现的跃变**，
    发生在轨迹中段而不是尾部——现有的尾部复核（只查最后 real_tail_len 个阶段）
    因此看不到它。

    与尾部复核的分工：
      * `refine_after_ga` 的尾部复核是**便宜的粗筛**，用于在大量候选里挑出
        看起来可行的少数几个；
      * 本函数是**昂贵的终检**，对少数决赛方案做完整 31 次真机查询，确认整条
        轨迹（含中段跃变）都安全，然后以真机口径重新排序、返回胜者。

    每条序列的真机调用数 ≈ T+1（复用：第 i+1 阶段"整定后"= 第 i 阶段"加油后"），
    因此 k 条方案约 k*(T+1) 次调用。

    返回 (best_seq, reports)。real_query 为 None 时原样返回第一条并给出空报告。
    """
    if not topk_seqs:
        return None, []
    if real_query is None or real_bounds is None:
        return topk_seqs[0], []

    try:
        import real_sim_eval as _R
        from test_evaluate import set_action_mode as _set_mode
    except Exception:
        return topk_seqs[0], []

    n_oil = int(config['ship']['n_oil'])
    k = max(1, min(int(k), len(topk_seqs)))
    # 终检方案单独放到 _realtopk/ 子目录：它们是"用于复核的中间产物"，不是本轮
    # 的最终交付方案，混进主目录会让 real_sim_eval 的汇总表出现重复条目。
    if schedule_dir not in (None, '', '0', 'None'):
        schedule_dir = str(Path(schedule_dir) / '_realtopk')
        Path(schedule_dir).mkdir(parents=True, exist_ok=True)
    else:
        schedule_dir = None
    if verbose:
        print(f"\n===== 真接口全轨迹终检（top-{k}，每条约 "
              f"{n_oil * len(config['stages']) + 1} 次真机调用）=====")

    reports = []
    for i, seq in enumerate(topk_seqs[:k]):
        rec_meta = {'method': f'{method}_realtopk', 'probe': f'{probe}_rank{i}',
                    'config': 'config_ver1.yaml'}
        # 用与 GA 相同的动作模式重放一次，落盘成可复评的 *.schedule.json
        try:
            _set_mode('hybrid', getattr(controller, 'guidance_weight', 3.0))
            _pb = config.get('eval_bounds') or config.get('safety') or {}
            _prho, _pvacc, _pfirst, _penv = _run_sequence_for_progress(
                config, surrogate, agent, seq, bounds=_pb)
            _Tp = int(getattr(_penv, 'T', len(seq)))
            m = {'rho_safe': _prho, 'accumulated_violation': _pvacc,
                 'feasible': bool(int(getattr(_penv, 'current_step', 0)) >= _Tp),
                 '_env': _penv}
        except Exception as e:
            if verbose:
                print(f"  [真机终检] rank{i}: 重放失败，跳过 ({e})")
            continue
        sched = None
        # Ask the service at the same stage ends the surrogate judged: replay once, then query each recorded state.
        # This replaces a detour through experiments.run_experiments.evaluate_sequence and a schedule file, which tied
        # the confirmation to the ablation harness and made the reported numbers depend on a record written for a
        # different purpose.
        env_p = m.get("_env") if isinstance(m, dict) else None
        ends = list(getattr(env_p, "_stage_ends", []) or []) if env_p is not None else []
        real_total = 0.0
        real_worst = 0.0
        real_first = None
        n_degenerate = 0
        for c in ends:
            try:
                rm_one = real_query([float(x) for x in c["oil_fill"]],
                                    [float(x) for x in c["ballast_fill"]])
            except Exception:
                n_degenerate += 1
                continue
            if is_degenerate_reading(rm_one):
                n_degenerate += 1
                continue
            _t, _w = _R._violations(rm_one, real_bounds, real_spans)
            real_total += float(_t)
            if float(_w) > real_worst:
                real_worst = float(_w)
            if real_first is None and float(_w) > 1e-12:
                real_first = int(c["step"])

        _T = int(getattr(env_p, "T", len(seq))) if env_p is not None else len(seq)
        _done = int(getattr(env_p, "current_step", 0)) if env_p is not None else 0
        if real_first is None and _done < _T:
            real_first = _done + 1
        real_rho = rho_from_first_unsafe(real_first if real_first is not None else _T + 1, _T)
        rep = {
            'rank': i,
            'schedule_file': None,
            'seq': seq,
            'proxy_rho': float(m.get('rho_safe', float('nan'))),
            'proxy_vacc': float(m.get('accumulated_violation', float('nan'))),
            'proxy_feasible': bool(m.get('feasible', False)),
            'real_feasible': bool(_done >= _T and n_degenerate == 0 and real_worst <= 1e-12),
            'real_vacc': float(real_total),
            'real_vmax': float(real_worst),
            'real_vfin': float('nan'),
            'real_rho': float(real_rho),
            'real_first_unsafe': real_first,
            'real_degenerate': int(n_degenerate),
            'real_n_stage_ends': len(ends),
        }
        reports.append(rep)
        if verbose:
            print(f"  [真机终检] rank{i}: 阶段末 {len(ends)} 个，退化响应 {n_degenerate} 个")
        # ★ 任何一条真机 ρ=1（整条轨迹无违规）的轨迹，立即独立归档。
        # 不等排序、不等本轮结束：这样即使后端选优逻辑变化，或后续轮次被代理
        # 误导，已验证可行的轨迹也不会丢。
        try:
            rep['archived'] = archive_real_confirmed(
                config, rep.get('schedule_file'), rep,
                archive_dir=config.get('rl', {}).get('real_archive_dir'),
                round_tag=(round_tag or probe)) if rep.get('schedule_file') else None
        except Exception:
            rep['archived'] = None
        if verbose:
            print(f"  [真机终检] rank{i}: 代理 FR={rep['proxy_feasible']} "
                  f"V_acc={rep['proxy_vacc']:.3f} rho={rep['proxy_rho']:.3f}  ->  "
                  f"真机 FR={rep['real_feasible']} "
                  f"V_acc={rep['real_vacc']:.3f} rho={rep['real_rho']:.3f} "
                  f"首次不安全={rep['real_first_unsafe']}")

    if not reports:
        if verbose:
            print("  [真机终检] 无有效真机结果，退回代理口径胜者")
        return topk_seqs[0], []

    # Real-service first, then violation before persistence. The previous key put `-real_rho` ahead of
    # `real_vacc`, so among five finalists that were all infeasible on the plant it picked the one that
    # held safety longest (rho 0.933, V_acc 11.639) over one that violated 98 times less (rho 0.133,
    # V_acc 0.118). rho is a threshold -- it rewards not crossing the first bound and does not penalise
    # the size of the crossing -- so ordering by it here discards the service's information exactly where
    # consulting the service was meant to help. Violation now decides, with rho only as a tie-break, which
    # matches the trainer's selection key after `rl.selection_key=violation`.
    reports.sort(key=lambda r: (not r['real_feasible'],
                                r['real_vacc'],
                                r['real_vmax'],
                                -r['real_rho'],
                                -r['proxy_rho']))
    # 记录每一条真机终检结果（真机口径），供画图与回看
    try:
        import exp_log as _EL
        _arch = {r.get('rank'): r.get('archived') for r in reports}
        _EL.record_real(round_tag or method, reports,
                        archive_by_rank=_arch, config=config)
    except Exception as _e:
        print(f"  [exp-log] [warn] 真机终检记录失败: {_e}")

    best = reports[0]
    if verbose:
        print(f"\n[真机终检] 胜者 rank{best['rank']}："
              f"真机 FR={best['real_feasible']} "
              f"V_acc={best['real_vacc']:.3f} "
              f"rho={best['real_rho']:.3f} "
              f"（代理口径为 FR={best['proxy_feasible']} "
              f"V_acc={best['proxy_vacc']:.3f}）")
        n_dis = sum(1 for r in reports
                    if r['proxy_feasible'] != r['real_feasible'])
        print(f"[真机终检] 代理/真机可行性不一致的方案数: "
              f"{n_dis}/{len(reports)}  <- 这就是代理看不出跃变的量化证据")
    return best['seq'], reports


def backward_repair(config, surrogate, agent, seq, K=3, n_perms=64, seed=0):
    """对序列最后 K 个油阶段做排列搜索。"""
    if K <= 0 or K >= len(seq):
        return seq
    n_o = int(config['ship']['n_oil'])
    stage_counts = [len(p) for p in build_stage_plan(config)]
    head = list(seq[:len(seq) - K])
    tail = list(seq[len(seq) - K:])
    seen = set()
    candidates = [seq]
    rng = random.Random(seed)
    tail_tanks = [int(item[0]) for item in tail]
    n_tail = len(tail_tanks)
    total = math.factorial(n_tail)
    for v in Counter(tail_tanks).values():
        total //= math.factorial(v)
    if total <= n_perms:
        for perm in permutations(tail_tanks):
            key = tuple(perm)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(repair_sequence(head + [(t, 0) for t in perm], n_o, stage_counts=stage_counts))
    else:
        attempts = 0
        while len(seen) < n_perms and attempts < n_perms * 20:
            attempts += 1
            shuffled = list(tail_tanks)
            rng.shuffle(shuffled)
            key = tuple(shuffled)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(repair_sequence(head + [(t, 0) for t in shuffled], n_o, stage_counts=stage_counts))

    def _late_viol(s):
        env = TankerLoadingEnv(config, surrogate)
        state = env.reset(s)
        T = env.T
        late_start = int(0.8 * T)
        late_v = 0.0
        for _ in range(5000):
            if env.current_step >= T:
                break
            mask = fast_get_action_mask(env)
            if not np.any(mask):
                v_total, _ = _env_state_violation(env)
                if env.current_step >= late_start:
                    late_v += v_total
                env.phase = 1
                if env.current_step < T:
                    env.current_step += 1
                continue
            action, _, _ = choose_action(env, agent, state, mask)
            state, reward, done, info = env.step(action)
            if env.current_step >= late_start:
                v_total, _ = _env_state_violation(env)
                late_v += v_total
            if info.get('failure_reason'):
                env.phase = 1
        return late_v

    best_seq, best_late = seq, float('inf')
    for s in candidates:
        try:
            lv = _late_viol(s)
        except Exception:
            continue
        if lv < best_late:
            best_late = lv
            best_seq = s
    print(f"[backward_repair] K={K}, candidates={len(candidates)}, "
          f"best_late_viol={best_late:.4f}")
    return best_seq


# ============================================================
# GA
# ============================================================
class GeneticAlgorithm:

    def __init__(self, config, env, agent, surrogate):
        self.config = config
        self.env = env
        self.agent = agent
        self.surrogate = surrogate
        self.pop_size = int(config["ga"]["population_size"])
        self.generations = int(config["ga"]["generations"])
        self.crossover_prob = float(config["ga"]["crossover_prob"])
        self.base_mutation_prob = float(config["ga"]["mutation_prob"])
        self.mutation_prob = self.base_mutation_prob
        self.elitism_ratio = float(config["ga"]["elitism_ratio"])
        self.n_o = int(config["ship"]["n_oil"])
        # Per-tank stage counts: a target below the full load needs fewer steps, so T cannot be
        # 3 * n_oil any more. Without `task.oil_targets` each tank still has three stages.
        self.stage_counts = [len(p) for p in build_stage_plan(config)]
        self.T = int(sum(self.stage_counts))
        self.stages = [(i, k) for i in range(self.n_o)
                       for k in range(self.stage_counts[i])]
        self.num_workers = int(
            config["ga"].get("num_workers", min(8, os.cpu_count() or 1)))
        ga_cfg = config["ga"]
        # Layered mode aims at feasibility first: see the note above `fitness` for why the weighted sum
        # cannot express "no indicator outside its bound".
        self.fitness_mode = str(ga_cfg.get("fitness_mode", "weighted")).lower()
        self.w_acc = float(ga_cfg.get("violation_weight_accumulated", 20.0))
        # Cost is scaled down so violation decides first and ballast only breaks ties. With cost at
        # weight 1 against `w_acc = 20`, a 0.05 violation was worth the same as one unit of ballast, so
        # a candidate could trade safety for cost freely; and since the surrogate's own error on
        # violating states is 0.268 in violation units, the violation term carried +-5.4 of noise
        # against a cost spread of roughly 8 -- the search was comparing noise to signal. At 1e-3 the
        # entire cost range (about 76 units observed) is worth 0.076, below the smallest violation
        # difference that matters, which is the intent: violation first, cost as tie-break.
        self.cost_scale = float(ga_cfg.get("cost_scale", 1e-3))
        self.layered_w_max = float(ga_cfg.get("layered_weight_max", 1e4))
        self.layered_w_acc = float(ga_cfg.get("layered_weight_acc", 1e2))
        self.layered_cost_scale = float(ga_cfg.get("layered_cost_scale", 1e-2))
        # Tanks pinned near 0 or 1 cannot be adjusted again. The env charges this in its reward; the
        # search never saw it, so plans left eight of thirteen tanks at a rail. Zero disables.
        self.w_flex = float(ga_cfg.get("flex_weight", 0.0))
        self.w_max = float(ga_cfg.get("violation_weight_max", 50.0))
        self.w_final = float(ga_cfg.get("violation_weight_final", 100.0))
        self.w_hard = float(ga_cfg.get("hard_failure_weight", 1500.0))
        # Margin term. The search minimises predicted violation, and the minimiser sits exactly on the
        # surrogate's predicted boundary, which is where its error is largest: at seed 2000 the search
        # drove the predicted violation to 0.01 while the service measured 0.306. This term rewards a
        # candidate whose tightest predicted margin is still comfortable, so the optimum moves away from
        # the boundary instead of onto it. Zero keeps every earlier configuration bit-identical.
        self.w_margin = float(ga_cfg.get("margin_weight", 0.0))
        # The reward saturates at a comfortable margin, so the term cannot be traded against a real
        # violation: past the cap extra slack is worth nothing and violation decides again.
        self.margin_cap = float(ga_cfg.get("margin_cap", 0.05))
        _eb = config.get("eval_bounds", {}) or {}
        self._margin_bounds = []
        for _k in ("gm", "maxsfp", "maxbmp", "trim", "heel"):
            try:
                _lo = float(_eb[_k + "_min"])
                _hi = float(_eb[_k + "_max"])
            except (KeyError, TypeError, ValueError):
                continue
            self._margin_bounds.append((_k, _lo, _hi, max(1e-9, _hi - _lo)))
        # 唯一目标量的权重：fitness 中 + w_rho * rho_safe
        # Structural-load term. Defaults to 0.0 so that every configuration
        # written before this term existed keeps a bit-identical fitness.
        self.w_sfp = float(ga_cfg.get("sfp_weight", 0.0))
        self.sfp_target = float(ga_cfg.get("sfp_target", 90.0))
        # Progress has two candidate carriers, and only one should be non-zero.
        #
        #   w_rho * rho_safe      rho_safe = (j-1)/T with j the first unsafe boundary, latched.
        #                         This is the intended term. It became constant at 0 only because
        #                         the schedule writer filed each operation's ballast one slot late,
        #                         so the replay scored every operation with no adjustment applied.
        #                         With that fixed the first checkpoint is often safe, rho takes
        #                         values across [0, 1], and this term carries signal again.
        #
        #   w_prog * progress     progress = position of the first failure. Kept as an option
        #                         because it was written while rho appeared degenerate. It is a
        #                         coarser measure of the same thing, so setting both is redundant;
        #                         `run_c1_main.py` varies them one at a time.
        #
        # Both default to a value that leaves older configs bit-identical: rho_weight falls back to
        # progress_weight and then 1000.0, and first_failure_weight defaults to 0.0.
        self.w_rho = float(ga_cfg.get("rho_weight",
                                      ga_cfg.get("progress_weight", 1000.0)))
        self.w_prog = float(ga_cfg.get("first_failure_weight", 0.0))
        self.top_k = int(ga_cfg.get("top_k", 10))
        self.diversity_interval = int(ga_cfg.get("diversity_interval", 5))
        self.diversity_ratio = float(ga_cfg.get("diversity_ratio", 0.2))
        self.max_noop_steps = int(ga_cfg.get("max_noop_steps", 5))
        self.repair_max_depth = int(ga_cfg.get("repair_max_depth", 20))
        self.repair_beam_width = int(ga_cfg.get("repair_beam_width", 8))
        self.repair_budget_relax = float(ga_cfg.get("repair_budget_relax", 1.5))
        self._fitness_cache = {}
        self._mask_check_done = False

    def _repair(self, seq):
        # 每舱阶段数随目标变化（0.6 目标是两段/舱），写死 3 会把子代补回 30 长度，
        # 与环境自己的 T 不一致：候选看起来全过，却因为 len(seq) > len(ends) 判为不通过。
        return repair_sequence(seq, self.n_o, stage_counts=self.stage_counts)

    def init_population(self):
        """初始种群。

        若通过 set_seed_population 提供了上一轮的精英序列，则用它们打底，
        其余个体仍随机生成（保持多样性）；精英序列会先做合法性修复。
        """
        seeds = getattr(self, "_seed_population", None) or []
        pop = []
        seen = set()
        for s in seeds:
            seq = self._repair([(int(t), int(k)) for t, k in s])
            key = tuple(seq)
            if len(seq) == self.T and key not in seen:
                seen.add(key)
                pop.append(seq)
            if len(pop) >= self.pop_size:
                return pop
        n_seed = len(pop)
        # 规模实验：只把 task.active_tanks 指定的舱放进随机个体，其余舱不装载
        _act = self.config.get("task", {}).get("active_tanks")
        _tanks = None if not _act else [int(t) for t in _act]
        for _ in range(self.pop_size - n_seed):
            seq = generate_legal_sequence(self.n_o, tanks=_tanks,
                                          stage_counts=self.stage_counts)
            pop.append(seq)
        if n_seed:
            print(f"[GA] 初始种群: {n_seed} 个来自上一轮精英 / "
                  f"{len(pop)} 总规模", flush=True)
        return pop

    def set_seed_population(self, seqs):
        """用上一轮 GA 的精英种群作为本轮初始种群（不足则随机补齐）。"""
        self._seed_population = list(seqs) if seqs else []

    def _compute_state_violation(self, env):
        total = 0.0
        worst = 0.0
        for name in env.metric_order:
            v = env._metric_violation(name)
            total += v
            if v > worst:
                worst = v
        return total, worst

    def evaluate(self, seq):
        # 首次调用做一次掩码一致性自检（保持原有行为）
        if not self._mask_check_done:
            try:
                _e = TankerLoadingEnv(self.config, self.surrogate)
                _e.reset(seq)
                env_mask = _e.get_action_mask()
                fast_mask = fast_get_action_mask(_e)
                if env_mask.shape == fast_mask.shape:
                    n_diff = int(np.sum(env_mask.astype(int) != fast_mask.astype(int)))
                    if n_diff > 0:
                        print(f"[MASK CHECK] {n_diff} 处不一致", flush=True)
            except Exception as e:
                print(f"[MASK CHECK] 失败: {e}", flush=True)
            self._mask_check_done = True

        # ★ 与报告指标共用同一份执行实现（_rollout_sequence）。
        # 此前这里是一份独立实现的循环，与 _run_sequence_for_progress 在终止条件
        # 与违规累加位置上不一致，导致同一轨迹的 V_acc 相差 1.6~1.7 倍、rho_safe
        # 也不同。共用之后 GA 的优化目标与最终报告的量必然同源。
        def _choose(env, state, mask):
            action, _g, _hg = choose_action(env, self.agent, state, mask)
            return action

        r = _rollout_sequence(self.config, self.surrogate, seq,
                              choose_fn=_choose, agent=self.agent,
                              collect_checkpoints=True)
        accumulated_violation = r["V_acc"]
        max_violation = r["V_max"]
        final_v_total = r["V_final"]
        total_ballast = r["total_ballast"]
        hard_failures = r["hard_failures"]
        # Headroom spent: same expression as TankerLoadingEnv._fill_penalty, taken from the environment the
        # rollout used, so it is the state actually reached rather than an estimate.
        _env = r.get("env")
        flex_penalty = 0.0
        if _env is not None:
            try:
                flex_penalty = float(sum(
                    max(0.0, 0.1 - float(f)) + max(0.0, float(f) - 0.9)
                    for f in _env.ballast_fill))
            except Exception:
                flex_penalty = 0.0
        rho_safe = r["rho_safe"]
        _cps = getattr(r.get("env"), "_executed_checkpoints", None) or []
        sfp_max = (max(float(c["metrics"]["maxsfp"]) for c in _cps)
                   if _cps else None)
        mean_violation = accumulated_violation / max(r["steps"], 1)
        # ★ 末阶段违规必须单独惩罚。
        # 为什么：`rho_safe` 对"只有最后一步违规"几乎不敏感——30 步里最后一步
        # 违规仍记为 0.967（看起来接近满分）。实测 round3 的真机失败正是这种情形：
        # 最后一步把某舱加满后 GM 从 ~14 塌到 -15，rho_safe=0.967 而 FR=False。
        # 于是 GA 可以在"rho 近满分"的假象下选出末步崩溃的方案。
        # 这里把它升为硬失败（与 hard_failures 同权重），并且**不乘 (1-rho_safe)**
        # ——因为恰恰在 rho≈1 时那个乘子会让惩罚趋近于零，等于没罚。
        terminal_penalty = self.w_hard * (1.0 if final_v_total > 0 else 0.0)
        effective_hard_penalty = self.w_hard * hard_failures * (1.0 - rho_safe)
        # Progress toward safety, measured by the first failure position rather than by rho.
        # 1.0 when every boundary was safe; otherwise the fraction of boundaries survived before
        # the first violation. This is the continuous progress signal rho was meant to provide.
        _fus = int(r.get("first_unsafe_step", r.get("steps", 0) + 1) or 0)
        _T = self.T if self.T > 0 else 1
        first_failure_progress = (1.0 if _fus > _T else max(0, _fus - 1) / _T)
        structural_penalty = 0.0
        if self.w_sfp > 0.0 and sfp_max is not None:
            structural_penalty = self.w_sfp * max(0.0, sfp_max - self.sfp_target)
        flex_term = -self.w_flex * flex_penalty
        # Tightest predicted margin over the trajectory, in span-normalised units. A candidate that keeps
        # every output well inside its interval scores high even when the predicted violation is zero for
        # several rivals, so ties among saturated candidates are broken towards the robust one.
        margin_reward = 0.0
        if self.w_margin > 0.0 and self._margin_bounds:
            _worst = None
            for _c in (_cps or []):
                _met = _c.get("metrics") or {}
                for _k, _lo, _hi, _sp in self._margin_bounds:
                    if _k not in _met:
                        continue
                    _v = float(_met[_k])
                    _m = min(_v - _lo, _hi - _v) / _sp
                    _worst = _m if _worst is None else min(_worst, _m)
            if _worst is not None:
                margin_reward = self.w_margin * min(_worst, self.margin_cap)
        if self.fitness_mode == "layered":
            # worst single excess first, then the sum, then cost; hard and terminal penalties on top so a
            # plan that fails outright is never preferred to one that merely grazes a bound.
            fitness = (
                - self.layered_w_max * max_violation
                - self.layered_w_acc * accumulated_violation
                - self.layered_cost_scale * total_ballast
                + margin_reward
                + flex_term
                - effective_hard_penalty
                - terminal_penalty
                - structural_penalty
            )
        else:
            fitness = (
                -total_ballast * self.cost_scale
                - self.w_acc * accumulated_violation
                - self.w_max * max_violation
                - self.w_final * final_v_total
                + margin_reward
                + self.w_rho * rho_safe
                + self.w_prog * first_failure_progress
                + flex_term
                - effective_hard_penalty
                - terminal_penalty
                - structural_penalty
            )
        return (fitness, total_ballast, hard_failures, accumulated_violation,
                max_violation, final_v_total, mean_violation, rho_safe)

    def evaluate_cached(self, seq):
        key = tuple(seq)
        cached = self._fitness_cache.get(key)
        if cached is not None:
            return cached
        result = self.evaluate(seq)
        self._fitness_cache[key] = result
        return result

    def evaluate_population_parallel(self, population):
        if self.num_workers <= 1:
            return [self.evaluate_cached(seq) for seq in population]
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            results = list(executor.map(self.evaluate_cached, population))
        return results

    def tournament(self, pop, fitnesses, details=None, k=None, gen=None):
        """锦标赛选择。主键是 fitness（其唯一正向项即 rho_safe），
        并列时用累计违规更小者。不再使用任何"推进比例"。"""
        if k is None:
            if gen is not None and gen < self.generations * 0.5:
                k = 2
            else:
                k = 4
        best_idx = -1
        best_fit = -np.inf
        best_viol = np.inf
        n = len(pop)
        for _ in range(k):
            idx = random.randrange(n)
            fit = fitnesses[idx]
            viol = details[idx][2] if details is not None else 0.0
            if (fit > best_fit) or (fit == best_fit and viol < best_viol):
                best_fit = fit
                best_viol = viol
                best_idx = idx
        return pop[best_idx].copy()

    def order_crossover(self, p1, p2):
        # 两个父代必须等长（= T）；长度不对的先按每舱阶段数修好，否则下面的 fill
        # 会因为供体不够而 IndexError。
        p1 = repair_sequence([(int(x[0]), int(x[1])) for x in p1], self.n_o,
                             stage_counts=self.stage_counts)
        p2 = repair_sequence([(int(x[0]), int(x[1])) for x in p2], self.n_o,
                             stage_counts=self.stage_counts)
        size = len(p1)
        t1 = [int(x[0]) for x in p1]
        t2 = [int(x[0]) for x in p2]

        _cap_range = range(len(self.stage_counts))

        def _cap(tank):
            return int(self.stage_counts[tank]) if 0 <= tank < len(self.stage_counts) else 0
        a, b = sorted(random.sample(range(size), 2))
        c1_tanks = [None] * size
        c2_tanks = [None] * size
        c1_tanks[a:b + 1] = t1[a:b + 1]
        c2_tanks[a:b + 1] = t2[a:b + 1]

        def fill(child, parent):
            used = {}
            for x in child:
                if x is not None:
                    used[x] = used.get(x, 0) + 1
            fill_seq = []
            for x in parent:
                if used.get(x, 0) < _cap(x):
                    fill_seq.append(x)
                    used[x] = used.get(x, 0) + 1
            # 供体可能不够（片段里占用的配额比父代剩下的多），补足到每舱阶段数
            for tank in range(len(_cap_range)):
                need = _cap(tank) - used.get(tank, 0)
                fill_seq.extend([tank] * max(0, need))
            j = 0
            for i in range(size):
                if child[i] is None:
                    child[i] = fill_seq[j]
                    j += 1

        fill(c1_tanks, t2)
        fill(c2_tanks, t1)
        c1 = repair_sequence([(t, 0) for t in c1_tanks], self.n_o,
                             stage_counts=self.stage_counts)
        c2 = repair_sequence([(t, 0) for t in c2_tanks], self.n_o,
                             stage_counts=self.stage_counts)
        return c1, c2

    def mutate(self, seq):
        if random.random() >= self.mutation_prob:
            return
        op = random.random()
        if op < 0.4:
            i, j = random.sample(range(len(seq)), 2)
            seq[i], seq[j] = seq[j], seq[i]
        elif op < 0.7:
            i, j = sorted(random.sample(range(len(seq)), 2))
            seq[i:j + 1] = list(reversed(seq[i:j + 1]))
        else:
            i, j = sorted(random.sample(range(len(seq)), 2))
            seg = seq[i:j + 1]
            del seq[i:j + 1]
            k = random.randrange(len(seq) + 1)
            for offset, item in enumerate(seg):
                seq.insert(k + offset, item)

    def run(self):
        import time
        # The operators below draw from the global `random` module, and nothing seeded it, so two runs of the same
        # configuration produced different answers - one arm read rho 1.000 in one process and 0.867 in another. That
        # spread is wider than any effect the experiments were trying to measure, so the run seeds itself here.
        import random as _random
        _seed = int(self.config.get("ga", {}).get("seed", 0))
        _random.seed(_seed)
        np.random.seed(_seed % (2 ** 32))
        t_start = time.time()
        pop = self.init_population()
        best_seq = None
        best_fitness = -np.inf
        topk_pool = {}
        no_improve_gen = 0
        print(f"\n===== GA 开始: pop={self.pop_size}, gen={self.generations}, "
              f"workers={self.num_workers}, mode={ACTION_MODE} =====", flush=True)
        for gen in tqdm(range(self.generations), desc="GA Generations"):
            t_gen_start = time.time()
            results = self.evaluate_population_parallel(pop)
            fitnesses = [r[0] for r in results]
            details = [r[1:] for r in results]
            # 排序只看 fitness（其唯一的正向项就是 rho_safe）；不再叠加任何
            # "推进比例"项
            indices = np.argsort(fitnesses)[::-1]
            for i in indices[: min(self.top_k * 2, len(pop))]:
                seq_tuple = tuple(pop[i])
                if (seq_tuple not in topk_pool
                        or fitnesses[i] > topk_pool[seq_tuple][0]):
                    topk_pool[seq_tuple] = (fitnesses[i], pop[i].copy(), details[i])
            elite_count = max(2, int(self.elitism_ratio * self.pop_size))
            elites = [pop[i] for i in indices[:elite_count]]
            best_idx = int(indices[0])
            improved = False
            if fitnesses[best_idx] > best_fitness + 1e-6:
                best_fitness = fitnesses[best_idx]
                best_seq = pop[best_idx].copy()
                no_improve_gen = 0
                improved = True
            else:
                no_improve_gen += 1
                self.mutation_prob = min(0.8, self.base_mutation_prob * (1.0 + 0.15 * no_improve_gen))
            d_best = details[best_idx]
            hard_fail_vals = [d[1] for d in details]
            n_unique = len({tuple(s) for s in pop})
            elapsed = time.time() - t_gen_start
            tag = "IMPROVED" if improved else "no-improve"
            tqdm.write(
                f"[Gen {gen:3d}] {tag} | fit={fitnesses[best_idx]:9.2f} | "
                f"ballast={d_best[0]:6.1f} | hard={d_best[1]:3d} | "
                f"rho_safe={d_best[6]:.3f} | v_acc={d_best[2]:8.2f} | "
                f"uniq={n_unique} | mut={self.mutation_prob:.3f} | {elapsed:.1f}s")
            new_pop = [elite.copy() for elite in elites]
            while len(new_pop) < self.pop_size:
                p1 = self.tournament(pop, fitnesses, details, gen=gen)
                p2 = self.tournament(pop, fitnesses, details, gen=gen)
                if random.random() < self.crossover_prob:
                    c1, c2 = self.order_crossover(p1, p2)
                else:
                    c1 = p1.copy()
                    c2 = p2.copy()
                self.mutate(c1)
                self.mutate(c2)
                c1 = self._repair(c1)
                c2 = self._repair(c2)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)
            if (self.diversity_interval > 0 and gen > 0
                    and gen % self.diversity_interval == 0):
                inject_count = max(1, int(self.diversity_ratio * self.pop_size))
                for k in range(inject_count):
                    new_pop[-(k + 1)] = generate_legal_sequence(
                        self.n_o, stage_counts=self.stage_counts)
            pop = new_pop
        total_time = time.time() - t_start
        topk_sorted = sorted(topk_pool.items(), key=lambda x: -x[1][0])
        topk_seqs = []
        seen = set()
        for key, item in topk_sorted:
            if key in seen:
                continue
            seen.add(key)
            topk_seqs.append(item[1])
            if len(topk_seqs) >= self.top_k:
                break
        print(f"\n===== GA 结束: 共 {self.generations} 代, 耗时 {total_time:.1f}s =====")
        # 同时返回末代精英种群，供下一轮 GA 作为初始种群复用
        elites = [list(map(tuple, pop[i])) for i in indices[: self.top_k]]
        return best_seq, best_fitness, topk_seqs, elites


# ============================================================
# test_loading
# ============================================================
def test_loading(config, surrogate, agent, best_seq):
    env = TankerLoadingEnv(config, surrogate)
    state = env.reset(best_seq)
    total_ballast = 0.0
    log = []
    failure_reason = None
    done = False
    max_noop_steps = int(config.get("rl", {}).get("max_noop_steps", 5))
    repair_max_depth = int(config.get("ga", {}).get("repair_max_depth", 20))
    repair_beam_width = int(config.get("ga", {}).get("repair_beam_width", 8))
    repair_budget_relax = float(config.get("ga", {}).get("repair_budget_relax", 1.5))
    max_total_steps = int(1e6)
    noop_streak = 0
    attempts = 0
    total_oil_steps = env.T
    # 最远的"安全到达"油阶段（唯一目标量 rho_safe 的分子）
    last_safe_step = 0
    first_unsafe_step = -1   # -1 = no unsafe boundary recorded yet
    # 方案记录：按油阶段累计压载净变化（原始值来自 env，避免字符串解析）
    sched_order = list(env.oil_order)
    sched_init_ballast = [float(v) for v in env.ballast_fill]
    sched_init_oil = [float(v) for v in env.oil_fill]
    pending_deltas = [dict() for _ in range(total_oil_steps)]
    pending_meta = [{"steps": 0, "moved": 0.0} for _ in range(total_oil_steps)]

    def _record_ballast(before_fill, after_fill, moved):
        # ★ 关键修复：索引必须取自 env.current_step（当前正在处理的油阶段），
        #   而不是一个从不递增的 sched_idx。此前 sched_idx 初始化为 0 之后**从未
        #   自增**，导致整条轨迹的压载动作全部被记进第 0 个油阶段、其余阶段全为
        #   空——落盘的方案因此完全不是实际执行的轨迹，real_sim_eval 复评时
        #   第 1 个阶段就不安全、rho_safe 恒为 0。
        # the oil load for the operation being adjusted has already advanced current_step,
        # so the operation index is one less than the step counter
        i = int(env.current_step) - 1
        if i < 0 or i >= total_oil_steps:
            return
        for t in range(len(before_fill)):
            d = float(after_fill[t]) - float(before_fill[t])
            if abs(d) > 1e-12:
                pending_deltas[i][t] = pending_deltas[i].get(t, 0.0) + d
        pending_meta[i]["steps"] += 1
        pending_meta[i]["moved"] += float(moved)

    print(f"\n===== test_loading 开始 (mode={ACTION_MODE}) =====")
    with tqdm(total=total_oil_steps, desc="Loading execution") as pbar:
        for _ in range(max_total_steps):
            if done and env.current_step >= env.T:
                break
            if env.phase == 1 and env.current_step >= env.T:
                break
            if env.phase == 0:
                if env.is_safe():
                    env.phase = 1
                    continue
                mask = fast_get_action_mask(env)
                if not np.any(mask):
                    failure_reason = (failure_reason or "no_feasible_ballast_action")
                    env.phase = 1
                    continue
                action, guidance, has_guidance = choose_action(
                    env, agent, state, mask, attempt_count=attempts)
                attempts += 1
                _before_fill = env.ballast_fill.copy()
                state, reward, done, info = env.step(action)
                moved = float(info.get("ballast_moved", 0.0))
                total_ballast += moved
                _record_ballast(_before_fill, env.ballast_fill, moved)
                log.append({
                    "step": env.current_step - 1, "oil_action": "",
                    "ballast_action": info.get("action_desc", ""),
                    "ballast_action_idx": int(action),
                    "trim": env.trim, "heel": env.heel, "gm": env.gm,
                    "maxsfp": env.maxsfp, "maxbmp": env.maxbmp,
                    "ballast_moved": moved,
                    "clipped": bool(info.get("clipped", False)),
                    "is_safety_attempt": True, "attempt_num": attempts,
                    "failure_reason": info.get("failure_reason"),
                })
                if moved <= 0:
                    noop_streak += 1
                else:
                    noop_streak = 0
                if info.get("failure_reason"):
                    failure_reason = info["failure_reason"]
                    env.phase = 1
                    noop_streak = 0
                    continue
                if noop_streak >= max_noop_steps:
                    repair_actions = beam_search_repair(
                        env, config, max_depth=repair_max_depth,
                        beam_width=repair_beam_width,
                        allow_budget_relax=repair_budget_relax)
                    if repair_actions:
                        for a in repair_actions:
                            if env.is_safe():
                                break
                            state, reward, done, info = env.step(a)
                            moved_r = float(info.get("ballast_moved", 0.0))
                            total_ballast += moved_r
                            _record_ballast(_before_fill, env.ballast_fill,
                                            moved_r)
                            attempts += 1
                            log.append({
                                "step": env.current_step - 1,
                                "oil_action": "",
                                "ballast_action": info.get("action_desc", "") + " [repair]",
                                "trim": env.trim, "heel": env.heel, "gm": env.gm,
                                "maxsfp": env.maxsfp, "maxbmp": env.maxbmp,
                                "ballast_moved": moved_r,
                                "clipped": bool(info.get("clipped", False)),
                                "is_safety_attempt": True,
                                "attempt_num": attempts, "failure_reason": None,
                            })
                            if done or info.get("failure_reason"):
                                break
                        noop_streak = 0
                        if done:
                            if info.get("failure_reason"):
                                failure_reason = info["failure_reason"]
                            env.phase = 1
                            continue
                    else:
                        failure_reason = (failure_reason or "no_effective_ballast_action")
                        env.phase = 1
                        continue
            else:
                if env.current_step >= env.T:
                    break
                tank_idx, stage_idx = env.oil_order[env.current_step]
                oil_desc = f"Load Oil Tank {tank_idx + 1}, Stage {stage_idx + 1}"
                prev_step = env.current_step
                state, reward, done, info = env.step(0)
                if env.current_step == prev_step and env.current_step < env.T:
                    env.current_step += 1
                log.append({
                    "step": env.current_step - 1, "oil_action": oil_desc,
                    "ballast_action": "",
                    "trim": env.trim, "heel": env.heel, "gm": env.gm,
                    "maxsfp": env.maxsfp, "maxbmp": env.maxbmp,
                    "ballast_moved": 0.0, "clipped": False,
                    "is_safety_attempt": False, "attempt_num": 0,
                    "failure_reason": info.get("failure_reason"),
                })
                # 安全到达该油阶段则计入 rho_safe（与 GA 口径一致）
                # rho is latched at the first unsafe boundary and never raised again
                if first_unsafe_step < 0:
                    if env.is_safe():
                        last_safe_step = env.current_step
                    else:
                        first_unsafe_step = env.current_step
                pbar.update(1)
                noop_streak = 0
                attempts = 0
                if info.get("failure_reason"):
                    failure_reason = info["failure_reason"]
                if done and env.current_step >= env.T:
                    break
                done = False
    final_safe = env.is_safe()
    # canonical definition: derived from the first unsafe boundary, so a trajectory that is unsafe
    # early and safe afterwards does not report a raised rho
    final_rho_safe = rho_from_first_unsafe(
        first_unsafe_step if first_unsafe_step >= 0 else None, env.T)

    # 兜底：记录到的压载动作数多于记录的油阶段数时，把最后一个油阶段的
    # 部分/尾部压载并入，保证方案覆盖到 30 个油阶段，便于离线复评。
    recorded_ops = sum(1 for e in log if not e.get("is_safety_attempt"))
    if total_oil_steps > 0 and recorded_ops < total_oil_steps:
        tail_idx = total_oil_steps - 1
        for i in range(recorded_ops, tail_idx):
            for t, d in pending_deltas[i].items():
                pending_deltas[tail_idx][t] = \
                    pending_deltas[tail_idx].get(t, 0.0) + d
            pending_meta[tail_idx]["steps"] += pending_meta[i]["steps"]
            pending_meta[tail_idx]["moved"] += pending_meta[i]["moved"]

    print(f"\n===== Loading Finished =====")
    print(f"  rho_safe = {final_rho_safe:.3f} "
          f"(安全到达 {last_safe_step}/{env.T} 个油阶段)")
    print(f"  safe = {final_safe}")
    print(f"  failure = {failure_reason}")
    print(f"  total ballast moved = {total_ballast:.2f}")
    return log, {
        "oil_order": sched_order,
        "initial_ballast": sched_init_ballast,
        "initial_oil": sched_init_oil,
        "per_op_deltas": pending_deltas,
        "per_op_meta": pending_meta,
        "failure_reason": failure_reason,
        "final_safe": bool(final_safe),
        "total_ballast": float(total_ballast),
        "steps": env.current_step,
        # 收尾整定之后的状态，也就是环境真正的终态。
        #
        # 环境中"加载第 i 阶段后整定"与"加载第 i+1 阶段前整定"是同一次调整，所以前 T-1 个平衡态可以由
        # 后一阶段的整定还原；只有最后一个阶段的收尾整定没有下一阶段来接，必须在这里单独记下来。少了它，
        # "满载且平衡"这个状态在方案里就不存在，而满载正是结构量最极端的工况。
        "settle": {
            "ballast_fill": [float(v) for v in env.ballast_fill],
            "oil_fill": [float(v) for v in env.oil_fill],
            "safe": bool(env.is_safe()),
            "steps": int(env.current_step),
        },
    }


# ============================================================
# 调度方案记录（供真仿真器离线复评）
# ============================================================

def flatten_trace_to_ops(trace):
    """把 test_loading 的逐步 trace 压平成紧凑的操作序列。

    输出 [{'kind': 'ballast'|'oil', 'tank': int|None, 'stage': int|None}, ...]，
    与 rl_env_hybrid 的执行顺序一致：一个油阶段前可有若干压载动作。
    压载舱号优先取 trace 里记录的 ballast_action_idx（精确），
    只有在旧格式没有该字段时才回退到从动作描述文本解析。
    """
    ops = []
    for e in trace:
        if e.get("is_safety_attempt"):
            tank = None
            idx = e.get("ballast_action_idx")
            num_levels = num_levels_hint()
            if idx is not None and num_levels:
                tank = int(idx) // (2 * num_levels) if idx >= 0 else None
            if tank is None:
                mm = re.search(r"Tank\s+(\d+)",
                               str(e.get("ballast_action", "")))
                if mm:
                    tank = int(mm.group(1)) - 1
            ops.append({
                "kind": "ballast", "tank": tank, "stage": None,
                "moved": float(e.get("ballast_moved", 0.0) or 0.0),
                "desc": _action_desc_of(e),
            })
        else:
            tank = stage = None
            mo = re.search(r"Oil Tank\s+(\d+),\s*Stage\s+(\d+)",
                           str(e.get("oil_action", "")))
            if mo:
                tank = int(mo.group(1)) - 1
                stage = int(mo.group(2)) - 1
            ops.append({"kind": "oil", "tank": tank, "stage": stage})
    return ops


# 动作编码所需的档位数（与 rl_env_hybrid 的 action 编码一致：
#   action = tank * (2 * num_levels) + direction * num_levels + level）
_NUM_LEVELS_HINT = None


def set_num_levels_hint(n):
    global _NUM_LEVELS_HINT
    _NUM_LEVELS_HINT = int(n) if n else None


def num_levels_hint():
    global _NUM_LEVELS_HINT
    if _NUM_LEVELS_HINT is None:
        try:
            with open("config_ver1.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            _NUM_LEVELS_HINT = len(cfg["rl"]["step_levels"])
        except Exception:
            _NUM_LEVELS_HINT = 0
    return _NUM_LEVELS_HINT


def _action_desc_of(entry):
    """从 trace 条目里取出动作描述文本（兼容几种旧/新字段名）。"""
    for key in ("action_desc", "ballast_action", "action", "desc"):
        v = entry.get(key)
        if v:
            return str(v)
    return ""


def merge_by_oil_stage(ops, initial_ballast, total_oil_ops):
    """把压载动作按"下一个油阶段"分组并合并为净变化。

    返回 (per_op_deltas, per_op_meta)：
      per_op_deltas[i] = {tank: 该油阶段前的压载净变化}
      per_op_meta[i]   = {'steps': 压载步数, 'moved': 压载移动量合计}

    说明：首选路径（test_loading 内的 _record_ballast）直接用 env 的精确浮点
    计算 delta，不经过字符串解析。本函数是给只有文本/移动量的 trace 用的兜底，
    会从 "Tank k: +10.0%" 这类描述里解析符号与幅度；解析不到时再用 moved。
    """
    # 归组规则：一段压载动作属于它**之后**要执行的那个油阶段，因此
    # offset 应在"遇到油动作时"递增，而不是先递增再记录——否则第 0 个油阶段的
    # 压载会被记到第 1 个阶段，最后一个阶段的压载则被整个丢掉（旧实现的 bug：
    # 落盘结果变成 op0 吃掉全部步数、其余阶段为空）。
    offset = 0
    deltas = [dict() for _ in range(total_oil_ops)]
    meta = [{"steps": 0, "moved": 0.0} for _ in range(total_oil_ops)]
    # 逐舱推演的当前充满率（用于把动作描述里的 % 换算成真实 delta 并做 [0,1] 截断）
    ballast = [float(v) for v in initial_ballast]

    def _acc(i, tank, delta):
        deltas[i][tank] = deltas[i].get(tank, 0.0) + delta
        meta[i]["steps"] += 1
        meta[i]["moved"] += abs(delta)

    for o in ops:
        if o["kind"] == "oil":
            offset += 1
            continue
        # 该油阶段之前的压载：累积到第 (number of oil ops seen so far) 段
        if offset >= total_oil_ops:
            continue
        tank = o.get("tank")
        moved = float(o.get("moved", 0.0) or 0.0)
        if tank is None or not (0 <= tank < len(ballast)):
            meta[offset]["steps"] += 1
            continue
        delta = None
        mm = re.search(r"([+-])(\d+(?:\.\d+)?)\s*%", _action_desc_of(o))
        if mm:
            mag = float(mm.group(2)) / 100.0
            delta = mag if mm.group(1) == "+" else -mag
        elif moved > 0.0:
            # 拿不到方向时按 moved 兜底（方向未知，取正）
            delta = moved
        if delta is None:
            meta[offset]["steps"] += 1
            continue
        old = ballast[tank]
        ballast[tank] = min(1.0, max(0.0, old + delta))
        _acc(offset, tank, ballast[tank] - old)

    per_op_deltas = deltas
    per_op_meta = meta
    return per_op_deltas, per_op_meta


def record_probe_schedule(trace, config, oil_order, initial_ballast, initial_oil,
                          meta, out_dir="runs/schedules", record=None):
    """把一条执行轨迹（合并压载动作后）落盘为 *.schedule.json。

    参数按位置传入，便于在 main 与实验脚本里复用；返回写出的路径（失败则 None）。

    record：test_loading 返回的第二个元素（dict）。给定时直接使用它里面
    `per_op_deltas` / `per_op_meta` —— 那是基于 env 的精确浮点得到的净变化。
    否则才退回 `merge_by_oil_stage`，那条路径要从动作文本 "Tank k: +10.0%"
    反推方向与幅度，且拿不到方向时按 +moved 兜底，结果可能与真实执行不一致。
    """
    try:
        import schedule_io
    except ImportError as e:
        print(f"[record] 无法导入 schedule_io，跳过方案保存: {e}")
        return None

    T = len(oil_order)
    if isinstance(record, dict) and record.get("per_op_deltas") is not None:
        per_op_deltas = record["per_op_deltas"]
        per_op_meta = record.get("per_op_meta") or [{} for _ in range(T)]
    else:
        ops = flatten_trace_to_ops(trace)
        per_op_deltas, per_op_meta = merge_by_oil_stage(ops, initial_ballast, T)

    full_meta = dict(meta or {})
    full_meta.setdefault("stage_increments",
                         [float(s) for s in config.get("stages", [0.4, 0.3, 0.3])])
    rec = schedule_io.build_schedule_record(
        oil_order=oil_order,
        initial_ballast=initial_ballast,
        initial_oil=initial_oil,
        per_op_deltas=per_op_deltas,
        per_op_meta=per_op_meta,
        meta=full_meta,
    )
    method = full_meta.get("method", "unknown")
    probe = full_meta.get("probe", "probe")
    path = Path(out_dir) / method / f"{probe}.schedule.json"
    schedule_io.save_schedule(rec, path)
    print(f"[record] 方案已保存: {path}")
    return path


def save_schedule(log, config, prefix=None):
    if prefix is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"schedule_{timestamp}"
    else:
        base_name = prefix
    json_file = f"{base_name}.json"
    data = {
        "timestamp": datetime.now().isoformat(),
        "action_mode": ACTION_MODE,
        "config": {
            "n_oil": config["ship"]["n_oil"],
            "n_ballast": config["ship"]["n_ballast"],
            "stages": config["stages"],
            "step_levels": config["rl"]["step_levels"],
            "max_ballast_steps_per_oil": config["rl"]["max_ballast_steps_per_oil"],
            "tank_limit": config["rl"].get("tank_limit", 3),
        },
        "log": convert_to_serializable(log),
    }
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved: {json_file}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ga", action="store_true")
    parser.add_argument("--sequence-file", type=str, default="best_sequence.json")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-prefix", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--mode", type=str, default="hybrid",
                        choices=["guidance", "hybrid"])
    parser.add_argument("--hybrid-weight", type=float, default=3.0)
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--refine-topk", type=int, default=5)
    parser.add_argument("--refine-max-tail", type=int, default=5)
    parser.add_argument("--refine-max-perms", type=int, default=100)
    parser.add_argument("--method", type=str, default=None,
                        help="方法名（写入方案 meta，用于真仿真器复评汇总）")
    parser.add_argument("--probe", type=str, default=None,
                        help="方案名（默认用 output-prefix 或时间戳）")
    parser.add_argument("--schedule-dir", type=str, default="runs/schedules",
                        help="方案保存根目录；0/None 表示不保存")
    parser.add_argument("--no-record", action="store_true",
                        help="不保存可复评的调度方案")
    args = parser.parse_args()

    set_action_mode(args.mode, args.hybrid_weight)

    with open("config_ver1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.workers is not None:
        config.setdefault("ga", {})["num_workers"] = args.workers
    if args.compile:
        config.setdefault("rl", {})["compile_inference"] = True
    set_num_levels_hint(len(config["rl"]["step_levels"]))

    method = args.method
    if method is None:
        method = Path(args.model).stem if args.model else "herlss"
    probe = args.probe or args.output_prefix or f"{method}_{args.mode}"

    print("Loading optimized surrogate...")
    surrogate, _ = load_fnn_surrogate(config)
    print("Loading optimized Actor...")
    agent = load_agent(config, model_path=args.model)

    topk_seqs = []
    if not args.skip_ga:
        env = TankerLoadingEnv(config, surrogate)
        ga = GeneticAlgorithm(config=config, env=env, agent=agent, surrogate=surrogate)
        print(f"\nGA: pop={ga.pop_size}, gen={ga.generations}, workers={ga.num_workers}")
        if agent.device.type == "cuda":
            state_dim = env.state_dim
            action_dim = env.action_size
            dummy_states = np.zeros((min(ga.pop_size, 32), state_dim), dtype=np.float32)
            dummy_masks = np.ones((min(ga.pop_size, 32), action_dim), dtype=np.bool_)
            with torch.inference_mode():
                _ = agent.select_actions(dummy_states, dummy_masks, deterministic=True)
            torch.cuda.synchronize()
        best_seq, best_fitness, topk_seqs, _elites = ga.run()
        print(f"Best sequence: fitness={best_fitness:.2f}")
        if (not args.no_refine) and topk_seqs:
            refined_seq = refine_after_ga(
                config, surrogate, agent, topk_seqs,
                topk_select=args.refine_topk,
                max_tail=args.refine_max_tail,
                max_perms=args.refine_max_perms)
            if refined_seq is not None:
                best_seq = refined_seq
        # backward repair
        if config.get('ga', {}).get('backward_repair', True):
            K = int(config.get('ga', {}).get('backward_repair_K', 3))
            n_perms = int(config.get('ga', {}).get('backward_repair_perms', 64))
            best_seq = backward_repair(config, surrogate, agent, best_seq,
                                        K=K, n_perms=n_perms, seed=42)
        with open("best_sequence.json", "w", encoding="utf-8") as f:
            json.dump(best_seq, f, ensure_ascii=False)
        with open("best_sequences_topk.json", "w", encoding="utf-8") as f:
            json.dump([[[int(t), int(s)] for (t, s) in seq] for seq in topk_seqs],
                       f, ensure_ascii=False, indent=2)
    else:
        with open(args.sequence_file, "r", encoding="utf-8") as f:
            best_seq = json.load(f)
        best_seq = [(int(item[0]), int(item[1])) for item in best_seq]

    trace, record = test_loading(config, surrogate, agent, best_seq)
    save_schedule(trace, config, prefix=args.output_prefix)

    # 保存可被真仿真器复评的调度方案（压载动作按油阶段合并）
    if not args.no_record and args.schedule_dir not in (None, "", "0", "None"):
        record_probe_schedule(
            trace, config, record["oil_order"],
            record["initial_ballast"], record["initial_oil"],
            meta={
                "method": method,
                "probe": probe,
                "model": args.model or config["model_paths"]["rl_actor"],
                "action_mode": ACTION_MODE,
                "hybrid_weight": globals().get("HYBRID_GUIDANCE_WEIGHT"),
                "mode_args": {"mode": args.mode},
                "surrogate_dir": config["model_paths"]["surrogate"],
                "use_finetuned": bool(
                    config.get("surrogate", {}).get("use_finetuned", False)),
                "final_safe": record["final_safe"],
                "failure_reason": record["failure_reason"],
                "sim_total_ballast": record["total_ballast"],
                "steps": record["steps"],
                "config_file": "config_ver1.yaml",
            },
            out_dir=args.schedule_dir,
            record=record,
        )


if __name__ == "__main__":
    main()
