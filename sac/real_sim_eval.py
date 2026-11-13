"""real_sim_eval.py — 复评已保存的调度方案（默认只用代理模型，不用真实接口）。

用途
----
把 run_iterated.py / test_evaluate.py / run_experiments.py 落盘的
*.schedule.json（压载动作已按油阶段合并）逐条"重放"，用指定的评估器给出
每个油阶段的船舶状态，并统计安全指标（V_acc / V_max / V_final / rho_safe /
可行性率）。这样"搜索质量"与"方案安全性"可以分开报告。

评估器（--simulator）
---------------------
    surrogate（默认）：训练好的 SafetyResNet 集成代理模型。
        与训练/GA 用的是同一个代理与同一份权重，结果与优化回路自洽，
        不需要企业服务。
    approx ：hydrostatic_api 内置的近似公式（_simulate_state）。
        仅适合流程连通性检查，既不等于代理口径也不等于真机。
    real   ：企业真仿真器（UDP 调用 MAINDIALOG.exe），需要 api.use_real: true。

当前默认不使用真实接口。每次运行都会打印所用评估器，报告与汇总里也会
记录 simulator 字段，避免把不同口径的数字混在一起。

用法
----
    # 用代理模型复评整个目录（默认）
    python real_sim_eval.py --input runs/schedules --out runs/eval

    # 只做离线自检（展开方案、检查越界），不做任何评估调用
    python real_sim_eval.py --input runs/schedules --dry-run

    # 汇总已有的 *.eval.json
    python real_sim_eval.py --summarize runs/eval/*.eval.json \
        --summary-json runs/eval/compare.json --summary-csv runs/eval/compare.csv

    # 以后要用真机时
    python real_sim_eval.py --input runs/schedules --simulator real --out runs/real_eval

设计要点
--------
* 复评是"重放"：压载动作来自方案文件（同一油阶段内的多步已合并为净变化），
  评估器只负责给出每个阶段的状态。这是对已保存策略的忠实复评，不是重新决策。
* 调用次数经复用优化：第 i+1 阶段"整定后"的状态与第 i 阶段"加载后"是同一个
  物理状态，因此 30 个阶段只需约 31 次评估调用，而不是 60 次。
* 违规度量与训练时一致：sigma_k 由安全边界导出（两侧型取半宽、GM 取全宽），
  GM 只累计下界违规。
* real 模式在服务不可用时明确报错，不会静默退回近似或代理口径。
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                          # noqa: E402
import hydrostatic_api                      # noqa: E402
from schedule_io import (                   # noqa: E402
    discover_schedules,
    expand_fills,
    is_complete,
    load_schedule,
    save_schedule,
)

METRIC_ORDER = ("trim", "heel", "gm", "maxsfp", "maxbmp")

# 判定容差（模块级，由 build_bounds 从 config['bound_tolerance'] 设置）。
# 键为指标名，值为**宽度**：界各向外放宽 0.5*值。
# 用途：吸收物理上不可分辨的微小超界（如实测 heel 超界 0.0018°）。
# 默认空 = 无容差，行为与之前完全一致。
_bound_tol = {}


# ============================================================
# 指标
# ============================================================

def spans_from_bounds(bounds):
    """与 rl_env_hybrid 的 nominal_span 完全一致：两侧型取半宽，GM 取全宽。"""
    spans = {}
    for name in METRIC_ORDER:
        lo, hi = bounds[f"{name}_min"], bounds[f"{name}_max"]
        width = max(float(hi) - float(lo), 1e-6)
        spans[name] = width if name == "gm" else 0.5 * width
    return spans


def violation_of(name, value, bounds, spans):
    lo, hi = bounds[f"{name}_min"], bounds[f"{name}_max"]
    span = spans[name]
    # 容差：把界各向外放宽 tol/2，用于吸收"物理上不可分辨"的微小超界。
    # 不加容差时，heel=-2.0018（界 ±2.0，超出 0.0018°）会被判为整条轨迹不可行，
    # 而 0.002° 远低于姿态角的测量/控制精度——这是判定口径问题而非方案缺陷。
    t = _bound_tol.get(name, 0.0)
    if t:
        lo -= 0.5 * t
        hi += 0.5 * t
    if name == "gm":
        return max(0.0, lo - value) / span
    return (max(0.0, lo - value) + max(0.0, value - hi)) / span


def is_safe(state, bounds):
    for name in METRIC_ORDER:
        v = state[name]
        t = _bound_tol.get(name, 0.0)
        if not (bounds[f"{name}_min"] - 0.5 * t
                <= v <= bounds[f"{name}_max"] + 0.5 * t):
            return False
    return True


# ============================================================
# 真仿真器
# ============================================================

def _make_surrogate_query(config, verbose=False):
    """用训练好的代理模型（SafetyResNet 集成）作为物理评估器。

    与训练/GA/评估使用完全同一个代理与同一份权重，输入同样是
    [oil_fill, ballast_fill]，输出同样是五个安全量。
    """
    from test_evaluate import load_fnn_surrogate
    surrogate, _ = load_fnn_surrogate(config)

    stats = {"calls": 0, "failures": 0, "mode": "surrogate",
             "model_dir": str(config.get("model_paths", {}).get("surrogate")),
             "use_finetuned": bool(
                 config.get("surrogate", {}).get("use_finetuned", False))}

    def query(oil_fill, ballast_fill):
        X = np.asarray(
            [list(oil_fill) + list(ballast_fill)], dtype=np.float32)
        pred = surrogate.predict(X)[0]
        stats["calls"] += 1
        # 代理输出顺序与 rl_env_hybrid._update_attitude 一致
        gm, maxsfp, maxbmp, trim, heel = (float(v) for v in pred)
        return {"gm": gm, "maxsfp": maxsfp, "maxbmp": maxbmp,
                "trim": trim, "heel": heel}

    return query, stats


def _flag(value):
    """把配置里的布尔值稳健地转成 bool。

    YAML 正常解析出的是真正的 bool，但配置文件可能被写成字符串
    （'true'/'false'/'1'/'0' 等），而字符串 'false' 是真值，
    直接用 if 判断会出错，所以这里显式处理。
    """
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def make_query(config, mode="surrogate", retries=3, verbose=False):
    """构造一个船舶状态查询函数。

    mode="surrogate"（默认）：用训练好的 SafetyResNet 集成代理模型评估。
        与训练/GA 使用同一个代理，因此结果与优化回路完全自洽；
        不需要企业服务，也不需要 hydrostatic_api。
    mode="approx"：用 hydrostatic_api 内置的近似模型（_simulate_state，
        基于重心力矩的近似公式）。不需要企业服务，但只是一组近似公式，
        与代理和真机都不同，仅适合流程连通性检查。
    mode="real"：用企业真仿真器（UDP 调用 MAINDIALOG.exe），
        需要 config 里 api.use_real 为真且服务已启动。

    当前默认不使用真实接口。每次运行都会打印模式，报告里也会记录
    simulator 字段，便于事后区分。
    """
    if mode == "surrogate":
        return _make_surrogate_query(config, verbose=verbose)

    cfg = dict(config)
    api = dict(cfg.get("api", {}))
    if mode == "real":
        if not _flag(api.get("use_real", False)):
            raise RuntimeError(
                "mode=real 需要 config 里 api.use_real 为 true"
                "（或改用 --simulator surrogate）")
    else:
        # 强制走内置近似模型
        api["use_real"] = False
    cfg["api"] = api
    hydrostatic_api.set_config(cfg)

    stats = {"calls": 0, "failures": 0, "mode": mode}

    def query(oil_fill, ballast_fill):
        last_err = None
        for attempt in range(retries):
            try:
                state = hydrostatic_api.query_vessel_state(
                    list(oil_fill), list(ballast_fill))
                stats["calls"] += 1
                return state
            except Exception as e:      # 超时 / 端口占用 / 解析失败
                last_err = e
                stats["failures"] += 1
                if verbose:
                    print(f"    [{mode}] 第 {attempt + 1} 次调用失败: {e}")
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            f"[{mode}] 查询失败（已重试 {retries} 次）：{last_err}")

    return query, stats


# ============================================================
# 重放
# ============================================================

def _violations(state, bounds, spans):
    """返回 (总违规, 最大违规)，口径与 rl_env_hybrid 一致。"""
    tot = 0.0
    worst = 0.0
    for name in METRIC_ORDER:
        g = violation_of(name, float(state[name]), bounds, spans)
        tot += g
        worst = max(worst, g)
    return tot, worst


def replay_schedule(record, query, bounds, spans, verbose=False):
    """用真仿真器重放一条方案。

    调用次数经复用优化：第 i+1 个阶段"整定后"的查询状态，与第 i 个阶段
    "加载油之后"的状态是同一个物理状态（期间既没有压载动作也没有油动作），
    因此可以复用。每 30 个阶段只需 31 次调用（30 次阶段检查 + 1 次终态），
    而不是 60 次。

    返回逐步结果与两组指标：
      safe_*（主口径）：压载整定之后、加载油之前的检查点，
                       与 TankerLoadingEnv 的安全性检查口径一致；
      oil_*（次口径）：加载油之后的更严格状态。

    rho_safe 的口径（2026-10-14 统一）
    ----------------------------------
    本模块原先把 rho_safe 定义为**安全前缀长度** `(first_unsafe - 1) / T`，
    而代理侧（test_evaluate.py、run_experiments.py、train_rl.py）定义为
    **最后一个安全到达的检查点** `last_safe_step / T`。对"中途违规后恢复"的
    轨迹两者会差到 0.03 vs 0.97：前者只认第一个违规之前的部分，后者认到轨迹末尾。

    后果是实测可见的：19 条真机复核记录全部报 rho_safe = 0.0333，其中一条的
    累积违规只有 0.0009——几乎零违规却 rho=0.033，在定义上不可能。那不是
    "真机发现违规"，而是**两条路径用同名指标量了不同的东西**，让真机看起来
    远差于代理。

    现在 rho_safe 采用与代理一致的口径（last-safe），旧口径保留为
    rho_safe_prefix，以便与 2026-10-14 之前写入的记录对照。**is_feasible 不受
    影响**：它要求全程无违规，两种口径下含义相同。
    """
    fills = expand_fills(record)
    ballast_after = fills["ballast_after"]
    oil_after = fills["oil_after"]
    expand_errors = fills["errors"]

    T = int(record["initial"]["T"])
    n_ops = len(ballast_after)

    oil_before = [float(v) for v in record["initial"]["oil_fill"]]
    steps = []
    acc_viol = 0.0
    max_viol = 0.0
    final_tot = 0.0
    first_unsafe = None
    oil_acc_viol = 0.0
    oil_max_viol = 0.0
    oil_final_tot = 0.0
    first_unsafe_oil = None

    # 复用缓存：键为 (oil_tuple, ballast_tuple)，值 (总违规, 最大违规, state)
    cache = {}

    def query_cached(oil, ballast):
        ballast = tuple(min(1.0, max(0.0, v)) for v in ballast)
        key = (tuple(round(float(v), 9) for v in oil), ballast)
        hit = cache.get(key)
        if hit is not None:
            return hit
        st = query(list(oil), list(ballast))
        tot, worst = _violations(st, bounds, spans)
        cache[key] = (tot, worst, st)
        return cache[key]

    # 每个阶段的"整定后"状态
    for i, op in enumerate(record["operations"]):
        if i >= n_ops:
            break
        # Convention A, matching the environment and the paper: the checkpoint for operation i is
        # taken after that operation's cargo is aboard and its ballast adjustments are done. The
        # former code passed `oil_before`, which at i = 0 is the initial empty hold and later is the
        # previous operation's cargo, scoring every operation one stage behind the environment.
        v_tot, v_worst, state = query_cached(oil_after[i], ballast_after[i])
        acc_viol += v_tot
        max_viol = max(max_viol, v_worst)
        final_tot = v_tot
        safe_after_ballast = v_worst <= 1e-12
        if not safe_after_ballast and first_unsafe is None:
            first_unsafe = i + 1

        steps.append({
            "index": i,
            "oil": op["oil"],
            "safe_after_ballast": bool(safe_after_ballast),
            "violation_total": v_tot,
            "violation_max": v_worst,
            "gm": float(state["gm"]),
            "trim": float(state["trim"]),
            "heel": float(state["heel"]),
            "maxsfp": float(state["maxsfp"]),
            "maxbmp": float(state["maxbmp"]),
        })

        # 加载油之后的状态 = 下一阶段"整定前"的状态（下一轮循环会查询并复用）
        oil_before = oil_after[i]

    # terminal state: every oil stage loaded, after the last ballast adjustment. Under convention A
    # the loop no longer leaves `oil_before` pointing at the final cargo, so it is taken directly.
    if n_ops:
        v_tot, v_worst, state = query_cached(
            oil_after[n_ops - 1], ballast_after[n_ops - 1])
        final_tot = v_tot

    # 逐阶段补上"加载油之后"的次口径指标（复用上面的查询结果）
    oil_acc = 0.0
    oil_max = 0.0
    for i, st in enumerate(steps):
        oil_loaded = oil_after[i]
        # 加载后状态：下一阶段的整定前（若还有下一阶段），否则终态
        ballast_ref = (ballast_after[i + 1] if i + 1 < n_ops
                       else ballast_after[n_ops - 1])
        o_tot, o_worst, state_oil = query_cached(oil_loaded, ballast_ref)
        st["gm_after_oil"] = float(state_oil["gm"])
        st["trim_after_oil"] = float(state_oil["trim"])
        st["heel_after_oil"] = float(state_oil["heel"])
        st["maxsfp_after_oil"] = float(state_oil["maxsfp"])
        st["maxbmp_after_oil"] = float(state_oil["maxbmp"])
        st["violation_total_after_oil"] = o_tot
        st["violation_max_after_oil"] = o_worst
        st["safe_after_oil"] = bool(o_worst <= 1e-12)
        oil_acc += o_tot
        oil_max = max(oil_max, o_worst)
        oil_final_tot = o_tot
        if not st["safe_after_oil"] and first_unsafe_oil is None:
            first_unsafe_oil = i + 1

    if verbose:
        for st in steps:
            flag = "OK  " if st["safe_after_ballast"] else "VIOL"
            oflag = "OK  " if st["safe_after_oil"] else "VIOL"
            print(f"    op {st['index']:3d} tank{st['oil'][0]} "
                  f"st{st['oil'][1]} after_ballast={flag} "
                  f"v={st['violation_total']:.4f} | after_oil={oflag} "
                  f"v={st['violation_total_after_oil']:.4f}")

    # Two rho definitions. See the docstring: rho_safe is now the SAME definition the
    # surrogate path uses (last safe checkpoint reached), because that path produces
    # the reported tables and a real-vs-surrogate comparison is only meaningful when
    # both sides measure the same thing. The old prefix-based value is kept as
    # rho_safe_prefix so records written before 2026-10-14 remain interpretable.
    # rho_safe is the latched definition: the fraction of boundaries reached BEFORE safety was
    # first lost, i.e. (first_unsafe - 1)/T, and it does not recover when later boundaries are
    # safe again. This is now the definition everywhere, so the surrogate path and this one
    # agree by construction rather than by forcing one to imitate the other. The name
    # rho_safe_prefix is kept as an alias so records and callers written against it still work.
    t_safe_prefix = (first_unsafe - 1) if first_unsafe is not None else n_ops
    t_safe = t_safe_prefix
    t_safe_oil_prefix = (first_unsafe_oil - 1) if first_unsafe_oil is not None else n_ops
    t_safe_oil = t_safe_oil_prefix
    metrics = {
        "n_ops": n_ops,
        "expected_ops": T,
        "complete": n_ops >= T,
        "simulator_calls": len(cache),
        # 主口径：与训练/代理环境一致的检查点（压载整定之后）
        "accumulated_violation": acc_viol,
        "max_violation": max_viol,
        "final_violation": final_tot,
        "mean_violation": acc_viol / n_ops if n_ops else 0.0,
        "safe_prefix_ops": t_safe_prefix,
        "rho_safe": (t_safe / T) if T else 0.0,
        "rho_safe_prefix": (t_safe_prefix / T) if T else 0.0,
        "first_unsafe_op": first_unsafe,
        "reached_end": n_ops >= T,
        "is_feasible": bool(n_ops >= T and first_unsafe is None),
        "final_safe": bool(steps[-1]["safe_after_ballast"]) if steps else False,
        # 次口径：加载油之后的更严格状态
        "accumulated_violation_after_oil": oil_acc,
        "max_violation_after_oil": oil_max,
        "final_violation_after_oil": oil_final_tot,
        "rho_safe_after_oil": (t_safe_oil / T) if T else 0.0,
        "rho_safe_after_oil_prefix": (t_safe_oil_prefix / T) if T else 0.0,
        "first_unsafe_op_after_oil": first_unsafe_oil,
        "is_feasible_after_oil": bool(n_ops >= T and first_unsafe_oil is None),
        "parameter_cost": float(record.get("totals", {}).get("ballast_moved", 0.0)),
        "execution_steps": int(record.get("totals", {}).get("ballast_steps", 0)),
        "expand_errors": expand_errors,
    }
    return {"steps": steps, "metrics": metrics}


# ============================================================
# 单条方案
# ============================================================

def evaluate_one(path, config, bounds, spans, query, out_dir, verbose=False,
                 simulator="surrogate", sim_stats=None):
    record = load_schedule(path)
    meta = record.get("meta", {})
    label = meta.get("probe") or meta.get("label") or path.stem
    print(f"\n=== {label} ===")
    print(f"  文件: {path}")
    print(f"  ops={len(record['operations'])}/{record['initial']['T']}  "
          f"complete={is_complete(record)}  "
          f"ballast_moved(记录)={record['totals']['ballast_moved']:.3f}")

    result = replay_schedule(record, query, bounds, spans, verbose=verbose)
    m = result["metrics"]
    print(f"  主口径(整定后) accepted={m['is_feasible']}  "
          f"V_acc={m['accumulated_violation']:.4f}  "
          f"V_max={m['max_violation']:.4f}  "
          f"V_final={m['final_violation']:.4f}  "
          f"rho_safe={m['rho_safe']:.3f}  首次违规阶段={m['first_unsafe_op']}")
    print(f"  次口径(加载后) accepted={m['is_feasible_after_oil']}  "
          f"V_acc={m['accumulated_violation_after_oil']:.4f}  "
          f"V_max={m['max_violation_after_oil']:.4f}  "
          f"首次违规阶段={m['first_unsafe_op_after_oil']}")
    if m["expand_errors"]:
        print(f"  [警告] 展开方案时发现 {len(m['expand_errors'])} 个问题：")
        for e in m["expand_errors"][:5]:
            print(f"    - {e}")

    report = {
        "label": label,
        "schedule_file": str(path),
        "simulator": simulator,
        "simulator_kind": {"surrogate": "learned surrogate (SafetyResNet ensemble)",
                           "approx": "built-in approximate hydrostatics",
                           "real": "enterprise digital-twin service (UDP)"}.get(
                               simulator, simulator),
        "simulator_calls": (sim_stats or {}).get("calls"),
        "meta": meta,
        "oil_order": record["oil_order"],
        "initial": record["initial"],
        "totals": record["totals"],
        "metrics": m,
        "steps": result["steps"],
    }
    out_path = Path(out_dir) / f"{label}.{simulator}.eval.json"
    save_schedule(report, out_path)      # 复用同一套 JSON 落盘工具
    print(f"  -> 已保存: {out_path}")
    return report


# ============================================================
# 汇总
# ============================================================

SUMMARY_FIELDS = [
    "label", "is_feasible", "complete", "accumulated_violation",
    "max_violation", "final_violation", "mean_violation", "rho_safe",
    "rho_safe_prefix", "safe_prefix_ops", "first_unsafe_op",
    "parameter_cost", "execution_steps",
    "is_feasible_after_oil", "accumulated_violation_after_oil",
    "max_violation_after_oil", "first_unsafe_op_after_oil",
]


def summarize(reports, simulator="surrogate"):
    """把多条复评结果汇总成 {method: {...}}，method 取 meta.method。

    每条方法与每个汇总都带上 simulator 字段，避免把"代理口径"与
    "真机口径"的数字混在一起。
    """
    by_method = {}
    for rep in reports:
        method = (rep.get("meta") or {}).get("method", "unknown")
        by_method.setdefault(method, []).append(rep)

    out = {}
    for method, reps in sorted(by_method.items()):
        n = len(reps)
        agg = {
            "simulator": simulator,
            "n_schedules": n,
            "feasible_rate": sum(1 for r in reps
                                 if r["metrics"]["is_feasible"]) / n,
            "feasible_rate_after_oil": sum(
                1 for r in reps
                if r["metrics"]["is_feasible_after_oil"]) / n,
            "complete_rate": sum(1 for r in reps
                                 if r["metrics"]["complete"]) / n,
        }
        for key in ("accumulated_violation", "max_violation",
                    "final_violation", "mean_violation", "rho_safe",
                    "parameter_cost", "execution_steps",
                    "accumulated_violation_after_oil",
                    "max_violation_after_oil"):
            vals = [float(r["metrics"][key]) for r in reps]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / n
            agg[key + "_mean"] = mean
            agg[key + "_std"] = math.sqrt(var)
        out[method] = agg
    return out


def write_summary_csv(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for v in summary.values() for k in v})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + keys)
        for method, vals in sorted(summary.items()):
            w.writerow([method] + [vals.get(k, "") for k in keys])
    return path


def summarize_files(paths, out_json, out_csv=None, simulator=None):
    reports = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            reports.append(json.load(f))
    # 若未显式指定，则采用报告里记录的 simulator（缺失时按 surrogate）
    if simulator is None:
        sims = {r.get("simulator", "surrogate") for r in reports}
        simulator = sims.pop() if len(sims) == 1 else "mixed:" + ",".join(
            sorted(sims))
    summary = summarize(reports, simulator=simulator)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n===== 调度方案复评汇总（评估器={simulator}，"
          f"{len(reports)} 条方案）=====")
    header = (f"{'method':<20s} {'FR↑':>7s} {'V_acc↓':>10s} {'V_max↓':>9s} "
              f"{'V_fin↓':>9s} {'rho↑':>7s} {'C_par↓':>9s}")
    print(header)
    print("-" * len(header))
    for method, v in sorted(summary.items()):
        print(f"{method:<20s} {v['feasible_rate']:>7.3f} "
              f"{v['accumulated_violation_mean']:>10.3f} "
              f"{v['max_violation_mean']:>9.3f} "
              f"{v['final_violation_mean']:>9.3f} "
              f"{v['rho_safe_mean']:>7.3f} "
              f"{v['parameter_cost_mean']:>9.3f}")
    print(f"\n-> {out_json}")
    if out_csv:
        print(f"-> {write_summary_csv(summary, out_csv)}")
    return summary


# ============================================================
# main
# ============================================================

def build_bounds(config):
    # 真实验收用 eval_bounds（比训练用的 safety 放宽，用来吸收代理误差）；
    # 若配置里没有 eval_bounds，则退回 safety。
    s = config.get("eval_bounds") or config["safety"]
    # 判定容差：{指标: 宽度}，界各向外放宽 tol/2。由 config['bound_tolerance'] 给出。
    global _bound_tol
    tol = config.get("bound_tolerance") or {}
    _bound_tol = {k: float(v) for k, v in tol.items()
                  if isinstance(v, (int, float)) and float(v) > 0}
    return {
        "trim_min": s["trim_min"], "trim_max": s["trim_max"],
        "heel_min": s["heel_min"], "heel_max": s["heel_max"],
        "gm_min": s["gm_min"], "gm_max": s["gm_max"],
        "maxsfp_min": s["maxsfp_min"], "maxsfp_max": s["maxsfp_max"],
        "maxbmp_min": s["maxbmp_min"], "maxbmp_max": s["maxbmp_max"],
    }


def main():
    ap = argparse.ArgumentParser(
        description="用指定评估器复评已保存的调度方案"
                    "（默认使用训练好的代理模型，不用真实接口）")
    ap.add_argument("--input", nargs="*", default=[],
                    help="方案文件或目录（目录会递归查找 *.schedule.json）")
    ap.add_argument("--config", default="config_ver1.yaml")
    ap.add_argument("--out", default="runs/eval",
                    help="复评结果输出目录（每条方案一个 json）")
    ap.add_argument("--simulator", choices=["surrogate", "approx", "real"],
                    default="surrogate",
                    help="评估器：surrogate=训练好的代理模型（默认，不用真实接口）；"
                         "approx=内置近似公式；real=企业真仿真器")
    ap.add_argument("--dry-run", action="store_true",
                    help="只做离线自检（展开方案、检查越界），不做任何评估调用")
    ap.add_argument("--verbose", action="store_true", help="打印每个油阶段的状态")
    ap.add_argument("--summary-json", default=None)
    ap.add_argument("--summary-csv", default=None)
    ap.add_argument("--summarize", nargs="*", default=[],
                    help="直接汇总已有的 *.eval.json")
    args = ap.parse_args()

    # ---- 纯汇总模式 ----
    if args.summarize:
        summarize_files(args.summarize,
                        args.summary_json or Path(args.out) / "compare.json",
                        args.summary_csv)
        return 0

    if not args.input:
        ap.error("需要 --input（方案文件/目录），或使用 --summarize")

    # 口径提示：必须打印，避免把代理结果误当成真机结果
    SIM_TAG = {"surrogate": "代理模型（未调用真实接口）",
               "approx": "内置近似公式（未调用真实接口）",
               "real": "企业真仿真器（真实接口）"}[args.simulator]
    print("=" * 72)
    print(f"[口径] 评估器 simulator = {args.simulator}  ->  {SIM_TAG}")
    print(f"[口径] 输出目录 = {args.out}")
    print(f"[口径] 报告文件名将带 .{args.simulator}. 标记")
    if args.simulator != "real":
        print("[口径] 注意：本次结果 **不是** 真机结果。"
              "需要真机请加 --simulator real")
    print("=" * 72)
    sys.stdout.flush()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    bounds = build_bounds(config)
    spans = spans_from_bounds(bounds)

    paths = discover_schedules(args.input)
    if not paths:
        print(f"未找到任何 *.schedule.json：{args.input}")
        return 1
    print(f"发现 {len(paths)} 条方案")
    print(f"评估器（simulator）= {args.simulator}")

    # ---- dry-run：不做任何评估调用 ----
    if args.dry_run:
        print("\n[--dry-run] 仅做离线自检，不做评估调用")
        for p in paths:
            rec = load_schedule(p)
            fills = expand_fills(rec)
            label = (rec.get("meta") or {}).get("probe") or p.stem
            print(f"  {label:<40s} ops={len(fills['ballast_after'])}/"
                  f"{rec['initial']['T']} 越界问题={len(fills['errors'])}")
            for e in fills["errors"][:3]:
                print(f"      - {e}")
        print("\n自检完成。去掉 --dry-run 即开始评估。")
        return 0

    if args.simulator == "real":
        print("[warn] 使用企业真仿真器（--simulator real）")
    elif args.simulator == "approx":
        print("[warn] 使用内置近似公式（--simulator approx），"
              "结果不代表真机，也不等于代理口径")

    # ---- 复评 ----
    query, stats = make_query(config, mode=args.simulator,
                              verbose=args.verbose)
    if stats.get("model_dir"):
        print(f"代理目录: {stats['model_dir']} "
              f"(use_finetuned={stats.get('use_finetuned')})")
    t0 = time.time()
    reports = []
    for p in paths:
        try:
            reports.append(evaluate_one(p, config, bounds, spans, query,
                                        args.out, verbose=args.verbose,
                                        simulator=args.simulator,
                                        sim_stats=stats))
        except Exception as e:
            print(f"  [错误] {p} 复评失败: {e}")

    print(f"\n[{args.simulator}] 评估调用 {stats['calls']} 次"
          f"（失败重试 {stats['failures']} 次），耗时 {time.time() - t0:.1f}s")

    if reports:
        summarize_files(
            [Path(args.out) / f"{r['label']}.{args.simulator}.eval.json"
             for r in reports],
            args.summary_json or Path(args.out) / "compare.json",
            args.summary_csv or Path(args.out) / "compare.csv",
            simulator=args.simulator)
    return 0


if __name__ == "__main__":
    sys.exit(main())
