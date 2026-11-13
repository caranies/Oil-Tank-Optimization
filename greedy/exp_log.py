"""exp_log.py — 统一的实验记录器，供画图与事后回看。

设计目标
--------
1. **追加式、不覆盖**：每次写入都追加到 `runs/experiment_log.jsonl`，
   长任务中断也不会丢已有记录。
2. **自描述**：每条记录都带上足以复现的上下文（配置摘要、界、容差、活动舱、
   随机种子），否则几个月后回看会不知道数字是怎么来的。
3. **画图友好**：同时维护
     * `runs/experiment_log.jsonl`  —— 一行一条记录（机器读）
     * `runs/experiment_log.csv`    —— 扁平表（画图/Excel）
     * `runs/experiment_log.md`     —— 人类可读摘要（回看）
4. **失败安全**：任何写入异常都不抛给主流程，只打印警告。

记录类型
--------
`record_round`  : 一次迭代轮（SAC+GA）的结果
`record_real`   : 一次真机终检的结果（每条候选一行）
"""
import csv
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_JSONL = _ROOT / "runs" / "experiment_log.jsonl"
_CSV = _ROOT / "runs" / "experiment_log.csv"
_MD = _ROOT / "runs" / "experiment_log.md"


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _config_digest(config):
    """挑出对结果有影响的配置，避免把整份 yaml 塞进日志。"""
    if not config:
        return {}
    rl = config.get("rl", {}) or {}
    ga = config.get("ga", {}) or {}
    return {
        "bounds_source": rl.get("bounds_source"),
        "bound_tolerance": config.get("bound_tolerance"),
        "safety": {k: v for k, v in (config.get("safety") or {}).items()
                   if k.endswith(("_min", "_max"))},
        "eval_bounds": {k: v for k, v in (config.get("eval_bounds") or {}).items()
                        if k.endswith(("_min", "_max"))},
        "active_tanks": (config.get("task") or {}).get("active_tanks"),
        "stages": config.get("stages"),
        "generations": ga.get("generations"),
        "population_size": ga.get("population_size"),
        "rho_weight": ga.get("rho_weight"),
        "hard_failure_weight": ga.get("hard_failure_weight"),
        "real_confirm_k": ga.get("real_confirm_k"),
        "hybrid_weight": rl.get("hybrid_weight"),
        "max_episodes": rl.get("max_episodes"),
        "early_stop": [rl.get("early_stop_threshold"),
                       rl.get("early_stop_patience"),
                       rl.get("validation_interval")],
    }


def _env_digest():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def _append_jsonl(rec):
    _JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _rewrite_csv():
    """从 jsonl 重建扁平 csv（记录量小，直接重建最省心）。"""
    if not _JSONL.exists():
        return
    rows = []
    with open(_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if not rows:
        return
    # 只导出核心数值列，方便直接画图
    cols = ["time", "kind", "round", "method", "fitness", "feasible",
            "V_acc", "V_max", "V_fin", "rho_safe", "C_par",
            "real_feasible", "real_rho", "real_vacc", "real_vmax",
            "real_vfin", "real_first_unsafe", "proxy_rho", "proxy_vacc",
            "proxy_feasible", "rank", "n_active", "archive", "note"]
    with open(_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def _rewrite_md():
    if not _JSONL.exists():
        return
    recs = []
    with open(_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    rounds = [r for r in recs if r.get("kind") == "round"]
    reals = [r for r in recs if r.get("kind") == "real_verify"]
    out = ["# 实验记录（自动生成，请勿手改）", "",
           f"共 {len(recs)} 条记录：{len(rounds)} 条迭代轮、"
           f"{len(reals)} 条真机终检。", ""]
    if rounds:
        out += ["## 迭代轮（代理口径）", "",
                "| round | fitness | FR | V_acc | V_max | V_fin | rho | C_par | 归档 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rounds:
            out.append(
                f"| {r.get('round')} | {r.get('fitness')} | "
                f"{r.get('feasible')} | {r.get('V_acc')} | {r.get('V_max')} | "
                f"{r.get('V_fin')} | {r.get('rho_safe')} | {r.get('C_par')} | "
                f"{r.get('archive') or ''} |")
        out.append("")
    if reals:
        out += ["## 真机终检（真机口径）", "",
                "| round | rank | FR | rho | V_acc | V_max | V_fin | 首次不安全 | 归档 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(reals, key=lambda x: (str(x.get("round")),
                                              x.get("rank") or 0)):
            out.append(
                f"| {r.get('round')} | {r.get('rank')} | "
                f"{r.get('real_feasible')} | {r.get('real_rho')} | "
                f"{r.get('real_vacc')} | {r.get('real_vmax')} | "
                f"{r.get('real_vfin')} | {r.get('real_first_unsafe')} | "
                f"{r.get('archive') or ''} |")
        out.append("")
    out += ["## 最近一次的配置摘要", "", "```json",
            json.dumps(recs[-1].get("config", {}), ensure_ascii=False, indent=2),
            "```", ""]
    _MD.write_text("\n".join(out), encoding="utf-8")


def _commit():
    try:
        _rewrite_csv()
        _rewrite_md()
    except Exception as e:
        print(f"[exp-log] [warn] 派生文件重建失败: {e}")


def record_round(round_idx, metrics=None, fitness=None, config=None,
                 archive=None, note=None, extra=None):
    """记录一次迭代轮的结果。metrics 为 evaluate_sequence 口径的 dict。"""
    try:
        m = metrics or {}
        rec = {
            "time": _now(), "kind": "round", "round": round_idx,
            "fitness": None if fitness is None else round(float(fitness), 4),
            "feasible": m.get("feasible"),
            "V_acc": m.get("accumulated_violation"),
            "V_max": m.get("max_violation"),
            "V_fin": m.get("final_violation"),
            "rho_safe": m.get("rho_safe"),
            "C_par": m.get("parameter_cost", m.get("ballast_moved")),
            "archive": archive, "note": note,
            "config": _config_digest(config), "env": _env_digest(),
        }
        if extra:
            rec.update(extra)
        _append_jsonl(rec)
        _commit()
        return rec
    except Exception as e:
        print(f"[exp-log] [warn] record_round 失败: {e}")
        return None


def record_real(round_tag, reports, archive_by_rank=None, config=None,
                note=None):
    """记录一次真机终检的每条候选（真机口径）。"""
    out = []
    try:
        for rep in (reports or []):
            rank = rep.get("rank")
            rec = {
                "time": _now(), "kind": "real_verify",
                "round": round_tag, "rank": rank,
                "real_feasible": rep.get("real_feasible"),
                "real_rho": rep.get("real_rho"),
                "real_vacc": rep.get("real_vacc"),
                "real_vmax": rep.get("real_vmax"),
                "real_vfin": rep.get("real_vfin"),
                "real_first_unsafe": rep.get("real_first_unsafe"),
                "proxy_rho": rep.get("proxy_rho"),
                "proxy_vacc": rep.get("proxy_vacc"),
                "proxy_feasible": rep.get("proxy_feasible"),
                "schedule_file": rep.get("schedule_file"),
                "archive": (archive_by_rank or {}).get(rank),
                "note": note,
                "config": _config_digest(config),
            }
            _append_jsonl(rec)
            out.append(rec)
        _commit()
    except Exception as e:
        print(f"[exp-log] [warn] record_real 失败: {e}")
    return out


if __name__ == "__main__":
    print(f"jsonl: {_JSONL}\ncsv  : {_CSV}\nmd   : {_MD}")
