"""schedule_io.py — 调度方案的记录与读写（与具体控制器/代理无关）。

方案文件的目的是让"用真仿真器复评"成为一次可重复的离线操作：
训练/搜索阶段把每个模型产出的调度方案落盘，之后由 real_sim_eval.py 逐条
用真仿真器重放并统计安全指标。

方案结构（JSON）
----------------
{
  "meta": {...},                       # 方案来源、动作模式、初始压载等
  "oil_order": [[tank, stage], ...],   # 油阶段顺序（仅用于人工核对）
  "initial": {
      "oil_fill":     [...],           # 油舱初始充满率（与真仿真器同一表示）
      "ballast_fill": [...],           # 压载舱初始充满率
      "T": 30
  },
  "operations": [                      # 长度 = T，按执行顺序
      {
        "index": 0,
        "oil": [tank, stage],
        "ballast_net": [               # 该油阶段之前(即上一个油阶段之后)的压载净变化
            {"tank": 0, "delta": 0.05, "steps": 2,
             "actions": ["Tank 1: +10.0% (level 10%)", "Tank 1: -5.0% (level 5%)"]},
            ...
        ],
        "ballast_steps": 2,
        "ballast_moved": 0.15
      }, ...
  ],
  "totals": {"ballast_moved": ..., "ballast_steps": ...}
}

约定（与 rl_env_hybrid 一致）
-----------------------------
* 充满率为 [0, 1] 的小数；真仿真器接口在 generate_dataset 中同样是直接
  透传该值（见 hydrostatic_api._query_real_udp 的 "Fill" 字段）。
* ballast_net 里的 delta 是"净变化"，即把同一油阶段内的多步压载操作合并后
  的结果；steps 与 actions 保留原始步数以便追溯。
* 每个油阶段的绝对充满率 = initial.ballast_fill + 之前所有阶段的 delta 累加。
"""

import json
from pathlib import Path

SCHEMA_VERSION = 1


def normalize_deltas(deltas):
    """把 {tank: delta} 归一化成 [{tank, delta}, ...]，过滤 0 变化并按舱号排序。"""
    items = []
    for tank, delta in (deltas or {}).items():
        d = float(delta)
        if abs(d) < 1e-12:
            continue
        items.append({"tank": int(tank), "delta": d})
    items.sort(key=lambda x: x["tank"])
    return items


def build_schedule_record(oil_order, initial_ballast, initial_oil,
                          per_op_deltas, per_op_meta=None, meta=None):
    """由逐步记录合并出按油阶段聚合的方案记录。

    参数
    ----
    oil_order : [(tank, stage), ...]，长度 T
    initial_ballast / initial_oil : 序列，充满率
    per_op_deltas : list[dict]，第 i 项为该油阶段前的 {tank: 累计delta}
    per_op_meta   : list[dict]，可选，第 i 项可含 steps / actions / moved
    meta : dict，可选，方案来源信息
    """
    oil_order = [(int(t), int(s)) for t, s in oil_order]
    T = len(oil_order)
    if len(per_op_deltas) != T:
        raise ValueError(
            f"per_op_deltas 长度 {len(per_op_deltas)} 与油阶段数 {T} 不一致"
        )
    per_op_meta = per_op_meta or [{} for _ in range(T)]

    operations = []
    total_moved = 0.0
    total_steps = 0
    for i in range(T):
        items = normalize_deltas(per_op_deltas[i])
        m = per_op_meta[i] or {}
        operations.append({
            "index": i,
            "oil": [oil_order[i][0], oil_order[i][1]],
            "ballast_net": items,
            "ballast_steps": int(m.get("steps", 0)),
            "ballast_moved": float(m.get("moved", 0.0)),
        })
        total_moved += float(m.get("moved", 0.0))
        total_steps += int(m.get("steps", 0))

    record = {
        "schema_version": SCHEMA_VERSION,
        "meta": dict(meta or {}),
        "oil_order": [[t, s] for t, s in oil_order],
        "initial": {
            "oil_fill": [float(v) for v in initial_oil],
            "ballast_fill": [float(v) for v in initial_ballast],
            "T": T,
        },
        "operations": operations,
        "totals": {"ballast_moved": total_moved, "ballast_steps": total_steps},
    }
    # 收尾整定之后的状态。由调用方（test_loading）从环境里取，放在 meta 里带过来或直接传 settle。
    # 这是唯一一个无法由 operations 还原的状态：前 T-1 个平衡态相当于后一阶段的整定，最后一个没有后续。
    settle = (meta or {}).get("settle")
    if settle:
        record["settle"] = settle
    return record


def snap_fill(x, eps=1e-6):
    """Snap float32 residue at zero and one.

    A tank that physically returns to empty stops at 1.49e-09 because the clamp only trims negative values. The residue
    is far below any meaningful fill difference (the step quantum is around 0.05), so snapping changes no physical
    state, while it makes the numbers sent to the service exact, reproducible and inside [0, 1].
    """
    x = float(x)
    if x < eps:
        return 0.0
    if x > 1.0 - eps:
        return 1.0
    return x


def expand_fills(record):
    """由初始充满率与净变化展开出每个油阶段的绝对充满率。

    返回 dict：
      ballast_before[i] : 第 i 个阶段压载整定之前的压载充满率
      ballast_after[i]  : 第 i 个阶段压载整定之后、加载油之前的压载充满率
                          （对应 TankerLoadingEnv 在整定后做的安全性检查点）
      oil_after[i]      : 第 i 个阶段加载之后的油舱充满率
      errors            : 越界等问题列表（仅为校验提示）

    若方案在跑到 T 个油阶段之前就结束（执行失败），序列长度为实际记录的操作数，
    调用方应据此判断是否完整（见 is_complete）。
    """
    init = record["initial"]
    oil = [float(v) for v in init["oil_fill"]]
    ballast = [float(v) for v in init["ballast_fill"]]
    errors = []

    # 每个油阶段的增量：按油舱分阶段累加（与 rl_env_hybrid 的 stages 语义一致）
    stage_increments = record["meta"].get("stage_increments")
    if stage_increments is None:
        stage_increments = [0.4, 0.3, 0.3]

    # 每个油阶段的执行顺序（与 TankerLoadingEnv.step 一致）：
    #   先整定压载 -> 此时环境检查是否安全 -> 再加载油（进入下一阶段）
    # 因此对第 i 个阶段：
    #   ballast_after[i] = 压载整定之后、加载油之前的压载充满率（对应 OK 检查点）
    #   ballast_before[i] = 该阶段压载整定之前的状态
    #                      （第 i+1 阶段没有压载动作时两者相等）
    #   oil_after[i]     = 加载该油阶段之后的油舱充满率（下一次查表的口径）
    ballast_after = []
    ballast_before = []
    oil_after = []
    for op in record["operations"]:
        oil_tank, oil_stage = op["oil"]
        ballast_before.append(list(ballast))

        for item in op["ballast_net"]:
            tank = item["tank"]
            if not (0 <= tank < len(ballast)):
                errors.append(f"op {op['index']}: 压载舱号越界 {tank}")
                continue
            ballast[tank] += float(item["delta"])
            if ballast[tank] < -1e-9 or ballast[tank] > 1.0 + 1e-9:
                errors.append(
                    f"op {op['index']}: 压载舱 {tank} 充满率越界 "
                    f"{ballast[tank]:.4f}"
                )
            ballast[tank] = snap_fill(min(1.0, max(0.0, ballast[tank])))
        ballast_after.append(list(ballast))

        inc = stage_increments[oil_stage] if oil_stage < len(stage_increments) else 0.0
        oil[oil_tank] = snap_fill(min(1.0, oil[oil_tank] + inc))
        oil_after.append(list(oil))

    # 平衡态：每个油阶段加载之后、压载整定结束时的状态。
    #
    # 这个量不需要 record 里有任何额外字段，因为 test_loading 的 _record_ballast 用
    # `i = env.current_step - 1` 索引，最后一次加载之后的收尾整定（此时 current_step == T）会被并入
    # op[T-1]，所以 ballast_after[-1] 已经包含了收尾整定的累计结果。
    #
    # 因此平衡态就是：
    #   i = 0..T-2   (oil_after[i], ballast_after[i+1])   —— 第 i 次加载后的整定就是第 i+1 阶段的整定
    #   i = T-1      (oil_after[T-1], ballast_after[T-1]) —— 收尾整定已并入最后一阶段
    balanced_ballast = []
    balanced_oil = []
    for i in range(len(oil_after)):
        if i + 1 < len(ballast_after):
            balanced_ballast.append(list(ballast_after[i + 1]))
        else:
            balanced_ballast.append(list(ballast_after[i]))
        balanced_oil.append(list(oil_after[i]))

    # settle 是 test_loading 从环境里取的终态。它是冗余的（见上），但可以当交叉校验用：
    # 如果它和展开结果不一致，说明记录与实际执行脱节，那才是真正要报警的情况。
    settle = record.get("settle") or {}
    settle_ballast = settle.get("ballast_fill")
    settle_matches = True
    if settle_ballast and balanced_ballast:
        settle_matches = all(
            abs(float(a) - float(b)) < 1e-6
            for a, b in zip(settle_ballast, balanced_ballast[-1])
        )

    return {
        "ballast_before": ballast_before,
        "ballast_after": ballast_after,
        "oil_after": oil_after,
        "balanced_ballast": balanced_ballast,
        "balanced_oil": balanced_oil,
        "settle_present": bool(settle_ballast),
        "settle_matches": bool(settle_matches),
        "settle_safe": settle.get("safe"),
        "errors": errors,
    }


def is_complete(record):
    """方案是否覆盖了全部 T 个油阶段。"""
    return len(record.get("operations", [])) >= int(
        record.get("initial", {}).get("T", 0))


def save_schedule(record, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return path


def load_schedule(path):
    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: schema_version={record.get('schema_version')} "
            f"!= {SCHEMA_VERSION}"
        )
    return record


def discover_schedules(paths, patterns=("*.schedule.json", "*.eval.json")):
    """接受文件或目录，返回排序后的路径列表。

    目录会递归匹配 patterns：默认同时找方案文件 (*.schedule.json) 与
    复评报告 (*.eval.json)，后者用于 --summarize 汇总模式。
    """
    found = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for pat in patterns:
                found.extend(sorted(p.rglob(pat)))
        elif p.exists():
            found.append(p)
    # 去重并保持顺序
    seen, out = set(), []
    for p in found:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out
