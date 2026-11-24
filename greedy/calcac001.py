# -*- coding: utf-8 -*-
"""calcac001.py - 企业装载接口的输入 / 输出适配。

格式以 `socket_format/` 下两份样例为准（这才是对接口的文件）：

    输入 ShipIntegrationInput.json
        {"Name": "calcac001",
         "Momentstatus": {"GroupLoad": [
             {"GroupLoadType": "cargo",   "Tank": [{"AbName": "NO.1C.O.T.(P)", "Fill": 0.100}, ...]},
             {"GroupLoadType": "ballast", "Tank": [{"AbName": "NO.1W.B.T.(P)", "Fill": 0.000}, ...]}]},
         "Goalstatus":   {"GroupLoad": [
             {"GroupLoadType": "cargo",   "Tank": [...]}]}}

    输出 ShipLoadJsonToJKD.json
        {"Name": "L01: Light ship condition",
         "Objects": [
             {"steps": 0,
              "GroupLoad": [
                  {"GroupLoadType": "cargo",   "Tank": [...]},
                  {"GroupLoadType": "ballast", "Tank": [...]},
                  {"GM": 21.258, "MaxSFP": 72.8, "MaxBMP": 53.3, "Trim": -4.601, "Heel": 0.078}]},
             {"steps": 1, "GroupLoad": [...]}]}

要点：
  * `GroupLoadType` 取值是 `cargo` / `ballast`（小写），不是 oil / Ballast；
  * 舱名就是船型定义里的那 23 个（10 个货油按 P/S 分开 + 13 个压载），顺序无关，但必须齐全；
  * `Fill` 是 0~1 的小数（0.1 = 10%），保留三位；
  * 输出里五个姿态量是 `GroupLoad` 的**第三个元素**（没有 GroupLoadType），不是一个独立的
    LoadingStatus；`steps` 从 0 开始。

CLI
    python plan_gen\\calcac001.py --request socket_format\\ShipIntegrationInput.json --describe
    python plan_gen\\calcac001.py --plan plan_gen\\out\\xxx.json --out plan_gen\\out\\reply.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent
while not (ROOT / "config_ver1.yaml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

TYPE_CARGO = "cargo"
TYPE_BALLAST = "ballast"
_TYPE_IN = {
    "cargo": TYPE_CARGO, "oil": TYPE_CARGO,
    "ballast": TYPE_BALLAST, "ballastwater": TYPE_BALLAST,
}
METRIC_KEYS = ("GM", "MaxSFP", "MaxBMP", "Trim", "Heel")
_METRIC_MAP = {"gm": "GM", "maxsfp": "MaxSFP", "maxbmp": "MaxBMP", "trim": "Trim", "heel": "Heel"}


def _names(cfg):
    return list(cfg["ship"]["oil_tank_names"]), list(cfg["ship"]["ballast_tank_names"])


def _kind_of(group, where):
    raw = str(group.get("GroupLoadType", "")).strip()
    kind = _TYPE_IN.get(raw.lower())
    if kind is None:
        raise ValueError(f"{where}: 未知 GroupLoadType={raw!r}（应为 cargo / ballast）")
    return kind


def read_condition(block, oil, ballast, where, require_ballast=True):
    """读一个 {GroupLoad:[...]} 块 -> (货油 10 个 fill, 压载 13 个 fill)。

    只认舱名，不认顺序；缺舱或多舱都报错。
    """
    if not isinstance(block, dict) or "GroupLoad" not in block:
        raise ValueError(f"{where}: 缺少 GroupLoad 节点")
    got = {TYPE_CARGO: {}, TYPE_BALLAST: {}}
    for group in block["GroupLoad"]:
        kind = _kind_of(group, where)
        for tank in group.get("Tank", []):
            name = str(tank.get("AbName", "")).strip()
            if "Fill" not in tank:
                raise ValueError(f"{where}: 舱 {name} 缺少 Fill")
            fill = float(tank["Fill"])
            if not -1e-9 <= fill <= 1.0 + 1e-9:
                raise ValueError(f"{where}: 舱 {name} 的 Fill={fill} 超出 0~1"
                                 f"（若对方按 0~100 传百分比，先除以 100）")
            got[kind][name] = min(max(fill, 0.0), 1.0)

    out = {}
    for kind, valid in ((TYPE_CARGO, oil), (TYPE_BALLAST, ballast)):
        if kind == TYPE_BALLAST and not require_ballast and not got[kind]:
            out[kind] = None
            continue
        missing = [n for n in valid if n not in got[kind]]
        if missing:
            raise ValueError(f"{where}/{kind}: 缺少舱室 {missing}")
        unknown = [n for n in got[kind] if n not in valid]
        if unknown:
            raise ValueError(f"{where}/{kind}: 舱室名不在船型定义里 {unknown}")
        out[kind] = [got[kind][n] for n in valid]
    return out[TYPE_CARGO], out[TYPE_BALLAST]


def load_request(path, cfg):
    """读请求 -> {'name','oil0','ballast0','targets','ballast_target','raw'}。

    标准形式是 Momentstatus（当前）+ Goalstatus（目标，只给货油）。为兼容旧调法，
    也接受只有 Object.GroupLoad 的形式：那时它被当作当前状态，目标取 config。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    oil, ballast = _names(cfg)
    cfg_init = cfg.get("initial") or {}

    moment = raw.get("Momentstatus")
    goal = raw.get("Goalstatus")
    obj = raw.get("Object")

    if moment is not None:
        oil0, ballast0 = read_condition(moment, oil, ballast, "Momentstatus")
    elif obj is not None:
        oil0, ballast0 = read_condition(obj, oil, ballast, "Object")
    else:
        oil0 = [float(x) for x in cfg_init.get("oil_fill", [0.0] * len(oil))]
        ballast0 = [float(x) for x in cfg_init.get("ballast_fill", [0.5] * len(ballast))]

    if goal is not None:
        tgt, tgt_bal = read_condition(goal, oil, ballast, "Goalstatus", require_ballast=False)
    elif obj is not None and moment is not None:
        tgt, tgt_bal = read_condition(obj, oil, ballast, "Object", require_ballast=False)
    else:
        targets = (cfg.get("task") or {}).get("oil_targets", [1.0] * len(oil))
        if isinstance(targets, (int, float)):
            tgt = [float(targets)] * len(oil)
        else:
            tgt = [float(t) for t in targets]
        tgt_bal = None

    return {
        "name": raw.get("Name", ""),
        "oil0": oil0,
        "ballast0": ballast0,
        "targets": [float(t) for t in tgt],
        "ballast_target": tgt_bal if (tgt_bal and any(tgt_bal)) else None,
        "raw": raw,
    }


def apply_request(cfg, req):
    """把请求写进 config（原地修改并返回）。"""
    cfg.setdefault("initial", {})
    cfg["initial"]["oil_fill"] = [float(x) for x in req["oil0"]]
    cfg["initial"]["ballast_fill"] = [float(x) for x in req["ballast0"]]
    cfg.setdefault("task", {})
    cfg["task"]["oil_targets"] = [float(x) for x in req["targets"]]
    return cfg


# ----------------------------------------------------------------- 写文件

def _tanks(names, fills):
    return [{"AbName": n, "Fill": round(float(f), 3)} for n, f in zip(names, fills)]


def input_document(name, oil_names, ballast_names, oil_fills, ballast_fills, targets):
    """一份输入文档：Momentstatus = 当前装载，Goalstatus = 货油目标。"""
    return {
        "Name": name,
        "Momentstatus": {"GroupLoad": [
            {"GroupLoadType": TYPE_CARGO, "Tank": _tanks(oil_names, oil_fills)},
            {"GroupLoadType": TYPE_BALLAST, "Tank": _tanks(ballast_names, ballast_fills)},
        ]},
        "Goalstatus": {"GroupLoad": [
            {"GroupLoadType": TYPE_CARGO, "Tank": _tanks(oil_names, targets)},
        ]},
    }


def step_object(step_no, oil_names, ballast_names, oil_fills, ballast_fills, metrics):
    """输出文档里的一步。metrics 是孪生/代理给的 gm,maxsfp,maxbmp,trim,heel。"""
    body = {
        "steps": int(step_no),
        "GroupLoad": [
            {"GroupLoadType": TYPE_CARGO, "Tank": _tanks(oil_names, oil_fills)},
            {"GroupLoadType": TYPE_BALLAST, "Tank": _tanks(ballast_names, ballast_fills)},
        ],
    }
    if metrics:
        body["GroupLoad"].append({dst: round(float(metrics[src]), 3)
                                  for src, dst in _METRIC_MAP.items()})
    return body


def output_document(name, objects):
    return {"Name": name, "Objects": objects}


def _end_metrics(end):
    tw = end.get("twin") or {}
    sur = end.get("surrogate") or {}
    metrics = {}
    for k in _METRIC_MAP:
        v = tw.get(k, sur.get(k))
        if v is None:
            return None
        metrics[k] = float(v)
    return metrics


def plan_to_interface(stage_ends, cfg, name="", carries=None, passed=None, targets=None,
                      extra=False):
    """把校验器的 stage_ends 变成企业输出文档（只有 Name / Objects）。

    `extra=True` 时才附加 Plan / passed，因为对方的解析器不一定容忍多余键。
    """
    doc, _ = plan_to_pair(stage_ends, cfg, name, carries, passed, targets, False, extra)
    return doc


def plan_to_pair(stage_ends, cfg, name="", carries=None, passed=None, targets=None,
                 want_inputs=False, extra=False):
    """同 plan_to_interface，但返回 (输出文档, 输入文档序列 或 None)。"""
    oil_names, ballast_names = _names(cfg)
    objects, inputs = [], []
    n_oil = len(oil_names)

    # 输入文档里的 Goalstatus 是整条方案的目标，不是当前步的装载。没显式给目标时，
    # 取最后一步（装完）的货油装载当目标。
    if targets is None and stage_ends:
        last = stage_ends[-1].get("vector")
        if last and len(last) == n_oil + len(ballast_names):
            targets = last[:n_oil]

    for i, end in enumerate(stage_ends):
        vec = end.get("vector")
        if not vec or len(vec) != n_oil + len(ballast_names):
            raise ValueError(f"第 {i + 1} 条记录缺少 23 维装载向量")
        oil_fills, bal_fills = vec[:n_oil], vec[n_oil:]
        objects.append(step_object(i, oil_names, ballast_names, oil_fills, bal_fills,
                                   _end_metrics(end)))
        if want_inputs:
            inputs.append(input_document(name if i == 0 else f"{name}#{i}", oil_names,
                                         ballast_names, oil_fills, bal_fills, targets))

    doc = output_document(name or "plan", objects)
    if extra:
        if carries:
            doc["Plan"] = carries
        if passed is not None:
            doc["passed"] = bool(passed)
    return (doc, (inputs if want_inputs else None))


# ----------------------------------------------------------------- 自检

def validate_input(doc, cfg):
    """对照样例校验一个输入文档，返回问题列表（空 = 通过）。"""
    oil, ballast = _names(cfg)
    problems = []
    if set(doc) - {"Name", "Momentstatus", "Goalstatus"}:
        problems.append(f"多余字段 {set(doc) - {'Name', 'Momentstatus', 'Goalstatus'}}")
    if not isinstance(doc.get("Name"), str):
        problems.append("Name 必须是字符串")
    for key, need_ballast in (("Momentstatus", True), ("Goalstatus", False)):
        block = doc.get(key)
        if not isinstance(block, dict) or "GroupLoad" not in block:
            problems.append(f"{key} 缺 GroupLoad")
            continue
        kinds = [g.get("GroupLoadType") for g in block["GroupLoad"]]
        want = [TYPE_CARGO] + ([TYPE_BALLAST] if need_ballast else [])
        if [k for k in kinds if k in want] != want:
            problems.append(f"{key} 的组类型是 {kinds}，应为 {want}")
        try:
            read_condition(block, oil, ballast, key, require_ballast=need_ballast)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def validate_output(doc):
    """对照样例校验一个输出文档。"""
    problems = []
    if set(doc) - {"Name", "Objects", "Plan", "passed"}:
        problems.append(f"多余字段 {set(doc) - {'Name', 'Objects', 'Plan', 'passed'}}")
    for i, obj in enumerate(doc.get("Objects", [])):
        if obj.get("steps") != i:
            problems.append(f"第 {i} 步的 steps={obj.get('steps')}，应从 0 连续编号")
        groups = obj.get("GroupLoad", [])
        if len(groups) < 3:
            problems.append(f"第 {i} 步 GroupLoad 只有 {len(groups)} 个元素，应含 cargo/ballast/姿态")
            continue
        kinds = [g.get("GroupLoadType") for g in groups[:2]]
        if kinds != [TYPE_CARGO, TYPE_BALLAST]:
            problems.append(f"第 {i} 步前两组是 {kinds}")
        metrics = groups[2]
        if set(metrics) != set(METRIC_KEYS):
            problems.append(f"第 {i} 步姿态字段是 {sorted(metrics)}，应为 {sorted(METRIC_KEYS)}")
    return problems


def describe(req, cfg):
    oil_names, _ = _names(cfg)
    print(f"Name: {req['name']!r}")
    print(f"当前装载：货油 {sum(req['oil0']):.2f} / 压载 {sum(req['ballast0']):.2f}")
    from rl_env_hybrid import build_stage_plan
    plan_cfg = apply_request(dict(cfg), req)
    plan_cfg["task"] = {"oil_targets": req["targets"]}
    plan = build_stage_plan(plan_cfg)
    total = sum(len(p) for p in plan)
    print(f"目标装载：共 {total} 个阶段")
    if total == 0:
        print("  所有货油舱都已达到目标，无需调载")
        return
    for t, pl in enumerate(plan):
        if not pl:
            continue
        print(f"  {oil_names[t]:<16} {req['oil0'][t]:.2f} -> {req['targets'][t]:.2f}"
              f"  增量 {[round(x, 3) for x in pl]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="calcac001 输入/输出适配")
    ap.add_argument("--request", default=None, help="输入文档 JSON（ShipIntegrationInput）")
    ap.add_argument("--plan", default=None, help="方案 JSON（top3_plan.py --out 的产物）")
    ap.add_argument("--candidate", type=int, default=None, help="取第几个候选（0 起）")
    ap.add_argument("--out", default=None, help="输出文档（ShipLoadJsonToJKD 格式）")
    ap.add_argument("--inputs-out", default=None, help="同时写出逐步的输入文档序列")
    ap.add_argument("--describe", action="store_true", help="只解释请求，不做规划")
    args = ap.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(open(ROOT / "config_ver1.yaml", encoding="utf-8"))

    req = load_request(args.request, cfg) if args.request else None
    if req and (args.describe or not args.plan):
        describe(req, cfg)
        return 0
    if not args.plan:
        raise SystemExit("需要 --plan，或 --request 配合 --describe")

    data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    ci = args.candidate if args.candidate is not None else data.get("passed_candidate")
    if ci is None:
        raise SystemExit("方案里没有通过的候选，请用 --candidate 指定（0 起）")
    cands = {c.get("candidate"): c for c in data["candidates"]}
    if ci not in cands:
        raise SystemExit(f"没有候选 {ci}；可选 {sorted(cands)}（0 起）")
    cand = cands[ci]

    name = (req or {}).get("name") or "calcac001"
    targets = (req or {}).get("targets")
    doc, inputs = plan_to_pair(cand["stage_ends"], cfg, name,
                                    targets=targets,
                                    want_inputs=bool(args.inputs_out))

    meta = {"name": name, "candidate": ci,
            "sequence": cand.get("sequence"),
            "twin_calls": cand.get("twin_calls"),
            "twin_pass": cand.get("twin_pass"),
            "steps": len(doc["Objects"])}

    problems = validate_output(doc)
    if problems:
        print("  [warn] 输出文档自检不过：", *problems, sep="\n    ")

    dest = Path(args.out) if args.out else Path(args.plan).with_suffix(".jkd.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print(f"  written -> {dest}  ({len(doc['Objects'])} steps)")

    if inputs:
        idest = Path(args.inputs_out)
        idest.parent.mkdir(parents=True, exist_ok=True)
        bad = []
        for i, d in enumerate(inputs):
            if i == 0:
                bad += validate_input(d, cfg)
        if bad:
            print("  [warn] 输入文档自检不过：", *bad, sep="\n    ")
        idest.write_text(json.dumps(inputs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  written -> {idest}  ({len(inputs)} requests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
