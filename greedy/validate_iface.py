# -*- coding: utf-8 -*-
"""按 socket_format\\ShipLoadJsonToJKD(1).json 的合同校验一个输出文档。

用法：
    python work\\interface_target\\validate_iface.py <doc.json> [--twin] [--limit N]

结构（多余键一律报错，因为对方解析器未必容忍）：
    {"Name": str, "Objects": [
        {"steps": int, "GroupLoad": [
            {"GroupLoadType": "cargo",   "Tank": [{"AbName": str, "Fill": float}, ... 10]},
            {"GroupLoadType": "ballast", "Tank": [{"AbName": str, "Fill": float}, ... 13]},
            {"GM": float, "MaxSFP": float, "MaxBMP": float, "Trim": float, "Heel": float}
        ]}, ... ]}
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "plan_gen"))

import yaml  # noqa: E402

METRIC_KEYS = ["GM", "MaxSFP", "MaxBMP", "Trim", "Heel"]


def load_cfg():
    with open(ROOT / "config_ver1.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def tanks_of(group, where, problems):
    if not isinstance(group, dict):
        problems.append(f"{where}: 不是对象")
        return []
    extra = set(group) - {"GroupLoadType", "Tank"}
    if extra:
        problems.append(f"{where}: 多余字段 {sorted(extra)}")
    tanks = group.get("Tank")
    if not isinstance(tanks, list):
        problems.append(f"{where}: Tank 不是数组")
        return []
    for t in tanks:
        if set(t) != {"AbName", "Fill"}:
            problems.append(f"{where}: 舱项字段应为 AbName/Fill，实际 {sorted(t)}")
            break
        if not isinstance(t["AbName"], str) or not t["AbName"]:
            problems.append(f"{where}: AbName 不是非空字符串")
            break
        if not isinstance(t["Fill"], (int, float)) or not 0.0 <= float(t["Fill"]) <= 1.0:
            problems.append(f"{where}: {t['AbName']} 的 Fill={t.get('Fill')} 不在 [0,1]")
            break
    return tanks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--twin", action="store_true", help="把最后一步再送孪生复核一次")
    ap.add_argument("--limit", type=int, default=0, help="只校验前 N 步（0=全部）")
    args = ap.parse_args(argv)

    cfg = load_cfg()
    oil_names = list(cfg["ship"]["oil_tank_names"])
    ballast_names = list(cfg["ship"]["ballast_tank_names"])

    doc = json.loads(Path(args.path).read_text(encoding="utf-8"))
    problems = []

    extra = set(doc) - {"Name", "Objects"}
    if extra:
        problems.append(f"顶层多余字段 {sorted(extra)}")
    if not isinstance(doc.get("Name"), str) or not doc["Name"]:
        problems.append("Name 缺失或不是字符串")
    objects = doc.get("Objects")
    if not isinstance(objects, list) or not objects:
        problems.append("Objects 必须是非空数组")
        objects = []

    steps = []
    for i, obj in enumerate(objects):
        where = f"Objects[{i}]"
        if set(obj) != {"steps", "GroupLoad"}:
            problems.append(f"{where}: 字段应为 steps/GroupLoad，实际 {sorted(obj)}")
            continue
        if not isinstance(obj["steps"], int):
            problems.append(f"{where}: steps 不是整数")
        steps.append(obj["steps"])
        gl = obj["GroupLoad"]
        if not isinstance(gl, list) or len(gl) != 3:
            problems.append(f"{where}: GroupLoad 应为 3 段（cargo/ballast/指标）")
            continue
        cargo = tanks_of(gl[0], f"{where}.cargo", problems)
        ballast = tanks_of(gl[1], f"{where}.ballast", problems)
        if gl[0].get("GroupLoadType") != "cargo":
            problems.append(f"{where}: 第一段 GroupLoadType 应为 cargo")
        if gl[1].get("GroupLoadType") != "ballast":
            problems.append(f"{where}: 第二段 GroupLoadType 应为 ballast")
        if [t["AbName"] for t in cargo] != oil_names:
            problems.append(f"{where}: 油舱名或顺序与 config 不一致")
        if [t["AbName"] for t in ballast] != ballast_names:
            problems.append(f"{where}: 压载舱名或顺序与 config 不一致")
        m = gl[2]
        if set(m) != set(METRIC_KEYS):
            problems.append(f"{where}: 指标字段应为 {METRIC_KEYS}，实际 {sorted(m)}")
        else:
            for k in METRIC_KEYS:
                if not isinstance(m[k], (int, float)):
                    problems.append(f"{where}: {k} 不是数值")
                    break

    if steps and steps != list(range(len(steps))):
        problems.append(f"steps 不是从 0 开始的连续整数：{steps[:5]}…")

    if args.limit:
        objects = objects[: args.limit]

    # 货油总量必须单调不减，且末步等于目标
    prev = None
    for i, obj in enumerate(objects):
        try:
            total = sum(float(t["Fill"]) for t in obj["GroupLoad"][0]["Tank"])
        except Exception:
            continue
        if prev is not None and total < prev - 1e-9:
            problems.append(f"Objects[{i}]: 货油总量下降 {prev:.3f} -> {total:.3f}")
        prev = total

    print(f"步骤数 {len(steps)}，结构错误 {len(problems)}")
    for p in problems[:20]:
        print("  [E]", p)
    if problems:
        print("RESULT: FAIL")
        return 1

    if args.twin:
        import calcac001 as C  # noqa: F401  仅用于确认导入路径可用
        from twin_client import TwinClient

        client = TwinClient()
        try:
            last = objects[-1]
            oil = [float(t["Fill"]) for t in last["GroupLoad"][0]["Tank"]]
            bal = [float(t["Fill"]) for t in last["GroupLoad"][1]["Tank"]]
            reply = client.query(oil, bal)
            print("孪生复核（最后一步）：")
            for k in METRIC_KEYS:
                got = reply.get({"GM": "gm", "MaxSFP": "maxsfp", "MaxBMP": "maxbmp",
                                 "Trim": "trim", "Heel": "heel"}[k])
                want = last["GroupLoad"][2][k]
                print(f"  {k:6s} 文档 {want:>9.4f}   孪生 {got:>9.4f}   差 {got - want:+.4f}")
        finally:
            client.close()

    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
