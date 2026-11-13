"""
hydrostatic_api.py
-------------------
提供船舶姿态和稳性指标查询接口。
支持两种模式：
1. 模拟器（基于重心力矩近似，速度快）
2. 真实UDP接口（调用企业MAINDIALOG.exe进行精确计算）
真实接口的舱室名称严格按照企业示例定义，并支持从config读取自定义名称。
"""

import numpy as np
import socket
import json
import time
from typing import List, Dict, Any

_CONFIG = None
_USE_REAL = False
_UDP_SERVER_IP = "127.0.0.1"
_UDP_SERVER_PORT = 8080
_UDP_CLIENT_PORT = 8081
_TIMEOUT = 5.0

# 默认舱室名称（与接口文档示例完全一致）
DEFAULT_OIL_NAMES = [
    "NO.1C.O.T.(P)", "NO.1C.O.T.(S)",
    "NO.2C.O.T.(P)", "NO.2C.O.T.(S)",
    "NO.3C.O.T.(P)", "NO.3C.O.T.(S)",
    "NO.4C.O.T.(P)", "NO.4C.O.T.(S)",
    "NO.5C.O.T.(P)", "NO.5C.O.T.(S)"
]
DEFAULT_BALLAST_NAMES = [
    "NO.1W.B.T.(P)", "NO.1W.B.T.(S)",
    "NO.2W.B.T.(P)", "NO.2W.B.T.(S)",
    "NO.3W.B.T.(P)", "NO.3W.B.T.(S)",
    "NO.4W.B.T.(P)", "NO.4W.B.T.(S)",
    "NO.5W.B.T.(P)", "NO.5W.B.T.(S)",
    "A.P.T(P)", "A.P.T(S)", "F.P.T"
]

def set_config(config):
    """设置配置，包括API开关、UDP参数和舱室名称"""
    global _CONFIG, _USE_REAL, _UDP_SERVER_IP, _UDP_SERVER_PORT, _UDP_CLIENT_PORT, _TIMEOUT
    _CONFIG = config
    _USE_REAL = config.get('api', {}).get('use_real', False)
    _UDP_SERVER_IP = config.get('api', {}).get('udp_server_ip', '127.0.0.1')
    _UDP_SERVER_PORT = config.get('api', {}).get('udp_server_port', 8080)
    _UDP_CLIENT_PORT = config.get('api', {}).get('udp_client_port', 8081)
    _TIMEOUT = config.get('api', {}).get('timeout_sec', 5.0)

def query_vessel_state(oil_fill: List[float], ballast_fill: List[float]) -> Dict[str, float]:
    """
    查询船舶状态，返回包含五个指标的字典：
    {'gm': float, 'maxsfp': float, 'maxbmp': float, 'trim': float, 'heel': float}
    """
    if _USE_REAL:
        return _query_real_udp(oil_fill, ballast_fill)
    else:
        return _simulate_state(oil_fill, ballast_fill)

# ------------------- 模拟器（保留用于测试） -------------------
def _simulate_state(oil_fill, ballast_fill):
    """基于重心力矩的近似模拟，输出五个指标（GM、强度为虚构值）"""
    cfg = _CONFIG['ship']
    n_o = cfg['n_oil']
    n_b = cfg['n_ballast']
    oil_cap = np.array(cfg['oil_capacity'])
    ballast_cap = np.array(cfg['ballast_capacity'])
    oil_cg_x = np.array(cfg['oil_cg_x'])
    oil_cg_y = np.array(cfg['oil_cg_y'])
    ballast_cg_x = np.array(cfg['ballast_cg_x'])
    ballast_cg_y = np.array(cfg['ballast_cg_y'])

    oil_vol = np.array(oil_fill) * oil_cap
    ballast_vol = np.array(ballast_fill) * ballast_cap
    oil_weight = oil_vol * 0.85
    ballast_weight = ballast_vol * 1.025
    total_weight = np.sum(oil_weight) + np.sum(ballast_weight)
    if total_weight > 0:
        lcg = (np.sum(oil_weight * oil_cg_x) + np.sum(ballast_weight * ballast_cg_x)) / total_weight
        tcg = (np.sum(oil_weight * oil_cg_y) + np.sum(ballast_weight * ballast_cg_y)) / total_weight
    else:
        lcg, tcg = 0.0, 0.0
    # 近似空船
    light_weight = 50000
    total_weight += light_weight
    lcg = (lcg * (total_weight - light_weight) + light_weight * (-2.0)) / total_weight
    tcg = (tcg * (total_weight - light_weight) + light_weight * 0.0) / total_weight

    trim_rad = 0.05 * (lcg - 2.0) + 0.005 * (lcg - 2.0)**3
    trim_deg = np.degrees(trim_rad)
    heel_rad = 0.03 * tcg + 0.001 * tcg**3
    heel_deg = np.degrees(heel_rad)

    # GM和强度采用简单模型（与装载量相关）
    gm = 25.0 - 0.5 * (np.sum(oil_fill) / max(1, n_o)) - 0.3 * (np.sum(ballast_fill) / max(1, n_b))
    maxsfp = 50.0 + 30.0 * np.abs(lcg) / 10.0
    maxbmp = 40.0 + 30.0 * np.abs(lcg) / 10.0

    # 裁剪合理范围
    trim_deg = np.clip(trim_deg, -5.0, 5.0)
    heel_deg = np.clip(heel_deg, -3.0, 3.0)
    gm = np.clip(gm, 5.0, 30.0)
    maxsfp = np.clip(maxsfp, 0.0, 100.0)
    maxbmp = np.clip(maxbmp, 0.0, 100.0)

    return {'gm': gm, 'maxsfp': maxsfp, 'maxbmp': maxbmp, 'trim': trim_deg, 'heel': heel_deg}

# ------------------- 真实UDP接口（严格按照企业示例） -------------------
def _query_real_udp(oil_fill, ballast_fill):
    """
    通过UDP调用MAINDIALOG.exe，发送JSON请求，接收并解析结果。
    舱室名称严格按照企业接口示例。
    """
    # 获取舱室名称（优先从配置读取，若无则使用默认示例列表）
    oil_names = _CONFIG.get('ship', {}).get('oil_tank_names', DEFAULT_OIL_NAMES)
    ballast_names = _CONFIG.get('ship', {}).get('ballast_tank_names', DEFAULT_BALLAST_NAMES)

    # 检查长度是否匹配
    if len(oil_fill) != len(oil_names):
        raise ValueError(f"油舱填充数量({len(oil_fill)})与舱名数量({len(oil_names)})不匹配")
    if len(ballast_fill) != len(ballast_names):
        raise ValueError(f"压载舱填充数量({len(ballast_fill)})与舱名数量({len(ballast_names)})不匹配")

    # 构造输入JSON
    oil_group = {"GroupLoadType": "cargo", "Tank": []}
    for name, fill in zip(oil_names, oil_fill):
        oil_group["Tank"].append({"AbName": name, "Fill": fill})  # 百分比

    ballast_group = {"GroupLoadType": "ballast", "Tank": []}
    for name, fill in zip(ballast_names, ballast_fill):
        ballast_group["Tank"].append({"AbName": name, "Fill": fill})

    json_data = {
        "Name": "L01: Light ship condition",
        "Object": {"GroupLoad": [oil_group, ballast_group]}
    }
    json_str = json.dumps(json_data)


    # UDP通信
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Allow address reuse before binding the client port.
    #
    # Evidence this is required: a long replay run (hundreds of calls) left port
    # 8085 in a state where a *later, independent* process failed to bind with
    # "无法绑定本地端口 8085，可能被占用" even though `netstat` showed no listener
    # and no python process was alive. Without SO_REUSEADDR the client port cannot
    # be recovered until the OS releases it, which silently blocks every
    # subsequent real-interface evaluation.
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    except OSError:
        pass
    sock.settimeout(_TIMEOUT)
    try:
        # 绑定本地端口以接收响应
        sock.bind(('', _UDP_CLIENT_PORT))
    except OSError as e:
        raise RuntimeError(f"无法绑定本地端口 {_UDP_CLIENT_PORT}，可能被占用") from e

    server_addr = (_UDP_SERVER_IP, _UDP_SERVER_PORT)
    sock.sendto(json_str.encode('utf-8'), server_addr)

    # 接收响应（最多尝试3次）
    for attempt in range(3):
        try:
            data, _ = sock.recvfrom(8192)
            resp = json.loads(data.decode('utf-8'))
            loading = resp.get('Loading', {})
            gm = float(loading.get('GM', 0.0))
            maxsfp = float(loading.get('MaxSFP', 0.0))
            maxbmp = float(loading.get('MaxBMP', 0.0))
            trim = float(loading.get('Trim', 0.0))
            heel = float(loading.get('Heel', 0.0))
            return {'gm': gm, 'maxsfp': maxsfp, 'maxbmp': maxbmp, 'trim': trim, 'heel': heel}
        except socket.timeout:
            if attempt == 2:
                raise TimeoutError(f"UDP响应超时，尝试 {attempt+1} 次后失败")
            continue
        except json.JSONDecodeError:
            raise ValueError("UDP响应不是有效的JSON格式")
    sock.close()
    raise RuntimeError("UDP通信失败")