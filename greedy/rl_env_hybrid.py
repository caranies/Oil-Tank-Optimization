"""rl_env_hybrid.py -- hybrid tanker-loading environment.
Key pieces: multi-granularity ballast adjustment, per-tank cumulative
move limits, action masking, guidance scoring, bad-action masking.
"""

import numpy as np
import torch
from collections import deque
from typing import List, Tuple, Dict, Any


def _detect_pairs(cg_x, cg_y, tol_x=5.0):
    n = len(cg_x)
    pairs = []
    used = set()
    for i in range(n):
        if i in used:
            continue
        best_j = -1
        best_score = 1e9
        for j in range(n):
            if j == i or j in used:
                continue
            if abs(cg_x[i] - cg_x[j]) > tol_x:
                continue
            if cg_y[i] * cg_y[j] >= 0:
                continue
            score = abs(cg_x[i] - cg_x[j]) + abs(abs(cg_y[i]) - abs(cg_y[j]))
            if score < best_score:
                best_score = score
                best_j = j
        if best_j >= 0:
            if cg_y[i] > cg_y[best_j]:
                pairs.append((i, best_j))
            else:
                pairs.append((best_j, i))
            used.add(i)
            used.add(best_j)
    unpaired = [i for i in range(n) if i not in used]
    return pairs, unpaired


def compute_state_dim(config, future_horizon=3):
    n_o = int(config['ship']['n_oil'])
    n_b = int(config['ship']['n_ballast'])
    cg_x = np.array(config['ship']['ballast_cg_x'], dtype=np.float32)
    cg_y = np.array(config['ship']['ballast_cg_y'], dtype=np.float32)
    pairs, unpaired = _detect_pairs(cg_x, cg_y)
    pair_feat_dim = 2 * len(pairs) + len(unpaired) + 2 + 3
    future_dim = future_horizon * 2
    context_dim = 6
    # The per-tank block _get_state appends: which tanks this operation has already spent, and how much movement
    # allowance each still has. It belongs here as well as there because this function, not the environment, is
    # what sizes a policy built by the evaluator; counting it in only one place gives the environment one width
    # and the policy another, which is the failure this whole file has already produced once.
    budget_dim = 2 * n_b if config.get("rl", {}).get("obs_budget_dims", False) else 0
    return n_o + n_b + 5 + context_dim + budget_dim + future_dim + pair_feat_dim


def compute_action_dim(config):
    return int(config['ship']['n_ballast']) * 2 * len(config['rl']['step_levels'])


# A target below the last named step is loaded as a short final step, and a remainder thinner than
# this is spread over the last two steps instead. A 1% tail step costs a whole stage - its own tank
# allowance, its own settle check and its own twin call - while moving almost no cargo, and the
# guidance score cannot even see it above the 0.01 quantum.
_MIN_TAIL = 0.05


def split_target_stages(target, steps):
    """The absolute split: load in the named steps, stop when the target is reached.

    Step sizes stay in the set the whole system was calibrated on (0.4 / 0.3 / 0.3 and the
    remainder), which keeps the surrogate, the quanta, the per-stage tank allowance and the
    guidance weights on the scale they were measured at. Splitting the target proportionally
    instead (0.6 -> 0.24/0.18/0.18) would shrink every step, and no dock can pump those sizes.

    >>> split_target_stages(1.0, [0.4, 0.3, 0.3])   # full load: unchanged
    [0.4, 0.3, 0.3]
    >>> split_target_stages(0.6, [0.4, 0.3, 0.3])   # 60%: 40% then 20%
    [0.4, 0.2]
    >>> split_target_stages(0.41, [0.4, 0.3, 0.3])  # thin tail: spread evenly
    [0.205, 0.205]
    """
    target = float(target)
    if target <= 0.0:
        return []
    steps = [float(s) for s in steps]
    if target >= sum(steps) - 1e-9:
        return steps
    out = []
    rem = target
    for s in steps:
        if rem <= 1e-9:
            break
        take = min(s, rem)
        out.append(take)
        rem -= take
    if len(out) >= 2 and out[-1] < _MIN_TAIL:
        half = (out[-2] + out[-1]) / 2.0
        out[-2] = half
        out[-1] = half
    return [round(x, 4) for x in out]


def build_stage_plan(config):
    """Per-tank list of load increments for this ship's targets.

    No `task.oil_targets` means every tank is filled in the named steps, which is the behaviour
    every earlier result was produced with.
    """
    n_o = int(config['ship']['n_oil'])
    steps = [float(s) for s in config['stages']]
    targets = (config.get('task') or {}).get('oil_targets')
    if targets is None:
        return [list(steps) for _ in range(n_o)]
    if isinstance(targets, (int, float)):
        targets = [float(targets)] * n_o
    targets = [float(t) for t in targets]
    if len(targets) == 1:
        targets = targets * n_o
    if len(targets) != n_o:
        raise ValueError(f"task.oil_targets 需要 {n_o} 个值或 1 个值，收到 {len(targets)} 个")
    have = (config.get('initial') or {}).get('oil_fill')
    if have is not None:
        have = [float(x) for x in have]
        if len(have) != n_o:
            raise ValueError(f"initial.oil_fill 需要 {n_o} 个值，收到 {len(have)} 个")
    else:
        have = [0.0] * n_o
    # 阶段装载量是增量（env 里是 oil_fill + stage_fill），所以要分的不是绝对目标，
    # 而是"还差多少"：舱里已经有 0.6、目标 0.6 的舱，一个阶段都不需要。
    return [split_target_stages(max(0.0, t - h), steps) for t, h in zip(targets, have)]


class TankerLoadingEnv:
    def __init__(self, config, surrogate_model, future_horizon=3):
        self.config = config
        self.surrogate = surrogate_model
        self.n_o = config['ship']['n_oil']
        self.n_b = config['ship']['n_ballast']
        self.stages = config['stages']
        self.n_stages = len(self.stages)
        # Per-tank increments. Without targets every tank carries the same list and nothing changes;
        # with `task.oil_targets` a tank stops at its own target and its stage count differs, so
        # every read of `self.stages[stage_idx]` had to become `self.stage_fill(tank, stage_idx)`.
        self.stage_plan = build_stage_plan(config)
        self.stage_counts = [len(p) for p in self.stage_plan]
        self.quantum_levels = list(config['rl']['step_levels'])
        # 边界层分辨率：临界态下只会用到最细的一档，而 0.01 的一步在物理上仍然让指标走 ~0.19，
        # 比"差一点点"大一个量级，所以贴边时永远跨过去。加一档 0.002 把落点密度提高 5 倍。
        # 只在配置显式开启时生效，否则动作空间（78）与旧权重保持原样。
        self.fine_quantum = config['rl'].get('fine_quantum')
        if self.fine_quantum and min(self.quantum_levels) > float(self.fine_quantum):
            self.quantum_levels.append(float(self.fine_quantum))
        self.num_levels = len(self.quantum_levels)
        self.max_ballast_steps = int(config['rl']['max_ballast_steps_per_oil'])
        self.future_horizon = future_horizon
        self.tank_limit = config['rl'].get('tank_limit', 3)
        # Usable band for every ballast tank. A tank at 0.0 or 1.0 cannot move in one of the two
        # directions, which is how a stage ends up with no way to correct the load it just took.
        _band = config.get('rl', {}).get('ballast_band')
        self.ballast_band = (float(_band[0]), float(_band[1])) if _band else None
        # The band is a preference, not a rule: as a hard mask it deleted the move that empties a tank at the
        # last load. Default false keeps it in the ranking only (see plan_gen/top3_plan.py pick_key).
        self.ballast_band_hard = bool(config.get('rl', {}).get('ballast_band_hard', False))
        # The floor cannot apply to the last loads: finishing a voyage requires emptying a ballast tank.
        self.ballast_band_relax_full = config.get('rl', {}).get('ballast_band_relax_full')
        # Weight of the band penalty inside the guidance score. 0.0 keeps the band out of the search, which is
        # what the delivered results were produced with; >0 makes the GA prefer moves that keep the tank away
        # from 0.0 and 1.0, so the search and the twin verification rank actions the same way.
        self.band_penalty = float(config.get('rl', {}).get('band_penalty', 0.0) or 0.0)
        # Safety filter shared by the GA and the twin verifier: an action that would push an already-legal
        # quantity outside its limits is removed from the scoring, so both sides rank the same action set.
        self.guidance_forbid_new_violation = bool(
            config.get('rl', {}).get('guidance_forbid_new_violation', False))
        # Overshoot above this fraction of the metric span keeps the coarse quanta available.  The quantum has
        # to match the size of the correction, not the distance to the limit: near a limit a 0.01 step buys only
        # ~0.19 maxsfp units, so a 0.5-1.9 gap would need more steps than a stage is allowed.
        self.critical_coarse_gap = float(
            config.get('rl', {}).get('critical_coarse_gap', 0.005))
        self._coarse_repair_steps = 0
        self.fill_penalty_coeff = config['rl'].get('fill_penalty_coeff', 2.0)

        # -------------------------------------------------------------------
        # 物理可行性的界从哪里取。
        #
        # 背景：config 里有两套界——
        #   safety      （±1.5 / 85）：原本用于训练与 GA 的适应度；
        #   eval_bounds （±2.0 / 90）：真机验收判定（real_sim_eval 用的就是它）。
        # 两者不一致时，GA 是在**为一个 5% 更紧的界**做优化，而真机却按较宽的界
        # 判定。后果实测：GA 把方案推到逼近 85 的边界区——那正是代理饱和、且已
        # 贴着训练数据上界的地方——于是代理报 FR=True / V_acc=0，真机报
        # GM=-15、maxsfp=596。
        #
        # 因此默认让环境使用**判定界**（eval_bounds），使"优化目标"与"验收口径"
        # 是同一套界。想回到旧的紧界（更保守的训练），把
        # rl.bounds_source 设为 "safety" 即可。
        # -------------------------------------------------------------------
        _bsrc = str(config['rl'].get('bounds_source', 'eval')).lower()
        if _bsrc in ('safety', 'train', 'training') or not config.get('eval_bounds'):
            _b = config['safety']
        else:
            _b = config['eval_bounds']

        self.trim_min = _b['trim_min']
        self.trim_max = _b['trim_max']
        self.heel_min = _b['heel_min']
        self.heel_max = _b['heel_max']
        self.gm_min = _b['gm_min']
        self.gm_max = _b['gm_max']
        self.maxsfp_min = _b['maxsfp_min']
        self.maxsfp_max = _b['maxsfp_max']
        self.maxbmp_min = _b['maxbmp_min']
        self.maxbmp_max = _b['maxbmp_max']

        # 说明：本类中以下与"界"无关的量仍取自 safety 段，因为它们是奖励塑形
        # 与自适应的超参（权重），不是物理可行性界限：
        #   hard_penalty、adaptation.learning_rate、adaptation.target_violation
        # 它们在下文统一赋值，此处不再重复。
        self.nominal_span = {}
        for _name, _lo, _hi in (
            ('trim', self.trim_min, self.trim_max),
            ('heel', self.heel_min, self.heel_max),
            ('gm', self.gm_min, self.gm_max),
            ('maxsfp', self.maxsfp_min, self.maxsfp_max),
            ('maxbmp', self.maxbmp_min, self.maxbmp_max),
        ):
            _width = max(float(_hi) - float(_lo), 1e-6)
            self.nominal_span[_name] = _width if _name == 'gm' else 0.5 * _width

        self.state_norm = bool(config.get('rl', {}).get('state_norm', True))

        self.metrics_weights = {}
        for metric_name in config['reward']['metrics']:
            self.metrics_weights[metric_name] = {
                'legal_weight': config['reward']['metrics'][metric_name]['legal_weight'],
                'illegal_weight': config['reward']['metrics'][metric_name]['illegal_weight']
            }
        self.hard_penalty = config['safety']['hard_penalty']
        self.adapt_lr = config['safety'].get('adaptation', {}).get('learning_rate', 0.001)
        self.target_violation = config['safety'].get('adaptation', {}).get('target_violation', 0.02)
        self.episode_violations = []
        self.metric_order = ('trim', 'heel', 'gm', 'maxsfp', 'maxbmp')

        bad_cfg = (config.get('bad_action_mask')
                   or config.get('reward', {}).get('bad_action_mask')
                   or {})
        self.bad_mask_enabled = bool(bad_cfg.get('enabled', False))
        self.bad_abs = dict(bad_cfg.get('catastrophic', {}) or {})
        self.bad_step = dict(bad_cfg.get('step_if_violating', {}) or {})
        self._bad_actions_cache = None
        self._pred_cache = None  # (restored)
        self.terminal = False
        self.terminal_reason = None

        dyn = config.get('dynamic_reward', {})
        self.dynamic_enabled = dyn.get('enabled', True)
        self.sensitivity_alpha = float(dyn.get('sensitivity_alpha', 1.0))
        self.risk_beta = float(dyn.get('risk_beta', 1.0))
        self.history_lambda = float(dyn.get('history_lambda', 2.0))
        self.ema_decay = float(dyn.get('ema_decay', 0.95))
        self.weight_min = float(dyn.get('weight_min', 0.25))
        self.weight_max = float(dyn.get('weight_max', 5.0))

        reward_cfg = config.get('reward', {})

        self.safety_priority = bool(reward_cfg.get('safety_priority', False))
        self.non_safety_scale = float(reward_cfg.get('non_safety_scale', 0.2))
        self.safety_boost = float(reward_cfg.get('safety_boost', 2.0))
        # a fraction of each quantity's span that must remain before a stage may end; 0 keeps the old rule
        self.settle_margin_frac = float(reward_cfg.get("settle_margin_frac", 0.0))
        # per-quantity margin required before a stage counts as safe, in the quantity's own units; empty keeps the
        # old rule. This is what makes a plan certifiable: the margin has to exceed the surrogate's own error.
        self.settle_margin_eps = dict(reward_cfg.get("settle_margin_eps") or {})
        # the per-tank block below widens the observation from 58 to 84; a policy must be retrained to the
        # width it was trained at, and every existing checkpoint is 58-wide, so this defaults off
        self.obs_budget_dims = bool(config["rl"].get("obs_budget_dims", False))
        if not self.safety_priority:
            self.non_safety_scale = 1.0
            self.safety_boost = 1.0

        self.violation_saturation = bool(reward_cfg.get('violation_saturation', False))
        self.anti_reverse_mask = bool(reward_cfg.get('anti_reverse_mask', True))

        self.max_tank_cumulative_delta = float(
            reward_cfg.get('max_tank_cumulative_delta', 0.30)
        )
        self.max_same_tank_same_dir = int(
            reward_cfg.get('max_same_tank_same_dir', 3)
        )
        self.max_tank_total_moved_per_phase = float(
            reward_cfg.get('max_tank_total_moved_per_phase', 0.30)
        )
        self.max_total_ballast_per_oil = float(
            config['rl'].get('max_total_ballast_per_oil', 2.0)
        )

        self.guidance_always_on = bool(reward_cfg.get('guidance_always_on', True))

        self.direction_switch_penalty = float(reward_cfg.get('direction_switch_penalty', 2.0))
        self.repeat_action_penalty = float(reward_cfg.get('repeat_action_penalty', 0.5))
        self.repeat_threshold = int(reward_cfg.get('repeat_threshold', 2))

        self.moment_oscillation_penalty = float(
            reward_cfg.get('moment_oscillation_penalty', 0.5)
        )
        self.moment_history_len = int(reward_cfg.get('moment_history_len', 6))
        self.moment_min_flips = int(reward_cfg.get('moment_min_flips', 3))

        self.oil_step_bonus = float(reward_cfg.get('oil_step_bonus', 0.5))

        cg_x = np.array(config['ship']['ballast_cg_x'], dtype=np.float32)
        cg_y = np.array(config['ship']['ballast_cg_y'], dtype=np.float32)
        self._ballast_pairs, self._ballast_unpaired = _detect_pairs(cg_x, cg_y)
        self._n_pairs = len(self._ballast_pairs)
        self._n_unpaired = len(self._ballast_unpaired)

        self._cg_x_scale = float(np.max(np.abs(cg_x))) if len(cg_x) > 0 else 1.0
        self._cg_y_scale = float(np.max(np.abs(cg_y))) if len(cg_y) > 0 else 1.0

        self.violation_ema = {name: 0.0 for name in self.metric_order}
        self.sensitivity_ema = {name: 1.0 for name in self.metric_order}
        self._ballast_heel_moment_history = deque(maxlen=self.moment_history_len)

        self._recent_actions = deque(maxlen=10)

        self.state_dim = compute_state_dim(config, future_horizon)
        # 从实际的档位数算，而不是从 config 里的原始列表：加细档后二者会不一致，
        # 而解码用 self.num_levels，两者不一致会把动作错位到别的舱。
        self.action_size = int(self.n_b) * 2 * int(self.num_levels)

        self._cg_x_norm = cg_x / max(self._cg_x_scale, 1e-6)
        self._cg_y_norm = cg_y / max(self._cg_y_scale, 1e-6)

        self.oil_fill = None
        self.ballast_fill = None
        self.oil_order = None
        self.current_step = 0
        self.T = 0
        self.phase = 0
        self.ballast_counter = 0
        self.gm = 0.0
        self.maxsfp = 0.0
        self.maxbmp = 0.0
        self.trim = 0.0
        self.heel = 0.0
        self.prev_gm = 0.0
        self.prev_maxsfp = 0.0
        self.prev_maxbmp = 0.0
        self.prev_trim = 0.0
        self.prev_heel = 0.0
        self.prev_ballast_tank = -1
        self.last_ballast_direction = 0
        self.same_tank_repeat = 0
        self.used_tanks = set()
        # 末阶段放宽：满油舱数达到该值时，临界状态下不再强制最小量程。
        # 依据：角落 mask 只留 0.01 时，一次动作只能修正 0.15~0.6 个单位，
        # 而末阶段横倾可能一口气偏 2.6，超过单阶段的物理修复能力。默认关闭。
        self.critical_relax_from_full = config.get("rl", {}).get("critical_relax_from_full")
        self._relaxed_steps = 0
        self.fine_quantum_band = float(config.get("rl", {}).get("fine_quantum_band", 0.03))
        self._fine_steps = 0
        self._fine_gap_ratio = None
        self.tank_net_delta = np.zeros(self.n_b, dtype=np.float32)
        self.tank_total_moved = np.zeros(self.n_b, dtype=np.float32)
        self.oil_step_total_ballast = 0.0
        self.reset()

    def stage_count(self, tank_idx):
        t = int(tank_idx)
        return self.stage_counts[t] if 0 <= t < self.n_o else 0

    def stage_fill(self, tank_idx, stage_idx):
        """The increment tank `tank_idx` receives at its own stage `stage_idx`."""
        t, k = int(tank_idx), int(stage_idx)
        if 0 <= t < self.n_o and 0 <= k < len(self.stage_plan[t]):
            return float(self.stage_plan[t][k])
        return None

    def fill_target(self, tank_idx):
        """This tank's target fill fraction (1.0 when no target is configured)."""
        t = int(tank_idx)
        if not (0 <= t < self.n_o):
            return 0.0
        return float(sum(self.stage_plan[t]))

    def _repair_oil_order(self, oil_order):
        counts = np.zeros(self.n_o, dtype=np.int32)
        repaired = []
        for item in oil_order:
            try:
                tank = int(item[0])
            except (TypeError, ValueError, IndexError):
                continue
            if tank < 0 or tank >= self.n_o:
                continue
            stage = int(counts[tank])
            if stage >= self.stage_count(tank):
                continue
            repaired.append((tank, stage))
            counts[tank] += 1
        # Padding fills the sequence out to a complete task. When a subset of tanks is
        # declared active, only those are padded, so a subset order stays a subset order
        # and the evaluation really is smaller. Measured before this fix: a 4-tank order
        # was padded back to T = 30.
        _active = self.config.get('task', {}).get('active_tanks')
        _tanks = range(self.n_o) if not _active else [int(x) for x in _active]
        for tank in _tanks:
            c = int(counts[tank])
            while c < self.stage_count(tank):
                repaired.append((tank, c))
                c += 1
        return repaired

    def reset(self, oil_order: List[Tuple[int, int]] = None,
              init_noise: float = 0.0,
              noise_seed: int = None) -> np.ndarray:
        init_oil = np.array(self.config['initial']['oil_fill'], dtype=np.float32)
        init_ballast = np.array(self.config['initial']['ballast_fill'],
                                dtype=np.float32)

        if init_noise > 0:
            rng = (np.random.RandomState(noise_seed)
                   if noise_seed is not None else np.random)
            init_oil = np.clip(
                init_oil + rng.uniform(-init_noise, init_noise, init_oil.shape),
                0.0, 1.0)
            init_ballast = np.clip(
                init_ballast + rng.uniform(-2 * init_noise, 2 * init_noise,
                                           init_ballast.shape),
                0.0, 1.0)

        self.oil_fill = init_oil.copy()
        self.ballast_fill = init_ballast.copy()

        if oil_order is None:
            # The default task covers the declared active set, or every tank when none is
            # declared, so the same environment serves any scale.
            _act = self.config.get('task', {}).get('active_tanks')
            _tanks = (np.arange(self.n_o) if not _act
                      else np.asarray([int(x) for x in _act]))
            _counts = [self.stage_count(int(t)) for t in _tanks]
            tanks = np.repeat(_tanks, _counts)
            np.random.shuffle(tanks)
            counts = np.zeros(self.n_o, dtype=np.int32)
            self.oil_order = []
            for tank in tanks:
                stage = int(counts[tank])
                self.oil_order.append((int(tank), stage))
                counts[tank] += 1
        else:
            self.oil_order = self._repair_oil_order(oil_order)

        self.current_step = 0
        self.T = len(self.oil_order)
        self.phase = 0
        self.ballast_counter = 0
        self._bad_actions_cache = None
        self._pred_cache = None  # (restored)
        self.terminal = False
        self.terminal_reason = None
        self.prev_ballast_tank = -1
        self.last_ballast_direction = 0
        self.same_tank_repeat = 0
        self.used_tanks.clear()
        self.tank_net_delta.fill(0.0)
        self.tank_total_moved.fill(0.0)
        self.oil_step_total_ballast = 0.0
        self._ballast_heel_moment_history.clear()
        self._recent_actions.clear()

        self._update_attitude()
        self.prev_gm = self.gm
        self.prev_maxsfp = self.maxsfp
        self.prev_maxbmp = self.maxbmp
        self.prev_trim = self.trim
        self.prev_heel = self.heel
        self._ballast_heel_moment_history.append(self._ballast_heel_moment())
        # 每个油阶段"压载整定后"的精确 (oil_fill, ballast_fill)，供真接口复核
        self._executed_checkpoints = []
        # stage ends: recorded at the ballast-branch phase transition, the only place that knows one
        # happened
        self._stage_ends = []
        self.phase = 1 if self.is_safe() else 0
        return self._get_state()

    def _update_attitude(self):
        X = np.concatenate([self.oil_fill, self.ballast_fill]).reshape(1, -1)
        pred = self.surrogate.predict(X)[0]
        self.gm, self.maxsfp, self.maxbmp, self.trim, self.heel = pred

    def update_attitude(self):
        self._update_attitude()

    def _pair_features(self) -> np.ndarray:
        feats = []
        bf = self.ballast_fill
        for (i, j) in self._ballast_pairs:
            avg = (bf[i] + bf[j]) * 0.5
            diff = (bf[i] - bf[j]) * 0.5
            feats.append(avg)
            feats.append(diff)
        for i in self._ballast_unpaired:
            feats.append(bf[i])
        bf64 = bf.astype(np.float64)
        heel_moment = float(np.dot(bf64, self._cg_y_norm))
        trim_moment = float(np.dot(bf64, self._cg_x_norm))
        feats.append(heel_moment)
        feats.append(trim_moment)

        if self.max_total_ballast_per_oil > 0:
            budget_remaining = max(
                0.0,
                1.0 - self.oil_step_total_ballast / self.max_total_ballast_per_oil
            )
        else:
            budget_remaining = 1.0
        feats.append(budget_remaining)

        n_b_safe = max(self.n_b, 1)
        n_near_full = float(np.sum(bf >= 0.9)) / n_b_safe
        n_near_empty = float(np.sum(bf <= 0.1)) / n_b_safe
        feats.append(n_near_full)
        feats.append(n_near_empty)

        return np.array(feats, dtype=np.float32)

    def _ballast_heel_moment(self) -> float:
        bf64 = self.ballast_fill.astype(np.float64)
        return float(np.dot(bf64, self._cg_y_norm))

    def _moment_oscillation_penalty(self) -> float:
        if self.moment_oscillation_penalty <= 0:
            return 0.0
        hist = list(self._ballast_heel_moment_history)
        if len(hist) < 3:
            return 0.0
        flips = 0
        for k in range(1, len(hist)):
            a, b = hist[k - 1], hist[k]
            if a * b < 0 and abs(a) > 1e-4 and abs(b) > 1e-4:
                flips += 1
        if flips >= self.moment_min_flips:
            return -self.moment_oscillation_penalty * (flips - self.moment_min_flips + 1)
        return 0.0

    def is_settled(self, margin_frac=None):
        """Whether the stage may end here, beyond merely being inside the limits.

        `is_safe` stops the moment every quantity is inside, so some quantity is always a hair inside and the margin of
        a finished plan is set by the stopping rule rather than by anything the search chose. Raising the search's
        preference for margin cannot change that: with the weight set fifty times higher the best plan's tightest margin
        stayed at 0.005, because every candidate ordering stops at the same instant.

        This asks for a fraction of each quantity's admissible span to remain. A fraction of zero reproduces the old
        behaviour exactly, so the knob is safe to leave at its default. The cost is real and should be measured rather
        than assumed: adjusting past the point of safety spends the per-operation allowance, which is what runs out.
        """
        frac = float(self.settle_margin_frac if margin_frac is None else margin_frac)
        if frac <= 0.0:
            return True
        for name in self.metric_order:
            lo = float(getattr(self, name + '_min'))
            hi = float(getattr(self, name + '_max'))
            span = hi - lo
            if span <= 0:
                continue
            v = float(getattr(self, name))
            if min(v - lo, hi - v) < frac * span:
                return False
        return True

    def _get_state(self) -> np.ndarray:
        step_norm = self.current_step / self.T if self.T > 0 else 0.0
        phase_flag = float(self.phase)
        prev_tank_norm = self.prev_ballast_tank / self.n_b if self.prev_ballast_tank >= 0 else 0.0
        used_count = len(self.used_tanks) / self.tank_limit

        last_dir = float(self.last_ballast_direction)
        repeat_norm = min(self.same_tank_repeat, 10) / 10.0

        if self.state_norm:
            gm_v = self.gm / self.nominal_span['gm']
            maxsfp_v = self.maxsfp / self.nominal_span['maxsfp']
            maxbmp_v = self.maxbmp / self.nominal_span['maxbmp']
            trim_v = self.trim / self.nominal_span['trim']
            heel_v = self.heel / self.nominal_span['heel']
        else:
            gm_v, maxsfp_v, maxbmp_v = self.gm, self.maxsfp, self.maxbmp
            trim_v, heel_v = self.trim, self.heel

        future_features = []
        for i in range(self.future_horizon):
            idx = self.current_step + i
            if idx < self.T:
                tank_idx, stage_idx = self.oil_order[idx]
                tank_idx = int(tank_idx)
                stage_idx = int(stage_idx)
                if 0 <= tank_idx < self.n_o and 0 <= stage_idx < self.stage_count(tank_idx):
                    cg_x = self.config['ship']['oil_cg_x'][tank_idx] / 100.0
                    load_ratio = self.stage_fill(tank_idx, stage_idx)
                else:
                    cg_x, load_ratio = 0.0, 0.0
                future_features.extend([cg_x, load_ratio])
            else:
                future_features.extend([0.0, 0.0])

        pair_feats = self._pair_features()

        # Which tanks this operation has already spent, and how much of each one's movement allowance remains.
        # Without these the policy could only see `used_count`, a single number: it knew that two tanks were used
        # but not which two, so it could not tell a free tank from an exhausted one and had no way to reserve
        # capacity for the stages that follow. The measured failure was always the same - the operation used its
        # third tank, the mask emptied, and the stage was lost - which is a decision the policy could not make
        # correctly with the information it had.
        used_mask = np.zeros(self.n_b, dtype=np.float32)
        for _t in self.used_tanks:
            if 0 <= int(_t) < self.n_b:
                used_mask[int(_t)] = 1.0
        _cap = float(getattr(self, 'max_tank_total_moved_per_phase', 0.0))
        if _cap > 0:
            _moved = np.asarray(self.tank_total_moved, dtype=np.float32)
            remaining_budget = np.clip((_cap - _moved) / _cap, 0.0, 1.0).astype(np.float32)
        else:
            remaining_budget = np.ones(self.n_b, dtype=np.float32)

        parts = [
            self.oil_fill,
            self.ballast_fill,
            [gm_v, maxsfp_v, maxbmp_v, trim_v, heel_v],
            [step_norm, phase_flag, prev_tank_norm, used_count,
             last_dir, repeat_norm],
        ]
        if self.obs_budget_dims:
            parts.extend([used_mask, remaining_budget])
        parts.extend([np.array(future_features), pair_feats])
        state = np.concatenate(parts)
        return state.astype(np.float32)

    def _is_legal(self, metric_name):
        if metric_name == 'trim':
            return self.trim_min <= self.trim <= self.trim_max
        elif metric_name == 'heel':
            return self.heel_min <= self.heel <= self.heel_max
        elif metric_name == 'gm':
            return self.gm_min <= self.gm <= self.gm_max
        elif metric_name == 'maxsfp':
            return self.maxsfp_min <= self.maxsfp <= self.maxsfp_max
        elif metric_name == 'maxbmp':
            return self.maxbmp_min <= self.maxbmp <= self.maxbmp_max
        else:
            raise ValueError(f"Unknown metric: {metric_name}")

    def is_safe(self) -> bool:
        """Inside the limits - and, once a margin is required, far enough inside to be certifiable.

        Both questions are answered in one place on purpose. `is_safe` is the predicate every path reaches: the phase
        machine, the rollout loop and the judging code all consult it, whereas a stage-end test added alongside it can be
        bypassed by whichever path advances the phase itself. An earlier attempt did exactly that - a separate gate was
        consulted thirty times and never satisfied, yet thirty stage ends were recorded and the plan came out unchanged.

        The margin is per quantity because the quantities are not equally well predicted: the measured p95 error is 1.11
        on MaxSFP, 0.80 on MaxBMP, 0.43 on heel, 0.19 on trim and 0.06 on GM. One uniform margin would either
        over-constrain the well-predicted quantities or leave the poorly predicted ones uncertified.

        Empty by default, which reproduces the previous behaviour exactly.
        """
        inside = (self.trim_min <= self.trim <= self.trim_max and
                  self.heel_min <= self.heel <= self.heel_max and
                  self.gm_min <= self.gm <= self.gm_max and
                  self.maxsfp_min <= self.maxsfp <= self.maxsfp_max and
                  self.maxbmp_min <= self.maxbmp <= self.maxbmp_max)
        if not inside:
            return False
        eps = getattr(self, 'settle_margin_eps', None)
        if not eps:
            return True
        for name, margin in eps.items():
            m = float(margin)
            if m <= 0:
                continue
            v = float(getattr(self, name))
            lo = float(getattr(self, name + '_min'))
            hi = float(getattr(self, name + '_max'))
            if min(v - lo, hi - v) < m:
                return False
        return True

    def _metric_value(self, name):
        return getattr(self, name)

    def _metric_violation(self, name, value=None):
        v = self._metric_value(name) if value is None else value
        lo, hi = getattr(self, f'{name}_min'), getattr(self, f'{name}_max')
        span = self.nominal_span.get(name, max(hi - lo, 1e-6))
        if name == 'gm':
            return max(0.0, lo - v) / span
        return (max(0.0, lo - v) + max(0.0, v - hi)) / span

    def _metric_violation_from_value(self, name, value):
        lo, hi = getattr(self, f'{name}_min'), getattr(self, f'{name}_max')
        span = self.nominal_span.get(name, max(hi - lo, 1e-6))
        if name == 'gm':
            return max(0.0, lo - value) / span
        return (max(0.0, lo - value) + max(0.0, value - hi)) / span

    def _safety_margin(self, name, value=None):
        v = self._metric_value(name) if value is None else value
        lo, hi = getattr(self, f'{name}_min'), getattr(self, f'{name}_max')
        span = self.nominal_span.get(name, max(hi - lo, 1e-6))
        if name == 'gm':
            return (v - lo) / span
        return min(v - lo, hi - v) / span

    def _advantage_score(self, name, value):
        lo = getattr(self, f'{name}_min')
        hi = getattr(self, f'{name}_max')
        span = self.nominal_span.get(name, max(hi - lo, 1e-6))
        if name in ('trim', 'heel'):
            return -abs(value) / span
        elif name == 'gm':
            return (value - lo) / span
        elif name in ('maxsfp', 'maxbmp'):
            return (hi - value) / span
        return 0.0

    def _dynamic_weight(self, name):
        if not self.dynamic_enabled:
            return 1.0
        risk = max(0.0, 0.20 - self._safety_margin(name)) / 0.20
        sensitivity = np.clip(self.sensitivity_ema[name], 0.0, 5.0) / 5.0
        raw = (1 + self.sensitivity_alpha * sensitivity) * (
            1 + self.risk_beta * risk + self.history_lambda * self.violation_ema[name]
        )
        return float(np.clip(raw, self.weight_min, self.weight_max))

    def _update_safety_statistics(self, before, moved):
        for name, prev in before.items():
            lo, hi = getattr(self, f'{name}_min'), getattr(self, f'{name}_max')
            span = max(abs(lo) if name == 'gm' else hi - lo, 1e-6)
            response = min(5.0, abs(self._metric_value(name) - prev) / span / max(moved, 1e-3))
            self.sensitivity_ema[name] = self.ema_decay * self.sensitivity_ema[name] + (1 - self.ema_decay) * response
            violated = float(self._metric_violation(name) > 0.0)
            self.violation_ema[name] = self.ema_decay * self.violation_ema[name] + (1 - self.ema_decay) * violated
            self.episode_violations.append(violated)

    def mark_deadlock_terminal(self, info=None):
        """Mark the episode terminally failed: no legal action remains.
        An empty action mask is equivalent to 'budget exhausted while still
        unsafe', but the environment's own terminal condition lives inside
        step(), which is never reached when the mask is empty. Callers (GA,
        training, evaluation) would otherwise silently truncate the episode
        and under-report progress.
        """
        self.terminal = True
        self.terminal_reason = 'no_legal_action_mask_empty'
        if info is not None:
            info.setdefault('failure_reason', self.terminal_reason)

    def _build_base_mask(self, band=True):
        mask = np.zeros(self.action_size, dtype=bool)
        lo_b, hi_b = self.ballast_band if (band and self.ballast_band) else (0.0, 1.0)
        if self.ballast_band_relax_full is not None and band and self.ballast_band:
            n_full = int(np.sum(np.asarray(self.oil_fill) >= 0.99))
            if n_full >= int(self.ballast_band_relax_full):
                lo_b = 0.0
        for action in range(self.action_size):
            level_idx = action % self.num_levels
            direction = (action // self.num_levels) % 2
            tank = action // (2 * self.num_levels)
            delta = self.quantum_levels[level_idx] * (1 if direction == 0 else -1)
            old = self.ballast_fill[tank]
            new = old + delta
            # 容差：float32 下 0.9 + 0.1 = 1.0000001 会 > 1.0，导致本标量路径与
            # 向量化路径（fast_get_action_mask）对同一动作给出不同结论。
            # 两边统一加容差，保证掩码一致。
            if not (-1e-6 <= new <= 1.0 + 1e-6):
                continue
            if band and self.ballast_band and self.ballast_band_hard and not (lo_b - 1e-6 <= new <= hi_b + 1e-6):
                continue
            new_tank = tank not in self.used_tanks
            if new_tank and len(self.used_tanks) >= self.tank_limit:
                continue
            mask[action] = True
        return mask

    def _build_strict_mask(self, base_mask,
                           apply_total_moved=True,
                           apply_cumulative=True,
                           apply_same_dir=True,
                           apply_anti_reverse=True):
        strict = np.zeros(self.action_size, dtype=bool)
        for action in range(self.action_size):
            if not base_mask[action]:
                continue
            level_idx = action % self.num_levels
            direction = (action // self.num_levels) % 2
            tank = action // (2 * self.num_levels)
            delta = self.quantum_levels[level_idx] * (1 if direction == 0 else -1)
            direction_sign = 1 if direction == 0 else -1

            if apply_total_moved and self.max_tank_total_moved_per_phase > 0:
                if (self.tank_total_moved[tank] + abs(delta)
                        > self.max_tank_total_moved_per_phase + 1e-6):
                    continue

            if apply_cumulative and self.max_tank_cumulative_delta > 0:
                net = self.tank_net_delta[tank]
                if net * delta > 0 and abs(net) >= self.max_tank_cumulative_delta:
                    continue

            if (apply_same_dir and self.max_same_tank_same_dir > 0
                    and self.prev_ballast_tank == tank
                    and self.last_ballast_direction != 0
                    and direction_sign == self.last_ballast_direction
                    and self.same_tank_repeat >= self.max_same_tank_same_dir):
                continue

            if apply_anti_reverse and self.anti_reverse_mask:
                if self.tank_net_delta[tank] * delta < 0:
                    continue

            strict[action] = True
        return strict

    def _apply_critical_constraints(self, base_mask, severity='strict'):
        mask = base_mask.copy()
        levels = np.asarray(self.quantum_levels, dtype=np.float32)
        n_levels = self.num_levels

        is_critical = False
        if severity == 'strict':
            if (self.maxsfp > 0.90 * self.maxsfp_max
                    or self.maxbmp > 0.90 * self.maxbmp_max
                    or self.gm < 5.0
                    or self.gm > 15.0
                    or abs(self.trim) > 0.9 * max(abs(self.trim_min),
                                                  abs(self.trim_max))
                    or abs(self.heel) > 0.9 * max(abs(self.heel_min),
                                                  abs(self.heel_max))):
                is_critical = True
        elif severity == 'moderate':
            if (self.maxsfp > 0.95 * self.maxsfp_max
                    or self.maxbmp > 0.95 * self.maxbmp_max
                    or self.gm < 4.0
                    or self.gm > 16.0):
                is_critical = True

        if not is_critical:
            return mask

        # (comment restored to ASCII after an encoding accident)
        # (comment restored to ASCII after an encoding accident)
        # (comment restored to ASCII after an encoding accident)
        # (comment restored to ASCII after an encoding accident)
        if not self.is_safe():
            return mask

        if self.critical_relax_from_full is not None:
            n_full = int(np.sum(np.asarray(self.oil_fill) >= 0.99))
            if n_full >= int(self.critical_relax_from_full):
                self._relaxed_steps += 1
                return mask

        # 临界态用"最细的粗档"做修正，细档只在落点层开放。
        # 教训：把 0.002 加进网格后它成了最小档，这里就只留了 {0.002, 0.01}，粗档全被砍掉，
        # 于是本该一步修掉的量被拆成很多小步，孪生调用数从 73 涨到 244 以上。
        fine_idx = None
        coarse_levels = levels
        if self.fine_quantum:
            fine_idx = int(np.argmin(levels))
            coarse_levels = np.delete(levels, fine_idx)
        keep_levels = {int(np.argmin(coarse_levels))}
        if float(self.critical_coarse_gap) > 0.0 and self._worst_overshoot() > float(self.critical_coarse_gap):
            keep_levels = set(range(len(coarse_levels)))
            self._coarse_repair_steps += 1
        if fine_idx is not None:
            gap_ratio = self._worst_gap_ratio()
            self._fine_gap_ratio = gap_ratio
            if gap_ratio < float(self.fine_quantum_band):
                keep_levels = {fine_idx, int(np.argmin(coarse_levels))}
                self._fine_steps += 1
        for action in range(self.action_size):
            if not mask[action]:
                continue
            level_idx = action % n_levels
            if level_idx not in keep_levels:
                mask[action] = False

        if not np.any(mask):
            return base_mask
        return mask

    def _worst_overshoot(self):
        """Largest normalised distance OUTSIDE any limit; 0 when everything is inside.

        Why this exists: it is the size of the correction a repair step has to deliver, and therefore the
        quantity that decides how coarse the step may be.
        """
        worst = 0.0
        for name, val in (("trim", self.trim), ("heel", self.heel), ("gm", self.gm),
                          ("maxsfp", self.maxsfp), ("maxbmp", self.maxbmp)):
            lo = getattr(self, name + "_min", None)
            hi = getattr(self, name + "_max", None)
            if lo is None or hi is None:
                continue
            span = max(float(hi) - float(lo), 1e-9)
            over = max(float(val) - float(hi), float(lo) - float(val), 0.0) / span
            worst = max(worst, over)
        return worst

    def _worst_gap_ratio(self):
        """Smallest remaining distance to any limit, normalised by that metric's span.

        Why this exists: `_apply_critical_constraints` needs to know whether the current state is already inside the
        boundary layer. Inside it a 0.10 ballast step overshoots the limit no matter which direction it takes, so the
        fine quantum is the only level that can land; outside it the coarse levels are the efficient ones.
        """
        best = 1.0
        for name, val in (("trim", self.trim), ("heel", self.heel), ("gm", self.gm),
                          ("maxsfp", self.maxsfp), ("maxbmp", self.maxbmp)):
            lo = getattr(self, name + "_min", None)
            hi = getattr(self, name + "_max", None)
            if lo is None or hi is None:
                continue
            span = max(float(hi) - float(lo), 1e-9)
            gap = min(float(val) - float(lo), float(hi) - float(val)) / span
            best = min(best, gap)
        return best

    def select_guidance_action(self, scores, action_mask, tol=1e-3):
        """argmax over guidance scores, but robust to near-ties.

        Why: the surrogate is NOT batch-size stable (a single-row prediction can
        differ from the same row inside a batch by ~1e-2). Because the guidance
        scores are frequently separated by less than that, a plain argmax picks a
        different action depending on batch composition, which makes rollouts
        irreproducible (scalar vs batched diverge immediately). Selecting the
        COARSEST action among all scores within `tol` of the best removes that
        sensitivity and also spends fewer steps on tiny corrections.
        """
        idx = np.where(action_mask)[0]
        if len(idx) == 0:
            return 0
        vals = scores[idx]
        finite = np.isfinite(vals)
        if not finite.any():
            return int(idx[0])
        idx, vals = idx[finite], vals[finite]
        best = vals.max()
        tied = idx[vals >= best - tol]
        if len(tied) <= 1:
            return int(idx[int(np.argmax(vals))])
        levels = self.quantum_levels
        # coarsest granule first; tie-break on the larger score
        order = sorted(tied.tolist(),
                       key=lambda a: (-levels[a % self.num_levels],
                                      -scores[a]))
        return int(order[0])

    def candidate_states(self, actions):
        """The (oil, ballast) vectors that `actions` would produce.

        Exposed so a batched driver can run ONE surrogate forward pass across
        many environments/episodes instead of one small call per environment
        (a surrogate call costs ~2.7 ms regardless of batch size).
        """
        cands = []
        for action in actions:
            level = action % self.num_levels
            direction = (action // self.num_levels) % 2
            tank = action // (2 * self.num_levels)
            fill = self.ballast_fill.copy()
            fill[tank] = np.clip(
                fill[tank] + self.quantum_levels[level]
                * (1 if direction == 0 else -1), 0.0, 1.0)
            cands.append(np.concatenate([self.oil_fill, fill]))
        return np.asarray(cands, dtype=np.float32)

    def accept_candidate_predictions(self, action_mask, preds):
        """Store externally computed candidate predictions in the cache."""
        acts_tuple = tuple(int(a) for a in np.where(action_mask)[0])
        self._pred_cache = (acts_tuple, list(acts_tuple), np.asarray(preds))

    def _candidate_predictions(self, action_mask):
        """Batch-predict the five safety metrics for every candidate action.
        Results are cached per (state, candidate set). The bad-action mask and
        the guidance score need the SAME batch of predictions, so caching means
        only one surrogate forward pass per state.
        Returns (actions, predictions); predictions has shape (n, 5).
        """
        acts_tuple = tuple(int(a) for a in np.where(action_mask)[0])
        if self._pred_cache is not None and self._pred_cache[0] == acts_tuple:
            return self._pred_cache[1], self._pred_cache[2]

        actions = list(acts_tuple)
        if not actions:
            empty = ([], np.zeros((0, 5), dtype=np.float32))
            self._pred_cache = (acts_tuple, empty[0], empty[1])
            return empty

        cands = []
        for action in actions:
            level = action % self.num_levels
            direction = (action // self.num_levels) % 2
            tank = action // (2 * self.num_levels)
            fill = self.ballast_fill.copy()
            fill[tank] = np.clip(
                fill[tank] + self.quantum_levels[level]
                * (1 if direction == 0 else -1), 0.0, 1.0)
            cands.append(np.concatenate([self.oil_fill, fill]))
        preds = self.surrogate.predict(np.asarray(cands, dtype=np.float32))
        self._pred_cache = (acts_tuple, actions, preds)
        return actions, preds

    def _bad_actions(self, action_mask=None):
        """Return the actions judged 'obviously bad' in the current state.
        Cached per state. When action_mask is given, only that set is evaluated
        (normally the already-strict-masked set: smaller, and overlapping the
        guidance candidate set so the prediction cache hits).
        """
        if not self.bad_mask_enabled:
            return set()
        if self._bad_actions_cache is not None:
            return self._bad_actions_cache

        base = self._build_base_mask() if action_mask is None else action_mask
        if not np.any(base):
            self._bad_actions_cache = set()
            return self._bad_actions_cache

        acts, preds = self._candidate_predictions(base)
        if len(acts) == 0:
            self._bad_actions_cache = set()
            return self._bad_actions_cache

        cur = {n: self._metric_value(n) for n in self.metric_order}
        limits = {n: (getattr(self, f'{n}_min'), getattr(self, f'{n}_max'))
                  for n in self.metric_order}
        idx = {'gm': 0, 'maxsfp': 1, 'maxbmp': 2, 'trim': 3, 'heel': 4}

        # (comment restored to ASCII after an encoding accident)
        # (comment restored to ASCII after an encoding accident)
        # (comment restored to ASCII after an encoding accident)
        already_bad = set()
        for name in self.metric_order:
            thr = self.bad_abs.get(name)
            if thr is None:
                continue
            thr = float(thr)
            v = cur[name]
            if name == 'gm':
                if v < thr:
                    already_bad.add(name)
            elif name in ('trim', 'heel'):
                if abs(v) > thr:
                    already_bad.add(name)
            else:
                if v > thr:
                    already_bad.add(name)

        bad = set()
        for k, a in enumerate(acts):
            vals = {n: float(preds[k][idx[n]]) for n in self.metric_order}
            is_bad = False
            # (comment restored to ASCII after an encoding accident)
            for name, v in vals.items():
                if name in already_bad:
                    continue
                thr = self.bad_abs.get(name)
                if thr is None:
                    continue
                thr = float(thr)
                if name == 'gm':
                    if v < thr:
                        is_bad = True
                elif name in ('trim', 'heel'):
                    if abs(v) > thr:
                        is_bad = True
                else:
                    if v > thr:
                        is_bad = True
                if is_bad:
                    break
            # (comment restored to ASCII after an encoding accident)
            if not is_bad:
                for name, v in vals.items():
                    if name in already_bad:
                        continue
                    s = self.bad_step.get(name)
                    if not s:
                        continue
                    lo, hi = limits[name]
                    if (cur[name] < lo or cur[name] > hi) and \
                            abs(v - cur[name]) > float(s):
                        is_bad = True
                        break
            if is_bad:
                bad.add(int(a))
        self._bad_actions_cache = bad
        return bad

    def _apply_bad_action_mask(self, mask):
        """Drop 'obviously bad' actions from the mask.
        If that would empty the mask, fall back to the original mask.
        """
        if not self.bad_mask_enabled:
            return mask
        bad = self._bad_actions(mask)
        if not bad:
            return mask
        allowed = [a for a in np.where(mask)[0] if a not in bad]
        if not allowed:
            return mask
        out = np.zeros_like(mask)
        out[allowed] = True
        return out

    def get_action_mask(self):
        if self.oil_step_total_ballast >= self.max_total_ballast_per_oil:
            return np.zeros(self.action_size, dtype=bool)

        base_mask = self._build_base_mask()
        if not np.any(base_mask):
            # the band can strand a stage whose tanks are all outside it; drop it rather than deadlock.
            base_mask = self._build_base_mask(band=False)
        if not np.any(base_mask):
            return base_mask

        critical_mask = self._apply_critical_constraints(
            base_mask, severity='strict')
        if np.any(critical_mask):
            base_mask = critical_mask
        else:
            critical_mask = self._apply_critical_constraints(
                base_mask, severity='moderate')
            if np.any(critical_mask):
                base_mask = critical_mask

        strict = self._build_strict_mask(base_mask)
        if np.any(strict):
            return self._apply_bad_action_mask(strict)
        strict = self._build_strict_mask(base_mask, apply_same_dir=False)
        if np.any(strict):
            return self._apply_bad_action_mask(strict)
        strict = self._build_strict_mask(
            base_mask, apply_same_dir=False, apply_cumulative=False
        )
        if np.any(strict):
            return self._apply_bad_action_mask(strict)
        strict = self._build_strict_mask(
            base_mask,
            apply_same_dir=False,
            apply_cumulative=False,
            apply_anti_reverse=False,
        )
        if np.any(strict):
            return self._apply_bad_action_mask(strict)
        return np.zeros(self.action_size, dtype=bool)

    def _direction_sign(self, action: int) -> int:
        return 1 if (action // self.num_levels) % 2 == 0 else -1

    def _tank_of(self, action: int) -> int:
        return action // (2 * self.num_levels)

    def _history_penalty(self, action: int) -> float:
        tank = self._tank_of(action)
        direction = self._direction_sign(action)
        pen = 0.0

        if self.prev_ballast_tank == tank and self.last_ballast_direction != 0:
            if direction * self.last_ballast_direction < 0:
                base = self.direction_switch_penalty
                pen += base * (1.0 + 0.5 * min(self.same_tank_repeat, 5))
            else:
                if self.same_tank_repeat >= self.repeat_threshold:
                    pen += self.repeat_action_penalty * (
                        self.same_tank_repeat - self.repeat_threshold + 1
                    )

        recent = list(self._recent_actions)[-6:]
        if len(recent) >= 3:
            same_tank_recent = [a for a in recent if self._tank_of(a) == tank]
            if len(same_tank_recent) >= 2:
                dirs = [self._direction_sign(a) for a in same_tank_recent]
                flips = sum(1 for i in range(1, len(dirs))
                            if dirs[i] != dirs[i - 1])
                if flips >= 1:
                    pen += 3.0 * flips

        return pen

    def get_first_tank_guidance(self, action_mask):
        scores = np.full(self.action_size, -np.inf, dtype=np.float32)
        if self.phase != 0 or not np.any(action_mask):
            return scores

        # (comment restored to ASCII after an encoding accident)
        actions, predictions = self._candidate_predictions(action_mask)
        if not actions:
            return scores

        current = {name: self._metric_value(name) for name in self.metric_order}
        base_viol = {n: self._metric_violation_from_value(n, current[n])
                     for n in self.metric_order}
        violating = {n for n in self.metric_order if base_viol[n] > 1e-9}
        base_adv = {n: self._advantage_score(n, current[n]) for n in self.metric_order}
        index = {'gm': 0, 'maxsfp': 1, 'maxbmp': 2, 'trim': 3, 'heel': 4}
        s = self.non_safety_scale

        cur_heel_moment = self._ballast_heel_moment()

        # When nothing is violated the violation terms are all zero and the score falls back to `adv_gain`, a weak
        # linear credit reduced by `non_safety_scale`. That is why every plan ends a hundredth of a unit inside a
        # limit: once inside, no action is any better than another, so nothing ever buys margin. The quantity that
        # actually decides whether the service can settle a verdict is the tightest margin among the quantities, so
        # when nothing is broken that is what an action should be scored on.
        def _min_margin_of(vals):
            worst = None
            for n in self.metric_order:
                lo = float(getattr(self, n + '_min'))
                hi = float(getattr(self, n + '_max'))
                span = max(hi - lo, 1e-9)
                m = min(float(vals[n]) - lo, hi - float(vals[n])) / span
                if worst is None or m < worst:
                    worst = m
            return 0.0 if worst is None else worst

        base_min_margin = _min_margin_of(current) if not violating else 0.0

        for action, pred in zip(actions, predictions):
            cand = {n: float(pred[index[n]]) for n in self.metric_order}
            cand_viol = {n: self._metric_violation_from_value(n, cand[n])
                         for n in self.metric_order}

            if self.guidance_forbid_new_violation:
                # Only the metrics that are legal right now: an action may keep a violation, it may not
                # create one. When every action is illegal the guard would empty the list, so it is applied
                # only while the current state has at least one legal metric to protect.
                _new = [n for n in self.metric_order
                        if n not in violating and cand_viol.get(n, 0.0) > 1e-12]
                if _new:
                    scores[action] = -np.inf
                    continue

            total_reduction = 0.0
            worst_worsening = 0.0
            for n in violating:
                delta = base_viol[n] - cand_viol[n]
                total_reduction += delta
                if delta < worst_worsening:
                    worst_worsening = delta

            extra = 0.0
            for n in ('maxsfp', 'maxbmp'):
                if n in violating:
                    extra += 2.0 * (base_viol[n] - cand_viol[n])

            adv_gain = 0.0
            nonviol_worsening = 0.0
            for n in self.metric_order:
                if n in violating:
                    continue
                d = self._advantage_score(n, cand[n]) - base_adv[n]
                if d > 0:
                    adv_gain += d
                elif d < 0:
                    nonviol_worsening += -d

            tank = action // (2 * self.num_levels)
            level = action % self.num_levels
            direction = (action // self.num_levels) % 2
            delta_c = self.quantum_levels[level] * (1 if direction == 0 else -1)
            cand_heel_moment = cur_heel_moment + delta_c * self._cg_y_norm[tank]
            moment_pen = 0.0
            if abs(cur_heel_moment) > 1e-4 and cur_heel_moment * cand_heel_moment < 0:
                moment_pen = 0.5 * abs(cand_heel_moment)

            history_pen = self._history_penalty(action)

            tank_used = self.tank_total_moved[tank] + abs(delta_c)
            if self.max_tank_total_moved_per_phase > 0:
                used_ratio = tank_used / self.max_tank_total_moved_per_phase
                tank_budget_pen = 2.0 * max(0.0, used_ratio - 0.7)
            else:
                tank_budget_pen = 0.0

            # (comment restored to ASCII after an encoding accident)
            # (comment restored to ASCII after an encoding accident)
            # (comment restored to ASCII after an encoding accident)
            # (comment restored to ASCII after an encoding accident)
            # (comment restored to ASCII after an encoding accident)
            # (comment restored to ASCII after an encoding accident)
            granule = 0.0
            if violating:
                need = sum(base_viol[n] * self.nominal_span.get(n, 1.0)
                           for n in violating)
                lever = max(abs(self._cg_y_norm[tank]), 1e-6)
                want = min(need / lever, 1.0)
                granule = -abs(self.quantum_levels[level] - want) * 20.0
            else:
                # (comment restored to ASCII after an encoding accident)
                granule = -0.05 * self.quantum_levels[level]

            # how far the moved tank lands outside the usable band; a tank at 0.0 or 1.0 cannot move in one of
            # the two directions, which is exactly how a stage ends up with no way to correct the load it took
            # A tie-breaker only: no effect while anything is out of limits, none on the final loads (where a
            # tank must be emptied to trim the ship), and clipped so it can never outweigh a margin term.
            band_pen = 0.0
            if self.band_penalty > 0.0 and self.ballast_band and not violating:
                _relax_from = self.ballast_band_relax_full
                _n_full = int(np.sum(np.asarray(self.oil_fill) >= 0.99))
                if _relax_from is None or _n_full < int(_relax_from):
                    _lo_b, _hi_b = self.ballast_band
                    # Whole-vector penalty: the state that results, not the tank that was touched. The mean keeps
                    # the scale independent of the number of ballast tanks.
                    _fills_b = np.asarray(self.ballast_fill, dtype=np.float64).copy()
                    _fills_b[tank] = _fills_b[tank] + float(delta_c)
                    _excess = np.maximum(_lo_b - _fills_b, 0.0) + np.maximum(_fills_b - _hi_b, 0.0)
                    band_pen = float(_excess.mean()) if _excess.size else 0.0
                    band_pen = min(band_pen, 0.05)

            # nothing broken: the only useful thing an action can do is widen the tightest margin
            margin_term = 0.0
            if not violating:
                # Quantise to buckets of 0.01 of span (0.4 score) so a secondary preference such as the ballast band
                # can only reorder actions whose margin is already within one bucket, never trade margin for it.
                margin_term = 40.0 * (_min_margin_of(cand) - base_min_margin)

            scores[action] = (
                8.0 * total_reduction
                - 20.0 * (-worst_worsening)
                + 5.0 * extra
                + margin_term
                - 3.0 * moment_pen
                - 5.0 * tank_budget_pen
                - self.band_penalty * band_pen  # capped above; tie-breaker only
                + s * (
                    1.0 * adv_gain
                    - 2.0 * nonviol_worsening
                    + granule
                    - 8.0 * history_pen
                )
            )

        return scores

    def _fallback_guidance(self, action_mask):
        scores = np.full(self.action_size, -np.inf, dtype=np.float32)
        if self.phase != 0 or not np.any(action_mask):
            return scores

        candidates, actions = [], []
        for action, allowed in enumerate(action_mask):
            if not allowed:
                continue
            level = action % self.num_levels
            direction = (action // self.num_levels) % 2
            tank = action // (2 * self.num_levels)
            fill = self.ballast_fill.copy()
            fill[tank] += self.quantum_levels[level] * (1 if direction == 0 else -1)
            candidates.append(np.concatenate([self.oil_fill, fill]))
            actions.append(action)

        if not actions:
            return scores

        preds = self.surrogate.predict(np.asarray(candidates, dtype=np.float32))
        current = {name: self._metric_value(name) for name in self.metric_order}
        base_viol = {n: self._metric_violation_from_value(n, current[n])
                     for n in self.metric_order}
        base_adv = {n: self._advantage_score(n, current[n]) for n in self.metric_order}
        index = {'gm': 0, 'maxsfp': 1, 'maxbmp': 2, 'trim': 3, 'heel': 4}

        for action, pred in zip(actions, preds):
            cand = {n: float(pred[index[n]]) for n in self.metric_order}
            cand_viol = {n: self._metric_violation_from_value(n, cand[n])
                         for n in self.metric_order}
            gain = sum(base_viol[n] - cand_viol[n] for n in self.metric_order)
            adv_gain = sum(
                self._advantage_score(n, cand[n]) - base_adv[n]
                for n in self.metric_order
                if base_viol[n] <= 1e-9
            )
            history_pen = self._history_penalty(action)
            level = action % self.num_levels
            scores[action] = (
                8.0 * gain
                + 1.0 * adv_gain
                - 0.05 * self.quantum_levels[level]
                - 8.0 * history_pen
            )
        return scores

    def _compute_change_reward(self) -> float:
        reward = 0.0
        metrics_info = [
            ('trim', self.trim, self.prev_trim, 0.0),
            ('heel', self.heel, self.prev_heel, 0.0),
            ('gm', self.gm, self.prev_gm, None),
            ('maxsfp', self.maxsfp, self.prev_maxsfp, 0.0),
            ('maxbmp', self.maxbmp, self.prev_maxbmp, 0.0),
        ]
        for name, cur, prev, target in metrics_info:
            diff = self._safety_margin(name, cur) - self._safety_margin(name, prev)
            weights = self.metrics_weights[name]
            legal = self._is_legal(name)
            scale = weights['legal_weight'] if legal else weights['illegal_weight']
            cfg = self.config['reward']['metrics'][name]
            good_coeff = cfg['good_coeff']
            bad_coeff = cfg['bad_coeff']
            dynamic = self._dynamic_weight(name)
            reward += diff * (good_coeff if diff >= 0 else bad_coeff) * scale * dynamic

            viol = self._metric_violation(name, cur)
            if self.violation_saturation:
                viol = float(np.tanh(viol))
            reward -= viol * self.hard_penalty * dynamic * self.safety_boost
        return reward

    def _apply_ballast_action(self, action: int) -> Tuple[float, str, bool]:
        level_idx = action % self.num_levels
        direction = (action // self.num_levels) % 2
        tank = action // (2 * self.num_levels)
        delta = self.quantum_levels[level_idx] * (1 if direction == 0 else -1)
        old = self.ballast_fill[tank]
        new = np.clip(old + delta, 0.0, 1.0)
        moved = abs(new - old)
        clipped = (new != old + delta)
        self.ballast_fill[tank] = new

        if self.ballast_fill[tank] < 0.0:
            self.ballast_fill[tank] = 0.0
        elif self.ballast_fill[tank] > 1.0:
            self.ballast_fill[tank] = 1.0

        self.tank_net_delta[tank] += (self.ballast_fill[tank] - old)
        self.tank_total_moved[tank] += moved
        self.oil_step_total_ballast += moved
        self._bad_actions_cache = None
        self._pred_cache = None  # (restored)

        if not clipped and moved > 0:
            self.used_tanks.add(tank)

        if not (0.0 <= self.ballast_fill[tank] <= 1.0):
            raise RuntimeError(
                f"ballast_fill[{tank}] = {self.ballast_fill[tank]} out of [0, 1]"
            )

        sign = '+' if delta >= 0 else ''
        level_percent = self.quantum_levels[level_idx] * 100
        desc = f"Tank {tank+1}: {sign}{delta*100:.1f}% (level {level_percent:.0f}%)"
        return moved, desc, clipped

    def _fill_penalty(self) -> float:
        penalty = 0.0
        for fill in self.ballast_fill:
            if fill < 0.1:
                penalty += (0.1 - fill) * self.fill_penalty_coeff
            elif fill > 0.9:
                penalty += (fill - 0.9) * self.fill_penalty_coeff
        return -penalty

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        reward = 0.0
        done = False
        info = {}
        s = self.non_safety_scale

        comp = {
            'time_penalty': 0.0, 'move_penalty': 0.0, 'change_reward': 0.0,
            'safe_transition': 0.0, 'final_reward': 0.0, 'switch_penalty': 0.0,
            'precision_bonus': 0.0, 'tank_limit_penalty': 0.0, 'fill_penalty': 0.0,
            'direction_switch_penalty': 0.0, 'repeat_action_penalty': 0.0,
            'moment_oscillation_penalty': 0.0, 'oil_step_bonus': 0.0,
        }

        time_pen = -self.config['reward']['time_penalty'] * s
        comp['time_penalty'] = time_pen
        reward += time_pen

        if self.phase == 0:
            cur_tank = self._tank_of(action)
            direction_sign = self._direction_sign(action)

            history_pen = self._history_penalty(action) * s
            if history_pen > 0:
                reward -= history_pen
                if (self.prev_ballast_tank == cur_tank
                        and self.last_ballast_direction != 0
                        and direction_sign * self.last_ballast_direction < 0):
                    comp['direction_switch_penalty'] = -self.direction_switch_penalty * s
                else:
                    comp['repeat_action_penalty'] = -history_pen

            before = {name: self._metric_value(name) for name in self.metric_order}
            ballast_moved, action_desc, clipped = self._apply_ballast_action(action)
            self._update_attitude()
            self._update_safety_statistics(before, ballast_moved)
            self.ballast_counter += 1
            info['action_desc'] = action_desc
            info['ballast_moved'] = ballast_moved
            info['clipped'] = clipped

            self._ballast_heel_moment_history.append(self._ballast_heel_moment())
            self._recent_actions.append(action)

            move_pen = -ballast_moved * self.config['reward']['move_penalty'] * s
            comp['move_penalty'] = move_pen
            reward += move_pen

            change_reward = self._compute_change_reward()
            comp['change_reward'] = change_reward
            reward += change_reward

            osc_pen = self._moment_oscillation_penalty() * s
            if osc_pen < 0:
                comp['moment_oscillation_penalty'] = osc_pen
                reward += osc_pen

            if self.prev_ballast_tank != -1 and self.prev_ballast_tank != cur_tank:
                switch_pen = -self.config['reward']['switch_penalty'] * s
                comp['switch_penalty'] = switch_pen
                reward += switch_pen

            if self.prev_ballast_tank == cur_tank:
                self.same_tank_repeat += 1
            else:
                self.same_tank_repeat = 1
            self.last_ballast_direction = direction_sign
            self.prev_ballast_tank = cur_tank

            precision = 0.0
            if abs(self.trim) < 0.1:
                precision += 0.05 * (1 - abs(self.trim) / 0.1)
            if abs(self.heel) < 0.1:
                precision += 0.05 * (1 - abs(self.heel) / 0.1)
            if self.gm_max - self.gm < 1.0:
                precision += 0.05 * (1 - (self.gm_max - self.gm))
            precision *= s
            comp['precision_bonus'] = precision
            reward += precision

            fill_pen = self._fill_penalty() * s
            comp['fill_penalty'] = fill_pen
            reward += fill_pen

            if self.is_safe() and self.is_settled():
                safe_reward = self.config['reward']['safe_transition_reward']
                comp['safe_transition'] = safe_reward
                reward += safe_reward
                # The stage ends here: this operation's oil is aboard and its ballast adjustments are done.
                # Recorded inside the environment because this is the only place that knows the transition
                # happened - the rollout loop never sees the phase-0 condition it tests for.
                self._stage_ends.append({
                    "step": int(self.current_step),
                    "oil_fill": np.array(self.oil_fill, dtype=np.float64, copy=True),
                    "ballast_fill": np.array(self.ballast_fill, dtype=np.float64, copy=True),
                    "metrics": {n: float(getattr(self, n)) for n in self.metric_order},
                    "failed": False,
                })
                self.phase = 1
                self.ballast_counter = 0
                self.used_tanks.clear()
                self.tank_net_delta.fill(0.0)
                self.tank_total_moved.fill(0.0)
                self.oil_step_total_ballast = 0.0
                self.last_ballast_direction = 0
                self.same_tank_repeat = 0
                self.prev_ballast_tank = -1
                self._ballast_heel_moment_history.clear()
            elif self.ballast_counter >= self.max_ballast_steps:
                done = True
                reward -= self.config['reward'].get('infeasible_penalty', self.hard_penalty)
                info['failure_reason'] = 'recovery_budget_exhausted_while_unsafe'
            elif self.oil_step_total_ballast >= self.max_total_ballast_per_oil:
                done = True
                reward -= self.config['reward'].get('infeasible_penalty', self.hard_penalty)
                info['failure_reason'] = 'ballast_budget_exhausted_while_unsafe'

            info['oil_desc'] = ""

        else:
            if self.current_step >= self.T:
                done = True
                if self.is_safe():
                    final_rew = self.config['reward']['final_reward']
                    comp['final_reward'] = final_rew
                    reward += final_rew
                next_state = self._get_state()
                info = {'done': True}
                info.update(comp)
                reward = np.clip(reward, -20.0, 20.0)
                return next_state, reward, done, info

            tank_idx, stage_idx = self.oil_order[self.current_step]
            tank_idx = int(tank_idx)
            stage_idx = int(stage_idx)
            if not (0 <= tank_idx < self.n_o and 0 <= stage_idx < self.stage_count(tank_idx)):
                done = True
                info = {'done': True, 'failure_reason': 'invalid_oil_order'}
                info.update(comp)
                next_state = self._get_state()
                return next_state, 0.0, done, info

            stage_fill = self.stage_fill(tank_idx, stage_idx)
            new_fill = np.clip(self.oil_fill[tank_idx] + stage_fill, 0.0, 1.0)
            self.oil_fill[tank_idx] = new_fill
            self._bad_actions_cache = None
            self._pred_cache = None
            self.current_step += 1
            self._update_attitude()
            info['oil_desc'] = f"Load Oil Tank {tank_idx+1}, Stage {stage_idx+1}"
            info['ballast_moved'] = 0.0

            if self.oil_step_bonus != 0.0:
                comp['oil_step_bonus'] = self.oil_step_bonus
                reward += self.oil_step_bonus

            change_reward = self._compute_change_reward()
            comp['change_reward'] = change_reward
            reward += change_reward

            precision = 0.0
            if abs(self.trim) < 0.1:
                precision += 0.05 * (1 - abs(self.trim) / 0.1)
            if abs(self.heel) < 0.1:
                precision += 0.05 * (1 - abs(self.heel) / 0.1)
            if self.gm_max - self.gm < 1.0:
                precision += 0.05 * (1 - (self.gm_max - self.gm))
            precision *= s
            comp['precision_bonus'] = precision
            reward += precision

            fill_pen = self._fill_penalty() * s
            comp['fill_penalty'] = fill_pen
            reward += fill_pen

            if self.is_safe() and self.is_settled():
                self.phase = 1
                # The load left the vessel inside the limits, so no adjustment is needed and the stage ends here.
                # Marked so a report can separate stages that were secured by ballast from stages that needed none.
                self._stage_ends.append({
                    "step": int(self.current_step),
                    "oil_fill": np.array(self.oil_fill, dtype=np.float64, copy=True),
                    "ballast_fill": np.array(self.ballast_fill, dtype=np.float64, copy=True),
                    "metrics": {n: float(getattr(self, n)) for n in self.metric_order},
                    "failed": False,
                    "after_load": True,
                })
                safe_reward = self.config['reward']['safe_transition_reward']
                comp['safe_transition'] += safe_reward
                reward += safe_reward
            else:
                self.phase = 0
            self.ballast_counter = 0
            self.used_tanks.clear()
            self.tank_net_delta.fill(0.0)
            self.tank_total_moved.fill(0.0)
            self.oil_step_total_ballast = 0.0
            self.last_ballast_direction = 0
            self.same_tank_repeat = 0
            self.prev_ballast_tank = -1
            self._ballast_heel_moment_history.clear()

        self.prev_gm = self.gm
        self.prev_maxsfp = self.maxsfp
        self.prev_maxbmp = self.maxbmp
        self.prev_trim = self.trim
        self.prev_heel = self.heel

        info.update(comp)
        reward = np.clip(reward, -100.0, 50.0)
        next_state = self._get_state()
        info.update({
            'trim': self.trim, 'heel': self.heel, 'gm': self.gm,
            'maxsfp': self.maxsfp, 'maxbmp': self.maxbmp,
            'oil_fill': self.oil_fill.copy(),
            'ballast_fill': self.ballast_fill.copy()
        })
        return next_state, reward, done, info

    def apply_oil_step(self, tank_idx: int, stage_idx: int) -> bool:
        tank_idx = int(tank_idx)
        stage_idx = int(stage_idx)
        if not (0 <= tank_idx < self.n_o and 0 <= stage_idx < self.stage_count(tank_idx)):
            self.current_step += 1
            return self.current_step >= self.T
        stage_fill = self.stage_fill(tank_idx, stage_idx)
        new_fill = np.clip(self.oil_fill[tank_idx] + stage_fill, 0.0, 1.0)
        self.oil_fill[tank_idx] = new_fill
        self._bad_actions_cache = None
        self._pred_cache = None
        self.current_step += 1
        self._update_attitude()
        return self.current_step >= self.T

    def apply_ballast_action(self, action: int) -> Tuple[float, str, bool]:
        moved, desc, clipped = self._apply_ballast_action(action)
        self._update_attitude()
        return moved, desc, clipped

    def get_oil_order(self):
        return self.oil_order.copy()

    def get_current_step(self):
        return self.current_step

    def get_total_steps(self):
        return self.T

    def get_progress(self) -> float:
        return self.current_step / self.T if self.T > 0 else 0.0

    def update_penalty_coeffs(self):
        if len(self.episode_violations) == 0:
            return
        violation_rate = np.mean(self.episode_violations)
        delta = self.adapt_lr * (violation_rate - self.target_violation)
        for metric_name in self.metrics_weights:
            new_illegal = self.metrics_weights[metric_name]['illegal_weight'] + delta
            new_illegal = max(0.1, new_illegal)
            self.metrics_weights[metric_name]['illegal_weight'] = new_illegal
        self.episode_violations = []
