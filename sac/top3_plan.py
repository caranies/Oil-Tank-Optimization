"""top3_plan.py - One plan produced with top-3 twin verification, then judged on the twin.

Why this exists
---------------
The cost study showed a twin-verified decision point needs 3 twin calls, not 34, because the surrogate's top-3
contains the twin's own best action in 97 of 100 states. This script turns that into an actual plan:

  1. search on the surrogate (GA, 192 rollouts, ~2.7 s each) -> an ordered shortlist of loading sequences
  2. for each shortlisted sequence, replay it with the twin in the loop: at every ballast decision the surrogate
     ranks all legal actions, the top 3 go to the twin, and the twin's ranking picks the action
  3. judge every stage end on the TWIN's metrics, not the surrogate's, and report how many of the 30 pass

The fills are what the actions determine, so both predictors see identical fills; the difference is only which
one is believed. Every stage-end verdict below therefore comes from the twin.

Usage
    python top3_plan.py --stage all --verify 2
    python top3_plan.py --stage plan --seqs best_sequences_topk.json --verify 3
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "config_ver1.yaml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from itertools import combinations
import yaml

import test_evaluate as te
from rl_env_hybrid import TankerLoadingEnv
from twin_client import DegenerateReply
from calcac001 import load_request, apply_request, plan_to_interface

METRICS = ["gm", "maxsfp", "maxbmp", "trim", "heel"]
IDX = {m: i for i, m in enumerate(METRICS)}


def bounds_of(env):
    lo = {m: float(getattr(env, f"{m}_min")) for m in METRICS}
    hi = {m: float(getattr(env, f"{m}_max")) for m in METRICS}
    return lo, hi


def score_row(vals, lo, hi):
    """Higher is better. Violating states score negative, by normalised overshoot.

    The same rule judges both the surrogate's shortlist and the twin's pick, so the comparison is like for like.
    """
    span = {m: max(hi[m] - lo[m], 1e-9) for m in METRICS}
    viol = 0.0
    for m in METRICS:
        v = float(vals[IDX[m]])
        if v < lo[m]:
            viol += (lo[m] - v) / span[m]
        elif v > hi[m]:
            viol += (v - hi[m]) / span[m]
    if viol > 0.0:
        return -viol
    return min(min((float(vals[IDX[m]]) - lo[m]) / span[m], (hi[m] - float(vals[IDX[m]])) / span[m])
               for m in METRICS)


# how many surrogate-ranked actions a single repair step may put to the twin before settling for the least bad
REPAIR_TRY = 4  # no longer used by repair mode; kept for the log format
MAX_STAGE_ACTIONS = 16
# Raised from 8: near a limit only the 0.01 quantum is admitted (~0.19 maxsfp per step), so a 1-2 unit
# disagreement needs more steps than the old cap allowed. A repair that stops improving is caught by the
# stall watchdog instead, which is the real signal that the stage cannot be fixed.
STALL_LIMIT = 6
STALL_EPS = 1e-3


def near_limit(vals, lo, hi, frac=0.95):
    """True when any quantity is inside the outer (1 - frac) share of its allowed band.

    This is the escalation trigger: a stage that is still comfortable stays on the cheap one-call-per-decision path,
    while a stage within 5% of any limit is handed to the twin before it can drift out.
    """
    if isinstance(vals, dict):
        vals = np.array([vals[m] for m in METRICS], dtype=np.float32)
    if isinstance(lo, dict):
        lo = np.array([lo[m] for m in METRICS], dtype=np.float32)
        hi = np.array([hi[m] for m in METRICS], dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float32)
    if np.isnan(vals).any():
        return True
    span = np.maximum(hi - lo, 1e-9)
    ratio = (np.asarray(vals, dtype=np.float32) - lo) / span
    return bool(np.max(ratio) > frac or np.min(ratio) < 1.0 - frac)


def band_excess(env, action):
    """How far outside the preferred ballast band this move leaves the tank it moves, in fill units.

    A tank at 0.0 or 1.0 has no room to act in one of the two directions, which is what makes a later stage
    unrepairable. This is a soft cost: safety still ranks first in pick_key.
    """
    band = getattr(env, 'ballast_band', None)
    if not band:
        return 0.0
    lo_b, hi_b = float(band[0]), float(band[1])
    fill = fills_after(env, action)[len(env.oil_fill):]
    v = float(fill[tank_of(env, action)])
    return max(lo_b - v, v - hi_b, 0.0)


def pick_key(vals, lo, hi, cur=None, margin_bonus=0.0, band_pen=0.0, band_coef=0.0):
    """Rank one candidate action. Larger is better.

    Lexicographic, because a single scalar cannot express the intent: first how many quantities are still out of limits,
    then how far out in total, then how much damage this action does to the quantities that are currently inside, and
    only then how much room it keeps. The old rule summed the overshoot, so fixing the flagged quantity while opening a
    second violation could beat a smaller, cleaner correction.
    """
    span = {m: max(hi[m] - lo[m], 1e-9) for m in METRICS}
    n_out, over = 0, 0.0
    room = 1e9
    for m in METRICS:
        v = float(vals[IDX[m]])
        over_m = max((lo[m] - v) / span[m], (v - hi[m]) / span[m], 0.0)
        if over_m > 0.0:
            n_out += 1
            over += over_m
        room = min(room, min((v - lo[m]) / span[m], (hi[m] - v) / span[m]))
    # damage to whatever is currently inside; a quantity already out of limits cannot be "damaged" further
    hurt = 0.0
    if cur is not None:
        for m in METRICS:
            inside_now = lo[m] <= float(cur[IDX[m]]) <= hi[m]
            if inside_now:
                drop = (float(cur[IDX[m]]) - float(vals[IDX[m]])) / span[m] if float(vals[IDX[m]]) < lo[m] \
                    else (float(vals[IDX[m]]) - float(cur[IDX[m]])) / span[m]
                hurt = max(hurt, max(drop, 0.0))
    # headroom as an explicit bonus instead of a mere tiebreak: `room` is already the smallest normalised
    # distance to any limit, so a positive weight prefers candidates that keep breathing space for the next load.
    tail = -hurt + float(margin_bonus) * room - float(band_coef) * float(band_pen)
    return (-n_out, -over, tail, room)


def fills_after(env, action):
    """Duplicate of the env's own decode, so the twin scores exactly the state the action would produce."""
    level = action % env.num_levels
    direction = (action // env.num_levels) % 2
    tank = action // (2 * env.num_levels)
    fill = env.ballast_fill.copy()
    fill[tank] = np.clip(fill[tank] + env.quantum_levels[level] * (1 if direction == 0 else -1), 0.0, 1.0)
    return np.concatenate([env.oil_fill, fill])


def apply_two(env, a1, a2):
    """Fill vector after two moves, the second applied on top of the first.

    Needed because a stage with two quantities out of limits cannot be repaired one tank at a time: heel and trim are
    driven by different tanks, so a single move trades one against the other.
    """
    f = fills_after(env, a1)
    n_oil = len(env.oil_fill)
    level = a2 % env.num_levels
    direction = (a2 // env.num_levels) % 2
    tank = a2 // (2 * env.num_levels)
    fill = f[n_oil:].copy()
    fill[tank] = np.clip(fill[tank] + env.quantum_levels[level] * (1 if direction == 0 else -1), 0.0, 1.0)
    return np.concatenate([f[:n_oil], fill])


def tank_of(env, action):
    return int(action) // (2 * int(env.num_levels))


class TwinRefused(RuntimeError):
    """The twin declined every candidate for this state.

    Not a safety verdict: it means the state is in the vendor solver's refusal region, so the repair loop has no
    signal to act on. Measured consequence of pushing on blind: heel -4.92 against a +-2.0 limit at stage 29 of
    seed 31. Abandoning the sequence and trying the next candidate is cheaper and safer than guessing.
    """


class TwinCache:
    """One twin call per distinct fill vector. The vendor charges per call and caches nothing useful.

    A timeout is retried after a clean exe restart: the process wedges when a client stops waiting, so a two-hour
    unattended run has to heal itself rather than lose the trajectory.
    """

    def __init__(self, client, lo, hi, restart_fn=None, trace=None):
        self.client = client
        self.lo = lo
        self.hi = hi
        self.cache = {}
        self.calls = 0
        self.retries = 0
        self.degenerate = 0
        self.restart_fn = restart_fn
        # One jsonl line per query: everything needed to replay a suspicious stage afterwards.
        self.trace = trace

    @staticmethod
    def key(x):
        return tuple(np.round(np.asarray(x, dtype=np.float64), 6).tolist())

    def _log(self, x, y, hit):
        if self.trace is None:
            return
        self.trace.write(json.dumps({
            "n": self.calls, "hit": bool(hit),
            "x": [round(float(v), 6) for v in np.asarray(x, dtype=np.float64)],
            "y": [None if np.isnan(v) else round(float(v), 6) for v in np.asarray(y, dtype=np.float64)],
        }) + "\n")
        self.trace.flush()

    def get(self, x):
        k = self.key(x)
        hit = self.cache.get(k)
        if hit is not None:
            self._log(x, hit, True)
            return hit
        for attempt in range(3):
            try:
                v = self.client.predict(np.asarray([x], dtype=np.float32))[0]
                break
            except DegenerateReply as exc:
                # No answer for this loading condition. Remember it as NaN so the stage is reported as indeterminate
                # instead of being counted as a violation, and do not spend a restart on it.
                self.degenerate += 1
                print(f"      twin has no answer for this state ({exc}); marked indeterminate", flush=True)
                v = np.full(len(METRICS), np.nan, dtype=np.float32)
                break
            except (TimeoutError, OSError) as exc:
                self.retries += 1
                print(f"      twin timeout ({type(exc).__name__}) on attempt {attempt + 1}; "
                      f"restarting the exe", flush=True)
                if self.restart_fn is None:
                    raise
                self.restart_fn()
        else:
            raise RuntimeError("twin did not answer after three restarts")
        self.calls += 1
        self.cache[k] = v
        self._log(x, v, False)
        return v

    def get_many(self, xs):
        return [self.get(x) for x in xs]


def rollout_with_twin(env, seq, cache, log=print, tag="", max_steps=20000, max_repair=40,
                      stage_cap=None, stall_limit=None, stall_eps=None,
                      stage_verify=False, escalate_tanks=False, tank_cap=4, escalate_margin=0.05,
    pair_repair=False, pair_top=4, forbid_new_violation=True, new_tank_gain=0.15, margin_bonus=0.0, band_penalty=0.0, skip_on_refusal=False,
                      hard_feasible=False, reserve_until=0, close_margin=0.0, topup_max=4):
    """Drive one sequence with the twin choosing among the surrogate's top 3.

    Returns (actions, stage_ends, stats). stage_ends is a list of (stage_index, twin_metrics, surrogate_metrics).
    """
    env.reset(seq)
    lo, hi = bounds_of(env)
    actions = []
    stage_ends = []
    n_decisions = 0
    # the twin's reading of whatever state the last action produced, i.e. the state being decided from now
    prev_twin = None
    n_deadlock = 0
    n_guarded = 0
    n_allviol = 0
    n_hopeless = 0
    n_reserved = 0
    n_topup = 0
    topup_mode = False
    n_repair = 0
    n_degenerate = 0
    _stall_limit = STALL_LIMIT if stall_limit is None else int(stall_limit)
    _stall_eps = STALL_EPS if stall_eps is None else float(stall_eps)
    n_stall = 0
    _best_over = float('inf')
    # tanks touched in the CURRENT stage; kept locally because env.used_tanks is cleared by the load step
    # before the stage end can be recorded (which made every saved tanks_used read 0)
    stage_tanks = set()
    n_forbidden = 0
    n_fallthrough = 0
    n_budget_blocked = 0
    n_tank_gated = 0
    n_stage_actions = 0
    done = False
    steps = 0
    t0 = time.perf_counter()

    terminal_done = False
    while not done and steps < max_steps:
        steps += 1
        # The environment resets its own tank allowance when IT closes a stage (on the surrogate's settle), but this
        # loop may then cancel that settle and keep repairing the same stage. Without this, every cancelled settle
        # handed out a fresh allowance and one recorded stage could touch five tanks under tank_limit=4 (measured:
        # seed 43, stage 30). stage_tanks spans the whole recorded window, so it is the honest budget holder.
        if env.phase == 0 and len(stage_tanks) > len(getattr(env, "used_tanks", set()) or set()):
            env.used_tanks = set(stage_tanks)
        if env.phase != 0 and len(stage_ends) >= len(seq):
            # The sequence is spent. The state in hand is what the LAST load produced, after its adjustments:
            # a real stage end, and the only one where the ship is fully loaded. Judge it, or the plan is
            # certified on every state except the heaviest one.
            if not terminal_done:
                terminal_done = True
                twin_here = cache.get(np.concatenate([env.oil_fill, env.ballast_fill]))
                sur_here = np.array([env._metric_value(m) for m in METRICS], dtype=np.float32)
                degenerate = bool(np.isnan(twin_here).any())
                ok = (not degenerate) and score_row(twin_here, lo, hi) >= 0.0
                n_repair = 0
                stage_tanks = set(env.used_tanks)
                stage_ends.append({
                    "stage": len(stage_ends),
                    "twin": {m: (None if np.isnan(twin_here[IDX[m]]) else float(twin_here[IDX[m]]))
                             for m in METRICS},
                    "surrogate": {m: float(sur_here[IDX[m]]) for m in METRICS},
                    "twin_ok": None if degenerate else bool(ok),
                    "degenerate": degenerate,
                    "sur_ok": bool(score_row(sur_here, lo, hi) >= 0.0),
                    "repaired": False,
                    "repair_actions": 0,
                    "tanks_used": len(stage_tanks),
                    "terminal": True,
                    "vector": [round(float(v), 6) for v in
                               np.concatenate([env.oil_fill, env.ballast_fill])],
                })
                log(f"    {tag} stage {len(stage_ends):2d}  "
                    f"twin {'NO ANSWER' if degenerate else ('PASS' if ok else 'FAIL')}  "
                    f"surrogate {'PASS' if stage_ends[-1]['sur_ok'] else 'FAIL'}  "
                    f"terminal, after the last load  twin calls {cache.calls}")
            _, _, done, _ = env.step(0)
            continue

        if env.phase != 0 and env.current_step == 0 and not stage_ends:
            # Nothing has been loaded yet, so this is the initial state, not a stage end. Take the first load
            # instead; every later settling state is judged below.
            _, _, done, _ = env.step(0)
            continue

        if env.phase != 0:
            # The environment has declared the stage settled - on the SURROGATE's verdict, which is the rule the plan
            # would actually ship with. Verify that state on the twin before the cargo goes in. If the twin disagrees,
            # the stage would have shipped a violation, so cancel the settle and keep adjusting until the twin passes.
            twin_here = cache.get(np.concatenate([env.oil_fill, env.ballast_fill]))
            sur_here = np.array([env._metric_value(m) for m in METRICS], dtype=np.float32)
            degenerate = bool(np.isnan(twin_here).any())
            ok = (not degenerate) and score_row(twin_here, lo, hi) >= 0.0
            # A degenerate reply (gm<0 with maxbmp==0) is the twin refusing to answer this loading condition, not a
            # verdict. Keep moving ballast to change the payload, because the refusal is deterministic in the payload.
            # A stage that is safe but sits within `close_margin` of a limit is the failure mode measured on order h2:
            # the plan passes every stage yet carries almost no headroom, so the next cargo load tips it over and no
            # amount of repair can pull 17 units back. Refuse to close such a stage; spend a few more ballast moves
            # first, which is the only way to BUY margin, because the stopping rule - not the objective - decides it.
            if ok and close_margin > 0 and n_repair == 0 and n_topup < topup_max:
                _hi_v = np.array([hi[m] for m in METRICS], dtype=np.float64)
                _lo_v = np.array([lo[m] for m in METRICS], dtype=np.float64)
                _span = np.maximum(_hi_v - _lo_v, 1e-9)
                _worst = float((np.minimum(twin_here - _lo_v, _hi_v - twin_here) / _span).min())
                if _worst < close_margin:
                    n_topup += 1
                    log(f"    {tag} stage {len(stage_ends) + 1}  margin {_worst:.4f} < {close_margin:.2f}, "
                        f"topping up ({n_topup}/{topup_max})")
                    env.phase = 0
                    topup_mode = True
                    continue
            if ok or n_repair >= max_repair or n_stall >= _stall_limit:
                stage_ends.append({
                    "stage": len(stage_ends),
                    "twin": {m: (None if np.isnan(twin_here[IDX[m]]) else float(twin_here[IDX[m]]))
                             for m in METRICS},
                    "surrogate": {m: float(sur_here[IDX[m]]) for m in METRICS},
                    "twin_ok": None if degenerate else bool(ok),
                    "degenerate": degenerate,
                    "sur_ok": bool(score_row(sur_here, lo, hi) >= 0.0),
                    "repaired": bool(n_repair),
                    "repair_actions": int(n_repair),
                    "tanks_used": len(stage_tanks),
                    # The exact 23-wide state this stage was judged on. Without it a twin/surrogate mismatch
                    # cannot be reproduced, and it is the only way to tell a wrong reading from a wrong state.
                    "vector": [round(float(v), 6) for v in
                               np.concatenate([env.oil_fill, env.ballast_fill])],
                })
                log(f"    {tag} stage {len(stage_ends):2d}  "
                    f"twin {'NO ANSWER' if degenerate else ('PASS' if ok else 'FAIL')}  "
                    f"surrogate {'PASS' if stage_ends[-1]['sur_ok'] else 'FAIL'}  "
                    f"repair {n_repair:2d}  twin calls {cache.calls}")
                if degenerate:
                    # No verdict for this stage means the candidate can never be certified, so stop here rather than
                    # spending the remaining stages on it; the caller moves on to the next candidate.
                    raise TwinRefused(f"stage {len(stage_ends)} has no twin verdict")
                _, _, done, _ = env.step(0)
                stage_tanks = set()
                n_repair = 0
                n_stage_actions = 0
                n_topup = 0
                continue
            # Progress watchdog: overshoot is what a repair has to reduce, so a repair that does not reduce it
            # over several actions is treated as stuck and the stage is closed rather than spending the budget.
            _over_now = 0.0
            for _i, _m in enumerate(METRICS):
                _sp = max(float(hi[_m]) - float(lo[_m]), 1e-9)
                _v = float(twin_here[_i])
                if np.isnan(_v):
                    continue
                _over_now += (max(_v - float(hi[_m]), 0.0) + max(float(lo[_m]) - _v, 0.0)) / _sp
            if _over_now < _best_over - _stall_eps:
                _best_over = _over_now
                n_stall = 0
            else:
                n_stall += 1
            n_repair += 1
            env.phase = 0                      # cancel the settle and keep moving ballast
            continue

        mask = env.get_action_mask()
        acts, preds = env._candidate_predictions(mask)
        if len(acts) == 0:
            n_deadlock += 1
            env.phase = 1
            continue
        if n_stage_actions >= (MAX_STAGE_ACTIONS if stage_cap is None else int(stage_cap)):
            # Guard against a stage that keeps taking one-percent steps and never settles. Close it on the surrogate's
            # terms so the run moves on; the stage-end check below will then repair it with the twin's help.
            log(f"    {tag} stage cap {(MAX_STAGE_ACTIONS if stage_cap is None else int(stage_cap))},"
                f" closing on the surrogate")
            n_stage_actions = 0
            env.phase = 1
            continue

        if topup_mode:
            # Buying margin is a different objective from making the stage safe, so it needs a different action
            # choice: the guidance rule only knows how to remove violations, and on a stage that has none it moves
            # the margin by ~0.0002 per step. Pick the action whose PREDICTED state has the widest smallest margin.
            _lo_v = np.array([lo[m] for m in METRICS], dtype=np.float64)
            _hi_v = np.array([hi[m] for m in METRICS], dtype=np.float64)
            _span_v = np.maximum(_hi_v - _lo_v, 1e-9)
            _margin = lambda i: float((np.minimum(np.asarray(preds[i], np.float64) - _lo_v,
                                                  _hi_v - np.asarray(preds[i], np.float64)) / _span_v).min())
            a = int(acts[max(range(len(acts)), key=_margin)])
            topup_mode = False
            _, _, done, info = env.step(a)
            stage_tanks.add(tank_of(env, a))
            actions.append(a)
            n_decisions += 1
            n_stage_actions += 1
            continue

        # The surrogate ranks every legal action; only its top 3 are shown to the twin.
        g = env.get_first_tank_guidance(mask)
        if isinstance(g, dict):
            gscores = dict(g.get("scores", {}))
            gval = lambda a: float(gscores.get(int(a), 0.0))
        else:
            garr = np.asarray(g, dtype=np.float64).ravel()
            gval = lambda a: float(garr[int(a)]) if int(a) < len(garr) else 0.0
        order = sorted(range(len(acts)), key=lambda i: -gval(acts[i]))
        if hard_feasible:
            # Hard feasibility guard. The action mask only enforces tank bookkeeping, so nothing stops a single step
            # from pushing maxsfp from 88 to 99 - the guidance score is a soft linear trade and the strong
            # -20*worst-worsening term only switches on once a quantity is ALREADY out of limits. This filter drops
            # every action the surrogate itself predicts will cross a limit, so the controller can never take one.
            # It costs no twin call; when every candidate crosses, only the least-overshooting ones survive.
            _lo = np.array([lo[m] for m in METRICS], dtype=np.float64)
            _hi = np.array([hi[m] for m in METRICS], dtype=np.float64)
            _cur = np.array([env._metric_value(m) for m in METRICS], dtype=np.float64)
            _over_ref = float(np.maximum.reduce(
                [_lo - _cur, _cur - _hi, np.zeros_like(_cur)]).sum())

            def _over(i):
                v = np.asarray(preds[i], dtype=np.float64)
                return float(np.maximum.reduce([_lo - v, v - _hi, np.zeros_like(v)]).sum())

            ok = [i for i in order if _over(i) <= 1e-9]
            if ok:
                order = ok
                n_guarded += 1
            else:
                # Nothing fits. This is normal: the cargo load itself pushes attitude out of limits and one
                # ballast move often cannot bring it back. Do NOT re-rank here - the surrogate's own guidance is
                # still the best ordering available, and overriding it made the run both longer and less safe.
                # The only additional rule is negative: drop actions that make the worst violation materially
                # worse than it already is, which is exactly the "one step jumps maxsfp from 88 to 99" case.
                cur_now = np.array([env._metric_value(m) for m in METRICS], dtype=np.float64)
                span = np.maximum(_hi - _lo, 1e-9)
                base_worst = float((np.maximum.reduce(
                    [_lo - cur_now, cur_now - _hi, np.zeros_like(cur_now)]) / span).max())

                def _worst(i):
                    v = np.asarray(preds[i], dtype=np.float64)
                    return float((np.maximum.reduce(
                        [_lo - v, v - _hi, np.zeros_like(v)]) / span).max())

                no_worse = [i for i in order if _worst(i) <= base_worst + 0.02]
                if no_worse:
                    order = no_worse
                    n_hopeless += 1
        if reserve_until and len(getattr(env, "_stage_ends", [])) < reserve_until:
            # Keep one tank in reserve through the early stages. Measured failure mode on order h2: by stage 17 all
            # four tanks were committed and maxsfp sat at 89.5, so the next cargo load had no unspent tank to answer
            # with and ran to 107. Refusing to open the LAST tank before `reserve_until` leaves that answer available.
            # Only new tanks are withheld - moving an already-used tank is always allowed.
            _used = set(getattr(env, "used_tanks", set()) or ())
            _budget = int(getattr(env, "tank_limit", 99))
            if _budget - len(_used) <= 1:
                _keep = [i for i in order if (int(acts[i]) // 6) in _used]
                if _keep:
                    order = _keep
                    n_reserved += 1

        if stage_verify and n_repair == 0:
            # The deployable controller decides on the surrogate alone; the twin is only consulted at stage ends and
            # when it rejects one. That costs ~5 calls per stage instead of 4 per action, i.e. minutes instead of an
            # hour, and it certifies the plan a plant would actually run rather than a plan the twin helped steer.
            a = int(acts[order[0]])
            _, _, done, info = env.step(a)
            stage_tanks.add(tank_of(env, a))
            actions.append(a)
            n_decisions += 1
            n_stage_actions += 1
            continue

        if n_repair > 0 and escalate_tanks and env.tank_limit < tank_cap:
            # The three-tank budget has already failed this stage, so spend the fallback now: one extra tank, once.
            env.tank_limit += 1
            log(f"      tank budget raised to {env.tank_limit} (stage was rejected)")

        if n_repair > 0 or (prev_twin is not None
                             and near_limit(prev_twin, lo, hi, frac=1.0 - escalate_margin)):
            # Repair mode: the twin has already rejected this stage once, so the surrogate's own favourite is not
            # trusted. Rank the candidates in the TWIN's frame first - the surrogate's predicted change for each
            # action, added to the twin's current reading - so the order answers "which move fixes what the twin is
            # actually complaining about". Then walk down that order and stop at the first state the twin calls clean.
            cur_now = np.array([env._metric_value(m) for m in METRICS], dtype=np.float32)
            base = prev_twin if (prev_twin is not None and not np.isnan(prev_twin).any()) else cur_now
            deltas = [np.asarray(preds[i], dtype=np.float32) - cur_now for i in order]
            rank = sorted(range(len(order)),
                          key=lambda j: pick_key(base + deltas[j], lo, hi, base, margin_bonus,
                                                 band_excess(env, acts[order[j]]), band_penalty),
                          reverse=True)
            if forbid_new_violation:
                # 硬性禁止"把原本合规的量顶出界"。之前只是用 hurt 项扣分，所以"修好 maxsfp、把 trim 从 1.99 顶到 2.01"
                # 这种交换仍然可能胜出——stage 24 十轮修复就是在做这个交换。若一个都不剩，恢复全序（顺延），
                # 只记录一次，避免规则把阶段直接卡死。
                def _adds_violation(j):
                    vals = base + deltas[j]
                    for m in METRICS:
                        if not (lo[m] <= float(base[IDX[m]]) <= hi[m]):
                            continue
                        v = float(vals[IDX[m]])
                        if v < lo[m] or v > hi[m]:
                            return True
                    return False

                _keep = [j for j in rank if not _adds_violation(j)]
                if _keep:
                    rank = _keep
                    n_forbidden += 1
                else:
                    n_fallthrough += 1
            # The per-stage tank allowance is the scarcest resource in a repair: opening a tank costs one of the
            # four slots, and a slot spent on a move worth 0.002 is a slot the decisive move cannot use.
            def _over_ratio(vals):
                tot = 0.0
                for m in METRICS:
                    w = max(1e-9, hi[m] - lo[m])
                    v = float(vals[IDX[m]])
                    tot += max(0.0, lo[m] - v) / w + max(0.0, v - hi[m]) / w
                return tot

            if new_tank_gain is not None:
                used_now = [int(t) for t in getattr(env, "used_tanks", [])]
                budget_left_now = max(0, int(getattr(env, "tank_limit", 99)) - len(used_now))
                base_over = _over_ratio(base)
                if base_over <= 1e-9:
                    pass  # already legal: nothing to repair, so no reason to ration slots
                elif budget_left_now <= 0:
                    _on_used = [j for j in rank if tank_of(env, acts[order[j]]) in used_now]
                    if _on_used:
                        rank = _on_used
                        n_budget_blocked += 1
                else:
                    # what the open tanks can buy, so a new slot is judged against the real alternative
                    _best_open = 0.0
                    _has_open = False
                    for j in rank:
                        if tank_of(env, acts[order[j]]) in used_now:
                            _has_open = True
                            _best_open = max(_best_open, base_over - _over_ratio(base + deltas[j]))
                    _kept = []
                    for j in rank:
                        if tank_of(env, acts[order[j]]) in used_now:
                            _kept.append(j)
                            continue
                        gain = base_over - _over_ratio(base + deltas[j])
                        beats_open = (not _has_open) or gain > _best_open + 1e-12
                        if beats_open and gain >= float(new_tank_gain) * base_over:
                            _kept.append(j)
                    if _kept and len(_kept) < len(rank):
                        n_tank_gated += 1
                    if _kept:
                        rank = _kept

            # Every remaining decision of a rejected stage is chosen by the twin among the three most promising
            # actions, not by a single walk of REPAIR_TRY fixed candidates: one shot was being spent and the stage
            # then closed by the cap on the surrogate's verdict, which is exactly how stages 18/24/27 failed.
            if getattr(env, "_relaxed_steps", 0) > 0:
                # 放宽量程后必须分层短路。代理是按"预测修正量"排序的，一放宽它就把 0.10 的大动作排到前三，
                # 细动作全被挤掉，孪生只能在三个粗动作里挑，于是过冲：实测 key 从 (-1,-0.012) 变成 (-2,-0.068)。
                # 每个量程各取一个，保证孪生手里始终有 0.01 的细动作可以选。
                per_level = {}
                for j in rank:
                    lv = int(acts[order[j]]) % int(env.num_levels)
                    per_level.setdefault(lv, []).append(order[j])
                short_idx = [per_level[lv][0] for lv in sorted(per_level)][:3]
            else:
                short_idx = [order[j] for j in rank[:3]]

            pair_moves = None
            if pair_repair:
                # Two quantities out of limits at once: one tank cannot fix both, so offer the twin joint moves.
                span_ = {m: max(hi[m] - lo[m], 1e-9) for m in METRICS}
                n_out = sum(1 for m in METRICS
                            if not (lo[m] <= float(base[IDX[m]]) <= hi[m]))
                used = set(getattr(env, "used_tanks", set()) or ())
                budget_left = int(getattr(env, "tank_limit", 99)) - len(used)
                # 只要求"两个量同时超标"，不要求还剩两个新舱：动已经用过的舱不花额外额度，
                # 而 stage 30 恰恰是四个舱都用完的时候，之前的 budget_left >= 2 让分支在最需要的阶段从未触发。
                if n_out >= 2:
                    pool = [order[j] for j in rank[:pair_top]]
                    cands = [(int(acts[i]),) for i in short_idx]
                    for i, j in combinations(pool, 2):
                        a1, a2 = int(acts[i]), int(acts[j])
                        t1, t2 = tank_of(env, a1), tank_of(env, a2)
                        if t1 == t2:
                            continue
                        need = len({t1, t2} - used)
                        if need > budget_left:
                            continue
                        cands.append((a1, a2))
                    vecs = [fills_after(env, c[0]) if len(c) == 1 else apply_two(env, c[0], c[1])
                            for c in cands]
                    vals = cache.get_many(vecs)
                    keys = [(-999,) if np.isnan(v).any() else pick_key(v, lo, hi, base) for v in vals]
                    if max(keys)[0] != -999:
                        _bi = max(range(len(keys)), key=lambda j: keys[j])
                        chosen = cands[_bi]
                        prev_twin = vals[_bi]
                        if len(chosen) == 2:
                            pair_moves = list(chosen)
                            log(f"      repair pair key {keys[_bi][:2]}  tanks "
                                f"{tank_of(env, chosen[0])}+{tank_of(env, chosen[1])}")
                        else:
                            a = chosen[0]
                            log(f"      repair pair-scan key {keys[_bi][:2]}  single action")
                    else:
                        pair_moves = None
            if pair_moves is not None:
                for _a in pair_moves:
                    _, _, done, info = env.step(_a)
                    stage_tanks.add(tank_of(env, _a))
                    actions.append(_a)
                    n_decisions += 1
                    n_stage_actions += 1
                    n_repair += 1
                continue

            twin_vals = cache.get_many([fills_after(env, int(acts[i])) for i in short_idx])
            _keys = [(-999,) if np.isnan(v).any() else pick_key(v, lo, hi, base) for v in twin_vals]
            if max(_keys)[0] == -999:
                # Every candidate is in the twin's refusal region, so there is no verdict to act on. Taking one anyway
                # walks the stage further into that region and the loop never closes (measured at margin 0.30: y1
                # stalled in stage 1 forever). Fall back to the surrogate's own favourite and keep moving.
                n_degenerate += 1
                # Pull the trigger back so the next decisions stop steering into the refusal region; floors at 0.10,
                # the widest setting that never produced a refusal in any measured run.
                if escalate_margin > 0.10:
                    escalate_margin = max(0.10, round(escalate_margin - 0.05, 2))
                a = int(acts[order[0]])
                # No verdict exists, so there is no new base reading: keeping the previous step's winner here made
                # every later step rank against a state that was never visited (and crashed on the first one).
                _bi = None
                log(f"      twin refused all {len(_keys)} candidates; following the surrogate for this step, "
                    f"trigger now {escalate_margin:.2f} ({n_degenerate} so far)")
                if skip_on_refusal:
                    raise TwinRefused(f"no twin verdict for any of {len(_keys)} candidates "
                                      f"(stage had {n_repair} repair attempts)")
            else:
                _bi = max(range(len(_keys)), key=lambda j: _keys[j])
                a = int(acts[short_idx[_bi]])
            if _bi is None:
                log(f"      repair step {n_repair}: no twin verdict, action {a}")
            else:
                prev_twin = twin_vals[_bi]
                log(f"      repair top3 key {_keys[_bi][:2]}  stage action {n_repair}")
        else:
            short = [order[i] for i in range(min(3, len(order)))]

            twin_vals = cache.get_many([fills_after(env, int(acts[i])) for i in short])
            _keys = [score_row(v, lo, hi) for v in twin_vals]
            # pick_key returns a tuple, so np.argmax would flatten the list and hand back an index into the flattened
            # array, i.e. past the end of `short`. Compare the tuples with max() instead.
            _bi = max(range(len(_keys)), key=lambda j: _keys[j])
            best = short[_bi]
            a = int(acts[best])
            prev_twin = twin_vals[_bi]

        _, _, done, info = env.step(a)
        stage_tanks.add(tank_of(env, a))
        actions.append(a)
        n_decisions += 1
        n_stage_actions += 1

    stats = {
        "decisions": n_decisions,
        "deadlocks": n_deadlock,
        "guarded_steps": n_guarded,
        "all_infeasible_steps": n_allviol,
        "hopeless_steps": n_hopeless,
        "forbidden_steps": n_forbidden,
        "forbid_fallthrough": n_fallthrough,
        "budget_blocked": n_budget_blocked,
        "tank_gated": n_tank_gated,
        "stage_ends": len(stage_ends),
        "repaired_stages": sum(1 for e in stage_ends if e.get("repaired")),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return actions, stage_ends, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="ga", help="'ga' to search, or a json file of sequences")
    ap.add_argument("--verify", type=int, default=2, help="how many shortlisted sequences to twin-verify")
    ap.add_argument("--restart-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8, help="parallel workers for the GA search")
    ap.add_argument("--out", default="work/new_interface/out/top3_plan.json")
    ap.add_argument("--max-steps", type=int, default=20000, help="smoke-test cap on env steps")
    ap.add_argument("--mock-twin", action="store_true",
                    help="answer from the fitted surrogate instead of the twin, to check the plumbing for free")
    ap.add_argument("--stage-cap", type=int, default=None,
                    help="actions allowed inside one stage before it is force-closed (default 16)")
    ap.add_argument("--stall-limit", type=int, default=None,
                    help="close the stage FAIL after this many repair actions without progress (default 6)")
    ap.add_argument("--stall-eps", type=float, default=None,
                    help="improvement in summed normalised overshoot counted as progress (default 1e-3)")
    ap.add_argument("--max-repair", type=int, default=8,
                    help="how many extra actions to try after the twin rejects a stage end; a stage that is blocked by "
                         "the tank allowance cannot be repaired at all, so a large cap only burns calls")
    ap.add_argument("--tank-limit", type=int, default=None,
                    help="override rl.tank_limit: how many distinct tanks one stage may touch")
    ap.add_argument("--escalate-tanks", action="store_true",
                    help="start every stage on --tank-limit and add one extra tank only after the twin rejects that "
                         "stage; the extra allowance is a fallback, not a standing option")
    ap.add_argument("--escalate-margin", type=float, default=0.20,
                    help="how close to a limit (share of the band) triggers the twin takeover; 0.20 = outer 20%%, "
                         "larger values intervene earlier and cost more calls")
    ap.add_argument("--tank-cap", type=int, default=4,
                    help="ceiling for --escalate-tanks; 4 means at most one extra tank beyond the base budget")
    ap.add_argument("--pair-repair", action="store_true",
                    help="when two quantities are out of limits, let the twin choose a PAIR of tank moves that are "
                         "evaluated jointly; without this each decision fixes one quantity and undoes the other")
    ap.add_argument("--pair-top", type=int, default=4, help="how many single candidates feed the pairing")
    ap.add_argument("--margin-bonus", type=float, default=0.0,
                    help="weight of the headroom term in the repair ranking (0 = old behaviour)")
    ap.add_argument("--band-guidance", type=float, default=0.0,
                    help="weight of the 0.1-0.9 band inside the ENVIRONMENT guidance score (0=off)")
    ap.add_argument("--band-penalty", type=float, default=2.0,
                    help="cost per fill unit a move leaves its tank outside rl.ballast_band; 0 disables")
    ap.add_argument("--follow-on-refusal", dest="skip_on_refusal", action="store_false",
                    help="keep the old behaviour: walk on blind when the twin refuses every candidate")
    ap.set_defaults(skip_on_refusal=False)  # a refusal at a DECISION step only blinds the chooser; walking on still yields a judged stage end
    ap.add_argument("--new-tank-gain", type=float, default=0.15,
                    help="share of the remaining gap a new tank must buy, or it is not opened")
    ap.add_argument("--allow-new-violation", action="store_true",
                    help="let a repair action push an already-legal quantity out of limits; by default such actions are "
                         "forbidden, and if none remains the order falls through unchanged")
    ap.add_argument("--mode", choices=["top3", "stage"], default="stage",                    help="top3: the twin picks among the surrogate's top 3 at every decision (slow, ~4 calls/action); "
                         "stage: the surrogate acts alone and the twin verifies each stage end (fast, ~5 calls/stage)")
    ap.add_argument("--heel-limit", type=float, default=None,
                    help="the heel limit the SEARCH ran with; replaying a margin plan under the default limit "
                         "closes stages at different moments and walks a different trajectory")
    ap.add_argument("--maxsfp-limit", type=float, default=None)
    ap.add_argument("--trace", default=None,
                    help="写一个 jsonl：每次孪生查询的 23 维向量、返回值和是否命中缓存，用于事后重放某个阶段")
    ap.add_argument("--dump", default=None, help="append every request body here before sending; the last line then names a body the solver never answered")
    ap.add_argument("--action-mode", choices=["guidance", "hybrid"], default="guidance",
                    help="guidance: the rule alone acts (what the GA search uses); hybrid: rule blended with the policy "
                         "weight, which changes every action and therefore the whole trajectory")
    ap.add_argument("--models", default=None,
                    help="代理模型目录（默认取 config 的 model_paths.surrogate）")
    ap.add_argument("--surrogate", choices=["finetuned", "base"], default="finetuned",
                    help="which fitted copy scores the actions; the GA used the finetuned one, so verifying a GA plan "
                         "with the base copy compares two different trajectories")
    ap.add_argument("--heel-model", default=None,
                    help="path to a heel-only model bundle; when given, heel is scored by that model and the other "
                         "four quantities keep using the multitask copy")
    ap.add_argument("--unified-policy", dest="unified_policy", action="store_true", default=True,
                    help="apply the safety filter inside guidance, so the GA scores exactly the policy the "
                         "verifier runs (default)")
    ap.add_argument("--legacy-policy", dest="unified_policy", action="store_false",
                    help="keep the old split: guidance for the GA, guidance plus verifier-side filters for "
                         "the twin run")
    ap.add_argument("--hard-feasible", action="store_true",
                    help="决策时剔除代理自己都预测会越限的动作（硬可行性过滤）")
    ap.add_argument("--close-margin", type=float, default=0.0,
                    help="阶段安全但余量低于该比例时先补余量再收尾；0 表示关闭")
    ap.add_argument("--topup-max", type=int, default=4,
                    help="每个阶段最多补几个动作")
    ap.add_argument("--reserve-until", type=int, default=0,
                    help="在这个阶段之前绝不开最后一个舱；0 表示不启用")
    ap.add_argument("--small-dir", default=None,
                    help="把整张代理换成五个单任务小模型，目录下有 w_<metric>_<tag>.pt")
    ap.add_argument("--small-tag", default="b3s0", help="小模型文件名后缀，默认 b3s0")
    ap.add_argument("--override", action="append", default=[], metavar="METRIC=PATH",
                    help="replace one metric's prediction with a single-task model, repeatable, "
                         "e.g. --override maxsfp=work/new_interface/out/maxsfp_only_ens.pt")
    ap.add_argument("--all", action="store_true",
                    help="keep verifying after a fully passing candidate, so several plans can be compared")
    ap.add_argument("--ga-seed", type=int, default=None,
                    help="seed for the GA when --seqs ga; a different seed is an independent draw, which is what a "
                         "yield test needs (the same seed reproduces the same order)")
    ap.add_argument("--fine-quantum", type=float, default=None,
                    help="append this quantum to the grid and use it in the critical state")
    ap.add_argument("--relax-full", type=int, default=None,
                    help="stop forcing the finest quantum once this many cargo tanks are full")
    ap.add_argument("--ga-gens", type=int, default=None,
                    help="override ga.generations (shorter search for a quick draw)")
    ap.add_argument("--ga-pop", type=int, default=None,
                    help="override ga.population_size")
    ap.add_argument("--target", type=float, default=None,
                    help="fill every cargo tank to this fraction instead of the full load "
                         "(0.6 = 60%%). Stages are split absolutely: 0.6 -> 0.4 + 0.2")
    ap.add_argument("--request", default=None,
                    help="read targets and the initial state from a calcac001 request JSON")
    ap.add_argument("--request-out", default=None,
                    help="write the verified plan as a calcac001 step list to this path")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config_ver1.yaml", encoding="utf-8"))
    if args.request:
        # The formal interface carries the current state and the target state; both replace whatever
        # the config says, so the plan is produced for the request rather than for the demo task.
        req = load_request(args.request, cfg)
        apply_request(cfg, req)
        print(f"  request {args.request}: initial oil {sum(req['oil0']):.2f}, "
              f"targets {sorted(set(round(t, 3) for t in req['targets']))}")
    elif args.target is not None:
        cfg.setdefault("task", {})["oil_targets"] = float(args.target)
        print(f"  target fill {args.target:.2f} for every cargo tank")
    # 模型位置以 config 为准（仓库里是 models/surrogate）；本地交付包里 config 指向的目录
    # 已经改名成 models_old，所以再做一次存在性兜底。--models 可以显式指定。
    mp = cfg["model_paths"]
    base = Path(args.models) if args.models else ROOT / mp.get("surrogate", "models/surrogate")
    if not base.is_dir() and (ROOT / "models_old" / "surrogate").is_dir():
        base = ROOT / "models_old" / "surrogate"
    if not base.is_dir():
        raise SystemExit(f"找不到代理模型目录：{base}（用 --models 指定）")
    mp["surrogate"] = str(base)
    mp.pop("surrogate_finetuned", None)
    if args.surrogate == "base":
        # 明确要 base 那份：把它自己再指一遍，避免解析器自动选同目录下的 finetuned
        mp["surrogate_finetuned"] = str(base)
    cfg["api"]["use_real"] = False
    cfg["reward"]["anti_reverse_mask"] = True
    if args.tank_limit is not None:
        cfg["rl"]["band_penalty"] = float(args.band_guidance)
    cfg["rl"]["tank_limit"] = int(args.tank_limit)
    if args.heel_limit is not None:
        cfg["eval_bounds"]["heel_min"] = -abs(float(args.heel_limit))
        cfg["eval_bounds"]["heel_max"] = abs(float(args.heel_limit))
    if args.maxsfp_limit is not None:
        cfg["eval_bounds"]["maxsfp_max"] = float(args.maxsfp_limit)
    if args.ga_seed is not None:
        cfg.setdefault("ga", {})["seed"] = int(args.ga_seed)
    if args.ga_gens is not None:
        cfg.setdefault("ga", {})["generations"] = int(args.ga_gens)
    if args.fine_quantum is not None:
        cfg.setdefault("rl", {})["fine_quantum"] = float(args.fine_quantum)
        print(f"  extra fine quantum {args.fine_quantum} enabled (grid {cfg['rl']['step_levels']} + it)")
    if args.relax_full is not None:
        cfg.setdefault("rl", {})["critical_relax_from_full"] = int(args.relax_full)
        print(f"  critical quantum narrowing relaxed from {args.relax_full} full cargo tanks")
    if args.ga_pop is not None:
        cfg.setdefault("ga", {})["population_size"] = int(args.ga_pop)
    if args.unified_policy:
        # The safety filter lives in guidance itself, so the GA (which scores through guidance) and the twin
        # verifier rank the same action set. Verifier-side duplicates are switched off below.
        cfg.setdefault("rl", {})["guidance_forbid_new_violation"] = True
        print("  unified policy: new-violation filter inside guidance"
              " (verifier-side duplicates disabled)")
    print(f"  tank_limit={cfg['rl'].get('tank_limit', 3)}  max_repair={args.max_repair}  "
          f"surrogate={args.surrogate}  action={args.action_mode}")

    sur = te.load_fnn_surrogate(cfg)
    if isinstance(sur, tuple):
        sur = sur[0]
    bundles = {}
    for spec in args.override:
        if "=" not in spec:
            raise SystemExit(f"--override 闇€瑕?METRIC=PATH 褰㈠紡锛屾敹鍒?{spec!r}")
        k, v = spec.split("=", 1)
        bundles[k.strip()] = v.strip()
    if args.heel_model:
        bundles.setdefault("heel", args.heel_model)
    if bundles:
        from metric_override import MetricOverride
        sur = MetricOverride(sur, {k: str(Path(v)) for k, v in bundles.items()})
    if args.small_dir:
        from small_surrogate import SmallSurrogate, resolve_paths
        paths = resolve_paths(args.small_dir, args.small_tag)
        sur = SmallSurrogate(sur, paths)
        print(f"  [small] 代理已整体换成五个单任务小模型（{args.small_tag}）")
    if args.action_mode == "guidance":
        te.set_action_mode("guidance", 0.0)
    else:
        te.set_action_mode("hybrid", 3.0)

    env = TankerLoadingEnv(cfg, sur)
    lo, hi = bounds_of(env)
    print(f"  bounds lo={lo}")
    print(f"  bounds hi={hi}")

    # The no-twin path exists only to check the plumbing without spending 30 minutes of vendor calls.
    twin_cache_factory = None
    if args.mock_twin:
        class _MockClient:
            def predict(self, X):
                return sur.predict(np.asarray(X, dtype=np.float32))

            def close(self):
                pass

        twin_cache_factory = lambda: (_MockClient(), None)
    else:
        from twin_client import TwinClient, restart_exe, DegenerateReply
        twin_cache_factory = lambda: (
            TwinClient(timeout=180.0, restart_every=int(args.restart_every), dump=args.dump), restart_exe)

    # ---- stage 1: search on the surrogate -------------------------------------------------------
    if args.seqs == "ga":
        t0 = time.perf_counter()
        ga = te.GeneticAlgorithm(config=cfg, env=env, agent=None, surrogate=sur)
        ga.num_workers = max(1, int(args.workers))
        # The search has no policy network, so it has to score candidates with the guidance rule alone.
        te.set_action_mode("guidance")
        best_seq, best_fit, topk, _elites = ga.run()[:4]
        # `run()` has returned this pool both as {sequence: (fitness, ...)} and as a plain list, so accept either.
        if isinstance(topk, dict):
            order = sorted(topk.items(), key=lambda kv: -kv[1][0])
            pool = [list(kv[0]) for kv in order]
        else:
            pool = [list(s) for s in list(topk)]
        cands = pool[:max(args.verify, 1)]
        # Save the search result before anything else can fail, so a long search is never thrown away.
        _gb = ROOT / "work/new_interface/out/ga_best.json"
        _gb.parent.mkdir(parents=True, exist_ok=True)
        _gb.write_text(
            json.dumps({"best": list(best_seq), "best_fitness": float(best_fit), "pool": pool},
                       ensure_ascii=False), encoding="utf-8")
        # The reported best fitness and the best sequence must agree when the sequence is scored again; a
        # mismatch means the pool and the fitness values came from different populations.
        _re_fit = float(ga.evaluate([tuple(x) for x in pool[0]])[0]) if pool else float("nan")
        _ok = abs(_re_fit - float(best_fit)) <= 1e-6 + 1e-6 * abs(float(best_fit))
        print(f"  self-check: evaluate(best)={_re_fit:.3f} vs run()={float(best_fit):.3f} -> "
              f"{'OK' if _ok else 'MISMATCH'}")
        print(f"  GA done in {time.perf_counter() - t0:.1f} s, best fitness {best_fit:.3f}, "
              f"{len(pool)} unique sequences, keeping {len(cands)}")
    else:
        raw = json.load(open(ROOT / args.seqs, encoding="utf-8"))
        cands = [list(s) for s in raw[:max(args.verify, 1)]]
        print(f"  loaded {len(cands)} sequences from {args.seqs}")

    # ---- stage 2: twin in the loop --------------------------------------------------------------
    out = {"config": {"verify": args.verify, "seqs": args.seqs, "mock_twin": bool(args.mock_twin)},
           "candidates": []}
    passed = None
    trace_fh = open(ROOT / args.trace, "w", encoding="utf-8") if args.trace else None
    for ci, seq in enumerate(cands):
        # `rollout_with_twin` edits the sequence in place, so keep the scored order untouched and give the
        # rollout a copy - otherwise the number saved below is not the number the search was given.
        scored_seq = copy.deepcopy(list(seq))
        print(f"\n  ===== candidate {ci + 1}/{len(cands)} =====", flush=True)
        client, restart_fn = twin_cache_factory()
        cache = TwinCache(client, lo, hi, restart_fn=restart_fn, trace=trace_fh)
        t0 = time.perf_counter()
        try:
            actions, ends, stats = rollout_with_twin(env, copy.deepcopy(scored_seq), cache, tag=f"[c{ci + 1}]",
                                                     max_steps=args.max_steps,
                                                     max_repair=args.max_repair,
                                                     stage_cap=args.stage_cap,
                                                     stall_limit=args.stall_limit,
                                                     stall_eps=args.stall_eps,
                                                     escalate_tanks=args.escalate_tanks,
                                                     tank_cap=args.tank_cap,
                                                     escalate_margin=args.escalate_margin,
                                                     hard_feasible=(args.hard_feasible
                                                                    and not args.unified_policy),
        pair_repair=args.pair_repair, pair_top=args.pair_top,
        forbid_new_violation=((not args.allow_new_violation) and not args.unified_policy),
        new_tank_gain=args.new_tank_gain, margin_bonus=args.margin_bonus,
        band_penalty=args.band_penalty,
                                                     reserve_until=args.reserve_until,
                                                     close_margin=args.close_margin, topup_max=args.topup_max,
                                                     stage_verify=(args.mode == "stage"),
                                                     skip_on_refusal=args.skip_on_refusal)
        except TwinRefused as exc:
            print(f"  candidate {ci + 1}: SKIPPED — twin refused ({exc})", flush=True)
            out["candidates"].append({"candidate": ci, "sequence": scored_seq, "scored_sequence": scored_seq,
                                     "skipped": "twin_refused",
                                     "reason": str(exc), "twin_calls": None,
                                      "seconds": round(time.perf_counter() - t0, 1)})
            continue
        finally:
            client.close()
        n_pass = sum(1 for e in ends if e["twin_ok"])
        n_sur_pass = sum(1 for e in ends if e["sur_ok"])
        rec = {
            "candidate": ci,
            "sequence": scored_seq,
            "scored_sequence": scored_seq,
            "executed_actions": actions,
            "actions": actions,
            "stage_ends": ends,
            "stats": stats,
            "twin_calls": cache.calls,
            "twin_pass": n_pass,
            "surrogate_pass": n_sur_pass,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        out["candidates"].append(rec)
        n_unknown = sum(1 for e in ends if e.get("degenerate"))
        n_fail = len(ends) - n_pass - n_unknown
        print(f"  candidate {ci + 1}: twin {n_pass}/{len(ends)} pass, {n_unknown} unknown, {n_fail} fail, surrogate self-report "
              f"{n_sur_pass}/{len(ends)}, {cache.calls} twin calls, {rec['seconds']} s", flush=True)
        if n_pass == len(ends) and len(ends) >= len(scored_seq):
            passed = ci if passed is None else passed
            print(f"  candidate {ci + 1} passes every stage end on the twin")
            if not args.all:
                print("  stopping at the first fully passing candidate")
                break

    out["passed_candidate"] = passed
    if trace_fh is not None:
        trace_fh.close()
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  written -> {dest}")

    if args.request_out:
        ci = out.get("passed_candidate")
        if ci is None:
            print(f"  [warn] 没有通过的候选，未写 {args.request_out}")
        else:
            cand = next(c for c in out["candidates"] if c["candidate"] == ci)
            iface = plan_to_interface(cand["stage_ends"], cfg,
                                      carries={"sequence": cand.get("sequence"),
                                               "twin_calls": cand.get("twin_calls"),
                                               "twin_pass": cand.get("twin_pass")},
                                      passed=True)
            rdest = ROOT / args.request_out
            rdest.parent.mkdir(parents=True, exist_ok=True)
            rdest.write_text(json.dumps(iface, ensure_ascii=False, indent=1),
                             encoding="utf-8")
            _doc = iface[0] if isinstance(iface, tuple) else iface
            n_obj = len(_doc.get("Objects") or [])
            print(f"  interface -> {rdest}  ({n_obj} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

