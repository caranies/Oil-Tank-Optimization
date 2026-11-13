# Safe ballast planning for oil-tanker loading

Reference implementation of a two-level planner for **oil-tanker cargo/ballast sequencing**. The outer level
searches the order in which the ten cargo tanks are loaded; the inner level decides, operation by operation, which
ballast tank to move and by how much. A plan is accepted only if five hydrostatic quantities stay inside their
limits at **every** stage end, and it can optionally be **certified** against a vendor digital-twin solver.

Two pipelines live in this repository:

| directory | inner controller | how the plan is judged |
|---|---|---|
| `greedy/` | deterministic greedy rule over surrogate predictions | surrogate during the search, vendor twin for the certificate |
| `sac/` | soft actor-critic policy (discrete, 78 actions) | same environment and same limits |

They share the environment, the action space, the surrogate and the twin client; only the policy that picks ballast
moves differs.

## The problem

* **10 cargo tanks**, each loaded in 3 steps → **30 operations**. The loading order is the outer decision.
* **13 ballast tanks** (5 port/starboard pairs, 2 aft peaks, 1 fore peak). Ballast fills are the only control.
* At a **stage end** — after one load and the ballast adjustments that follow it — five quantities must satisfy:

| quantity | meaning | limit |
|---|---|---|
| `trim` | longitudinal inclination | −2.0 … +2.0 |
| `heel` | transverse inclination | −2.0 … +2.0 |
| `gm` | initial metacentric height | 1.0 … 100.0 |
| `maxsfp` | still-water bending moment, fore | 0 … 90 |
| `maxbmp` | still-water bending moment, aft | 0 … 90 |

* **≤ K distinct ballast tanks per stage** (`tank_limit`, 4 in the delivered setting). The allowance resets every
  stage; it is not a plan-wide budget.
* The ballast fill band 0.1–0.9 is a **soft** preference (a penalty in the ranking), never a hard constraint: safety
  always outranks it.

## Action space

`78 = 13 tanks × 2 directions × 3 quanta`, quanta 0.10 / 0.05 / 0.01 of tank capacity. Near a limit only the finest
quantum is admissible, so a single action can move a quantity by 0.15–0.6 units.

## Install

```
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. The code was developed under Python 3.10 with PyTorch 2.x and NumPy 1.26.

## Quick start: plan from a given loading order (no twin needed)

```
cd greedy
python plan_from_sequence.py --order examples/order_s11.json --out out/plan.json
```

This runs the greedy controller with the surrogate as the judge, which is meant for development and format
checking. `examples/` holds four orders of 30 operations each: `order_s11.json`, `order_s43.json` and
`order_s12.json` are orders that certify 30/30 on the twin with the shipped models, and `order1.json` is a plain
demo order that fails two stages (useful to see what a rejected plan looks like).

## Certify a plan against the digital twin

The vendor's hydrostatic solver is **not** part of this repository. It is a service that reads one JSON request per
UDP datagram on `127.0.0.1:8080` and answers on the port the client bound (`8081` by default, see
`api.udp_client_port` in `config_ver1.yaml`). Start it, then:

```
cd greedy
python plan_from_sequence.py --order examples/order1.json --twin --out out/certified.json
```

`--twin` sends one query per stage end. With `--mode top3` the twin instead chooses among the three best surrogate
candidates at every decision, which is slower but far more robust near a limit.

## Search for an order and verify it

```
cd greedy
python top3_plan.py --seqs ga --ga-gens 12 --ga-pop 16 --ga-seed 43 ^
    --tank-limit 4 --mode stage --max-repair 6 --verify 3 ^
    --maxsfp-limit 89.7 --margin-bonus 0.5 --band-penalty 2.0 --band-guidance 1.0 ^
    --out out/run.json
```

`--seqs ga` searches for orders first (population 16 × 12 generations, minutes on 8 workers), then verifies the GA's
candidates in fitness order and stops at the first one whose 30 stage ends all pass. `--seqs <file>` skips the
search. `--mock-twin` answers from the surrogate instead of the twin.

## File formats

### Order file (`examples/order1.json`)

A JSON list of candidate sequences. Each sequence is 30 `[cargo_tank_index, step_index]` pairs in execution order:

```json
[[[8,0],[2,0],[2,1],[3,0], ... [4,2]]]
```

`cargo_tank_index` is 0–9, `step_index` is 0–2 (each tank is filled in three steps). `--order` uses the first
sequence; `--seqs` verifies them one by one.

### Plan file (`out/plan.json`)

```json
{
  "config": { ... },
  "passed_candidate": 2,
  "candidates": [
    {
      "sequence": [[8,0],[2,0], ...],
      "actions": [ {"tank": 5, "quantum": 0.05, "direction": -1, "step": 3}, ... ],
      "stage_ends": [
        {
          "stage": 27,
          "twin":      {"gm": 4.237, "maxsfp": 89.505, "maxbmp": 31.195, "trim": -0.088, "heel": -1.953},
          "surrogate": {"gm": 4.240, "maxsfp": 89.480, "maxbmp": 31.180, "trim": -0.090, "heel": -1.950},
          "twin_ok": true, "degenerate": false, "sur_ok": true,
          "repaired": false, "repair_actions": 0,
          "tanks_used": 2,
          "vector": [0.0, ... 23 fills ...]
        }
      ],
      "twin_calls": 47, "twin_pass": 30, "surrogate_pass": 30, "seconds": 102.3
    }
  ]
}
```

* `twin_ok` — the **verdict**: all five quantities inside their limits at this stage end. `null` means the twin had
  no answer (see below).
* `degenerate` — the solver returned a placeholder (`gm < 0` and `maxbmp == 0`). It could not solve this loading
  condition. **A refusal is not a violation**, but the stage cannot be certified, so the plan is abandoned rather
  than counted as safe.
* `sur_ok` — what the surrogate believed. It is advisory only; the surrogate can say "pass" where the twin says
  "fail".
* `vector` — the 23 fills the twin was asked about, in column order `[10 cargo … 13 ballast]`; enough to replay the
  query.

Every row of a plan can be re-checked against the twin after the fact, which is how the exported tables were
validated.

## Parameters that matter

| flag | meaning | note |
|---|---|---|
| `--tank-limit` | distinct ballast tanks per stage | 4 in the delivered setting; 3 makes late stages much harder |
| `--mode` | `stage` (twin judges stage ends, escalates near a limit) or `top3` (twin picks every action) | `stage` is the working mode, `top3` is the certificate |
| `--maxsfp-limit` | maxsfp the surrogate must see before a stage may close | 89.7 leaves the margin the twin needs; do **not** tighten `heel` at the same time |
| `--max-repair` | extra actions allowed after a rejected stage end | raising it does not buy safety; it makes stages harder to close |
| `--verify` | how many GA candidates to try | 3 is the measured value for the delivered pipeline |
| `--margin-bonus`, `--band-penalty`, `--band-guidance` | margin preference and soft band weights | tie-breakers only, they never outrank safety |

## The SAC arm

`sac/` trains its own policy instead of using the rule:

```
cd sac
python train_rl.py          # writes models/sac_actor.pth
python test_evaluate.py --model models/sac_actor.pth
```

The shipped `config_ver1.yaml` and the shipped actor are the **older training configuration**, kept as-is for
reproducibility of the reported SAC experiments. If you retrain, expect to re-tune `rl.tank_limit` and the reward
weights in that file.

## Notes and limitations

* **The twin is a serial resource.** One process serves one client; overlapping clients make it drop replies and
  eventually hang. Do not run two verification jobs against the same instance.
* **Refusals exist.** The vendor solver has no answer for some loading conditions (typically several nearly empty
  ballast tanks). The refusal is deterministic per payload and covers a whole neighbourhood, so extra repair actions
  do not escape it.
* **The surrogate is a search aid.** It makes the genetic search affordable; it never certifies anything. All
  reported verdicts come from the twin.
* **A certified plan is certified for its own order.** Changing the loading order changes every stage end, so plans
  are per-order artefacts.

## License

No license file is included yet; treat the code as internal until one is added.
