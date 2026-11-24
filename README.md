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

## Enterprise interface (`calcac001`)

The planner can take a request in the shipyard's own JSON shape and answer in the same shape, so it can be dropped
into the loading-control software without a translation layer. Tanks are addressed by `AbName` exactly as in
`config_ver1.yaml`.

### Input (`socket_format/ShipIntegrationInput.json`)

```json
{
  "Name": "calcac001",
  "Momentstatus": {
    "GroupLoad": [
      {"GroupLoadType": "cargo",   "Tank": [{"AbName": "NO.1C.O.T.(P)",  "Fill": 0.100}, "...10 tanks"]},
      {"GroupLoadType": "ballast", "Tank": [{"AbName": "NO.1W.B.T.(P)", "Fill": 0.500}, "...13 tanks"]}
    ]
  },
  "Goalstatus": {
    "GroupLoad": [
      {"GroupLoadType": "cargo", "Tank": [{"AbName": "NO.1C.O.T.(P)", "Fill": 1.000}, "...10 tanks"]}
    ]
  }
}
```

* `Fill` is a **fraction of tank capacity**, `0.1` means 10 %.
* `Momentstatus` is the state the ship is in now, `Goalstatus` the state the plan has to reach. Only the cargo group
  is required in `Goalstatus`; ballast targets are ignored, since ballast is the control variable.
* The plan is built for the *difference*, so a request whose goal already equals the current state produces no stages.

### Output (`socket_format/ShipLoadJsonToJKD.json`)

```json
{
  "Name": "plan",
  "Objects": [
    {
      "steps": 0,
      "GroupLoad": [
        {"GroupLoadType": "cargo",   "Tank": [{"AbName": "NO.1C.O.T.(P)",  "Fill": 0.240}, "..."]},
        {"GroupLoadType": "ballast", "Tank": [{"AbName": "NO.1W.B.T.(P)", "Fill": 0.470}, "..."]},
        {"GM": 21.258, "MaxSFP": 72.800, "MaxBMP": 53.300, "Trim": -4.601, "Heel": 0.078}
      ]
    }
  ]
}
```

One object per stage end: the cargo and ballast fills at that moment plus the five quantities the twin measured
there. `steps` runs `0 … n-1`. Nothing else is written, because the reading software is assumed to reject unknown
keys.

### Commands

```bash
# uniform target: every cargo tank to 60 % of capacity
python top3_plan.py --seqs ga --target 0.6 --tank-limit 4 --mode stage --max-repair 6 \
  --maxsfp-limit 89.7 --margin-bonus 0.5 --band-penalty 2.0 --band-guidance 1.0 \
  --request-out out/reply.json --out out/plan.json

# full request/response against the enterprise documents
python top3_plan.py --seqs ga --request socket_format/ShipIntegrationInput.json \
  --request-out out/reply.json --out out/plan.json

# inspect a request without planning anything
python calcac001.py --request socket_format/ShipIntegrationInput.json --describe
```

### How a non-full target is split into stages

A cargo tank is filled in stages whose sizes come from `rl.stage_steps` (`0.4 / 0.3 / 0.3` of tank capacity). For a
target below 1.0 the planner keeps those **absolute** step sizes and simply stops when the target is reached, so the
step range stays exactly the one the surrogate, the pump quanta, the per-stage tank allowance and the guidance
weights were calibrated on.

| target | steps per tank | stages |
|---|---|---|
| 1.00 | 0.4 / 0.3 / 0.3 | 30 |
| 0.90 | 0.4 / 0.3 / 0.2 | 30 |
| 0.75 | 0.4 / 0.175 / 0.175 | 30 |
| 0.60 | 0.4 / 0.2 | 20 |
| 0.45 | 0.225 / 0.225 | 20 |
| 0.35 | 0.35 | 10 |

Two details follow from that rule. If the final step would fall below 0.05 it is merged into the step before it and
both are made equal, which is why 0.45 becomes 0.225/0.225 instead of 0.4/0.05. And a tank whose target equals its
current fill gets no stages at all, so a mixed request produces a different number of stages per tank.

Splitting the target *proportionally* (`0.6 → 0.24 / 0.18 / 0.18`) is deliberately not done: every step would shrink
out of the calibrated range, and no dock pumps those amounts.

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

The five per-metric models live once, in `greedy/models/small/`. The SAC arm uses the same files, so point it there
when you verify a plan:

```bash
python top3_plan.py --seqs ga --small-dir ../greedy/models/small --small-tag b4x6c ...
```

## Training the surrogate

`SURROGATE_TRAINING.md` is the specification handed to the delivery unit: dataset requirements, input layout,
training command and the acceptance thresholds (L1 offline accuracy, L2 decision agreement, L3 end-to-end).


Three trainers live in `greedy/`:

| file | what it trains | used by |
|---|---|---|
| `small_res.py` | the five shipped single-quantity networks (one per quantity) | `--small-dir models/small --small-tag b4x6c` |
| `metric_override.py` | one single-quantity network stacked on top of a multitask model | `top3_plan.py --override heel=models/heel_only_ens.pt` |
| `train_surrogate.py` | the older multitask ensemble (two FNNs) | the SAC arm and `--surrogate finetuned` |

`small_surrogate.py` is only the loader; it does no training.

### Why five networks instead of one

A shared multi-task trunk spends its capacity on whichever quantity is hardest, because the loss up-weights any row
near *any* of the five limits. Measured on the same holdout, splitting the five quantities apart and shrinking each
network is what bought the accuracy: 128 wide + 3 residual blocks (hidden 256, **203,777 parameters**, 0.8 MB each)
with one network per quantity beats a ~1M-parameter multitask network on the same 23-dimensional input. All five
models live in `models/small/w_<quantity>_b4x6c.pt`, each a checkpoint holding the weights, the input/target
scalers and the architecture parameters (`width`, `hidden`, `blocks`, `input_dim`).

### Data format

One parquet row per loading state that was evaluated by the solver:

| column | type | meaning |
|---|---|---|
| `oil_fill` | list[10] float | cargo fill fraction of C1…C10, 0…1 |
| `ballast_fill` | list[13] float | ballast fill fraction, 5 port/starboard pairs + 2 aft peaks + 1 fore peak, 0…1 |
| `gm`, `maxsfp`, `maxbmp`, `trim`, `heel` | float | the five judged quantities returned by the solver |

That is 23 inputs and 5 targets. Place the files where `config_ver1.yaml` looks for them: `data/dataset.parquet`,
`data/dataset_enhanced.parquet`, `data/dataset_extreme.parquet`. `--clean` switches to the `*_clean.parquet`
variants of the same names, and `--extra` reads its files from `data_old/`.

`greedy/examples/dataset_sample.parquet` is 200 rows of the real schema, so the layout can be checked without
shipping the full set. The full training sets are not in this repository; they are tens to hundreds of megabytes and
are reproduced by querying the solver.

### What the data has to cover

Uniform sampling is not enough; three things decide whether the surrogate is usable:

* **Scale.** About 200,000 uniform rows, plus a few thousand rows near the limits, is the scale the shipped models
  were trained on. The five models are small, so more data helps only if it fills a gap.
* **Coverage of the late stages.** The cargo tanks are loaded one at a time, so the interesting part of the space has
  8–9 nearly full cargo tanks and little ballast left. Counted by number of full cargo tanks, the plain uniform set
  holds 198,019 rows with none full, 1,972 with one, 9 with two and none with three or more: essentially the entire
  set sits on the "every tank partly filled" manifold. Rows from real trajectories, or from the low-ballast /
  full-cargo corner, are what teach the model the region where the last stages live.
* **Cleaning.** The solver refuses some loading conditions and the refusal comes back as an absurd number
  (`maxsfp` around 570–800, or `gm < 0` together with `maxbmp == 0`). Rows like that are not physics; filter them out.
  In one augmented set they were 24% of the rows, and leaving them in teaches the network that a large region of the
  input space has a huge bending moment.

One solver query costs 1–2 s and the vendor process answers one client at a time, so a 200,000-row set is a
multi-day run. Generate it once, keep the raw file, and derive the cleaned variants from it.

### Train

```bash
cd greedy
for m in gm maxsfp maxbmp trim heel; do
  python small_res.py --metric $m --arms small --width 128 --hidden 256 --blocks 3 \
         --epochs 200 --clean \
         --extra dataset_enhanced.parquet:6,dataset_extreme.parquet:8 \
         --save models/small/w_${m}_b4x6c.pt --out out/train_${m}.json
done
```

Notes on the flags:

* `--arms small` trains only the shipped architecture; the default also trains a wider reference arm for comparison.
* `--clean` reads `*_clean.parquet`, `--extra` repeats the augmented sets inside every epoch.
* `--limit` sets the limit that defines "near the limit" for the loss (default: `safety.gm_min` for `gm`, the
  `*_max` keys for the rest). The loss is a band-weighted Huber loss: rows within 20% of the limit get four times the
  weight, because the decision only cares about the region where a quantity is about to go out of bounds.
* The train prints MAE / p95 / p99 / bias on the holdout. Report all four: a small bias near a limit is what causes
  the surrogate to call a stage safe when the twin does not.

After retraining, the models are used exactly as shipped. `plan_from_sequence.py` and `top3_plan.py` already look in
`models/small` for the tag `b4x6c`; for a different tag or directory pass it through:

```bash
python plan_from_sequence.py --order examples/order_s11.json
python plan_from_sequence.py --order examples/order_s11.json --extra "--small-dir models/small --small-tag mytag"
```

**Any change to the surrogate invalidates existing certificates.** A plan is certified against the twin, but it was
*searched* with the surrogate; a different surrogate walks a different trajectory, so re-run the certification.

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
