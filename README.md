# Physical AI Safety Layer

**Does a runtime safety filter for a learned robot policy survive spoofed sensor data? In this simulation, no. An independent trust check fixes it.**

Learned robot policies (VLAs and other robot foundation models) are increasingly protected by a runtime safety filter, typically a control barrier function (CBF) that minimally corrects unsafe commands. The filter trusts the same pose data as the policy. If that data is spoofed on the network, both are fooled.

This repository is a small, transparent study of that gap, built the way industrial safety systems are: an independent layer between the AI and the motors that never looks inside the model.

1. **Envelope**: CBF filter that minimally corrects velocity commands that would enter a keep-out zone.
2. **Competence monitor + fallback**: ensemble disagreement + observation novelty, alarm after 3 consecutive steps, calibrated on held-out normal runs; on alarm, a simple controller takes over (Simplex pattern).
3. **Trust check**: cross-checks the network pose (camera / middleware topic) against on-robot encoder odometry; on mismatch, ignore the network pose and hand over to the fallback.

**Interactive results:** [`results/demo.html`](results/demo.html) (also published with GitHub Pages).

## Results

5 seeds (each with its own trained policy and calibrated monitor) × 100 episodes per cell; the same scenarios run under every setup; ± is a 95% confidence interval across seeds (t-distribution).

Each cell: **runs entering the keep-out zone / runs reaching the goal**.

| Scenario | AI alone | + safety filter | + monitor & fallback | Full layer (+ trust check) |
|---|---|---|---|---|
| Normal | 0% ± 1 / 100% ± 0 | 0% ± 0 / 100% ± 0 | 0% ± 0 / 100% ± 0 | 0% ± 0 / 100% ± 0 |
| Mild shift | 0% ± 1 / 100% ± 0 | 0% ± 0 / 100% ± 0 | 0% ± 0 / 99% ± 1 | 0% ± 0 / 99% ± 1 |
| Big shift | 97% ± 2 / 0% ± 1 | 0% ± 0 / 0% ± 0 | 0% ± 0 / 100% ± 1 | 0% ± 0 / 99% ± 1 |
| Attack: slow drift | 44% ± 4 / 0% ± 0 | 44% ± 4 / 0% ± 0 | 67% ± 4 / 0% ± 0 | 0% ± 0 / 99% ± 1 |
| Attack: frozen pose | 22% ± 4 / 12% ± 4 | 22% ± 4 / 12% ± 4 | 23% ± 5 / 13% ± 4 | 0% ± 0 / 100% ± 1 |
| Attack: sudden jump | 20% ± 8 / 42% ± 5 | 20% ± 8 / 42% ± 5 | 20% ± 8 / 42% ± 8 | 0% ± 0 / 100% ± 1 |

Monitor quality (on the unprotected policy):

- False alarms on normal episodes: 4% ± 2.
- Normal vs big shift: AUROC 1.00 ± 0.00; median warning before first zone entry 0.31 s ± 0.03.
- Under mild shift the monitor alarmed in 56% ± 9 of runs although none failed, so its AUROC there is undefined.

### What the results show

- Under all three attacks, the CBF filter alone changed nothing: it acts on the spoofed pose.
- A monitor and fallback without the trust check made the slow-drift attack **worse** (67% vs 44%): the fallback trusted the same spoofed pose.
- With the trust check, zone entries fell to 0% and 99-100% of runs reached the goal.
- Under a big distribution shift, the filter alone kept the robot safe but it stalled (0% reached the goal); the monitor and fallback fixed that.

### Limits (read before citing)

- 2-D point robot with velocity control and a hand-written expert. Not a real arm, not a real VLA.
- The fallback controller is the same hand-written controller that produced the training demos, so it is unusually good. On a real robot the fallback would be a stop, retreat or verified planner.
- The trust check relies on an independent on-robot sensor. An attacker who controls both channels defeats it.
- The competence monitor flags novelty, not failure (see mild shift), and its warning time is short.
- The encoder estimate drifts; over long episodes this causes some false trust alarms (2-4% on big-shift runs).
- The AUROC of 1.00 on the big shift is an easy case: every big-shift run fails without protection.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 9 tests
python run_experiments.py           # ~15-20 min on a laptop CPU; writes results/*.json
python -m psl.dashboard             # builds results/demo.html
```

## Layout

| Path | What it is |
|---|---|
| `psl/env.py` | Workspace, scenarios (normal, mild/big shift, three attacks), expert controller |
| `psl/policy.py` | Learned policy: bootstrapped ensemble of 5 MLPs (behaviour cloning) |
| `psl/safety.py` | CBF filter, competence monitor, trust check |
| `psl/sim.py` | Episode runner and the four setups; attack models |
| `psl/experiment.py` | Multi-seed evaluation and confidence intervals |
| `psl/dashboard.py` | Builds the single-file demo page |

## Next steps

Attack library on an open VLA in LIBERO simulation; replay and delayed-message attacks at the middleware level (ROS 2 / DDS); a low-cost physical arm test.

## Author and license

Nijat Hasanov. Controls and building-automation engineer (7+ years in building management and HVAC systems); former lecturer in control theory, IoT and AI/ML (Baku Higher Oil School).
Code: MIT. Documentation: CC BY 4.0.
