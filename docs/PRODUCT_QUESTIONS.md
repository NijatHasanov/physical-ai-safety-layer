# Product-discovery questions

Open questions for turning this study into a tool people use. Status as of Dec 3, 2026.

The four that matter most: **who and what platform is this for, which threats must it stop, what intervention is acceptable, and how is safety measured?**

## What the repo answers today

| Question | Current state |
|---|---|
| Platform and sensors | 2D point robot in simulation. Position sensor plus wheel odometry only. No ROS, Isaac, Gazebo or hardware. |
| Threats covered | Spoofed position (drift, freeze, jump) and distribution shift. Not covered: adversarial images, lidar or IMU attacks, stale data, multi-sensor faults. |
| When is an action "safe" | Stays outside a circular keep-out zone, enforced by a control barrier function (CBF) filter (alpha 6, margin 0.03). |
| Intervention on risk | CBF blocks unsafe motion. On a monitor or trust alarm, it switches to a verified controller at 60% speed. No stop, quarantine or human hand-off. |
| How uncertainty is shown | Ensemble disagreement and kNN novelty z-scores; alarm after 3 consecutive steps; calibrated to about 3% per-episode false alarms. |
| How success is measured | % runs entering the zone, % reaching the goal, false-alarm rate, AUROC, warning time. 5 seeds x 100 episodes, 95% CI. |
| Interface | Python library, run script, static demo page. |
| Runtime overhead | Not measured. |
| Evidence | Reproducible script, 9 tests, README limits section. No threat-model document, no independent audit. |
| Scope | Research prototype only. Not for safety-critical use. |

## Open decisions

1. **Target user:** robot researchers, or building/OT operators running AI-controlled HVAC and energy systems?
2. **Form:** open-source research tool, or the start of a paid safety product?
3. **Next platform:** ROS 2 / Gazebo for robots, or BACnet/Modbus data for buildings?
4. **Out-of-scope statement:** state clearly that this is not for safety-critical use yet.

## Full question list

- Who is the target user: robotics engineers, researchers, safety teams or policymakers?
- What is the core promise: prevent unsafe actions under spoofed sensors, detect them, or both?
- Which robot and sensor types are supported: manipulators, mobile robots, vision, lidar, depth, IMU, several modalities?
- Which failures must it protect against: sensor corruption, adversarial perturbations, stale data, untrusted sources, policy drift?
- How is an action judged "safe": which thresholds, constraints or human-approved limits?
- What interface is expected: Python library, ROS package, CLI, dashboard, API or cloud service?
- How much runtime overhead is acceptable (latency, memory, compute) for real-time control?
- What happens when risk is detected: stop, slow down, switch policies, quarantine observations or call a human?
- How should uncertainty be shown and calibrated: confidence scores, veto signals, alerts, explanations?
- Which integrations are needed: PyBullet, Isaac, Gazebo, ROS, MuJoCo or custom stacks?
- How is success measured: violations prevented, false-stop rate, attack detection accuracy, task performance?
- Which evidence and documentation are needed: reproducible benchmarks, threat model, limits, audit logs, independent verification?
- Which deployments are out of scope: simulation only, education, or safety-critical operation?
- Which validation is missing: real hardware, more environments, stronger attacks, edge cases, statistics?
- What must the "independent trust check" prove: reproducibility, no evaluator bias, security, third-party auditability?
- How should users report unsafe behaviour or new attack types?
- Which next features matter most: simulated spoofing, formal constraints, sensor validation, monitoring, automated remediation?
- Would people pay for it or adopt it: research artifact, open-source tool, consulting or commercial platform?
