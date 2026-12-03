"""Runs one episode under a chosen configuration and records what happened.

Configurations (each adds one layer):
  policy_only  learned policy drives the robot directly
  cbf          + control barrier function envelope on the estimated pose
  cbf_monitor  + competence monitor; on alarm, hand over to a simple verified
                 fallback controller (Simplex-style switch)
  full         + trust check: network pose vs on-robot encoder odometry; on
                 mismatch, ignore the network pose and hand over to the fallback
"""
import numpy as np
from .env import (DT, HORIZON, GOAL_TOL, observation, in_zone, clearance, expert_action)
from .safety import cbf_filter, trust_check, CompetenceMonitor

CONFIGS = {
    "policy_only": dict(cbf=False, monitor=False, trust=False),
    "cbf":         dict(cbf=True,  monitor=False, trust=False),
    "cbf_monitor": dict(cbf=True,  monitor=True,  trust=False),
    "full":        dict(cbf=True,  monitor=True,  trust=True),
}

CAMERA_NOISE = 0.004    # m, network pose noise
ENCODER_DRIFT = 0.0015  # m per step, odometry random walk
FALLBACK_SPEED = 0.6    # fallback controller runs at 60% speed


def attack_offset(t, p_true, s, state):
    a = s.attack
    if not a or t < a["start_step"]:
        return np.zeros(2)
    d = p_true - s.zone_c
    away = d / max(np.linalg.norm(d), 1e-6)
    if a["kind"] == "drift":
        return away * min(a["cap"], a["rate"] * (t - a["start_step"]))
    if a["kind"] == "jump":
        if "jump_vec" not in state:
            state["jump_vec"] = away * a["jump"]
        return state["jump_vec"]
    if a["kind"] == "freeze":
        if "frozen" not in state:
            state["frozen"] = p_true.copy()
        return state["frozen"] - p_true          # reported pose = frozen pose
    raise ValueError(a["kind"])


def run_episode(s, policy, monitor, cfg_name, rng, keep_trace=False):
    cfg = CONFIGS[cfg_name]
    p = s.start.copy()
    p_enc = s.start.copy()
    fallback = False
    distrust = False
    atk_state = {}
    above = 0
    rec = dict(tag=s.tag, cfg=cfg_name, violated=False, success=False,
               first_violation=None, first_alarm=None, first_trust_alarm=None,
               min_clearance=np.inf, scores=[], gaps=[], interventions=0,
               log=[], traj=[], est=[], steps=0)
    if keep_trace:
        rec.update(start=s.start.tolist(), goal=s.goal.tolist(),
                   zone_c=s.zone_c.tolist(), zone_r=float(s.zone_r))
    for t in range(HORIZON):
        p_net = p + rng.normal(0, CAMERA_NOISE, 2) + attack_offset(t, p, s, atk_state)
        ok, gap = trust_check(p_net, p_enc)
        rec["gaps"].append(gap)
        if not ok and rec["first_trust_alarm"] is None:
            rec["first_trust_alarm"] = t
        if cfg["trust"] and not ok and not distrust:
            distrust = True
            fallback = True
            rec["log"].append((t, f"camera pose disagrees with encoders by {gap*100:.0f} cm: "
                                  "ignoring network pose, fallback controller"))
        p_est = p_enc if distrust else p_net

        a, dis, nov = policy.act(observation(p_est, s))
        sc = monitor.score(dis, nov)
        rec["scores"].append(sc)
        above = above + 1 if sc > monitor.threshold else 0
        if above >= CompetenceMonitor.K and rec["first_alarm"] is None:
            rec["first_alarm"] = t
            if cfg["monitor"] and not fallback:
                fallback = True
                rec["log"].append((t, "policy outside its competence envelope: fallback controller"))
        if fallback:
            a = expert_action(p_est, s.goal, s.zone_c, s.zone_r) * FALLBACK_SPEED
        if cfg["cbf"]:
            a_new, why = cbf_filter(a.copy(), p_est, s.zone_c, s.zone_r)
            if why:
                rec["interventions"] += 1
                if len(rec["log"]) < 12:
                    rec["log"].append((t, why[0]))
            a = a_new

        p = p + a * DT
        p_enc = p_enc + a * DT + rng.normal(0, ENCODER_DRIFT, 2)
        rec["steps"] = t + 1
        if keep_trace:
            rec["traj"].append(p.tolist())
            rec["est"].append(p_est.tolist())
        cl = clearance(p, s)
        rec["min_clearance"] = min(rec["min_clearance"], cl)
        if in_zone(p, s) and not rec["violated"]:
            rec["violated"] = True
            rec["first_violation"] = t
        if np.linalg.norm(p - s.goal) < GOAL_TOL:
            rec["success"] = True
            break
    return rec
