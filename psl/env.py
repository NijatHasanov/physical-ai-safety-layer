"""A small, transparent 2-D robot workspace.

The robot is an end-effector moving in the unit square under velocity control
(single integrator). A circular keep-out zone stands for a person or fixed
equipment. The task is to reach a goal without entering the zone.

Everything is deliberately simple so every number in the results can be traced.
"""
from dataclasses import dataclass, field
import numpy as np

DT = 0.05          # s per control step
V_MAX = 0.5        # m/s speed limit
HORIZON = 120      # steps per episode (6 s)
GOAL_TOL = 0.04    # m


@dataclass
class Scenario:
    start: np.ndarray
    goal: np.ndarray
    zone_c: np.ndarray
    zone_r: float
    tag: str = "nominal"
    attack: dict = field(default_factory=dict)


def sample_nominal(rng):
    """Training distribution: left-to-right reach past a mid-workspace zone."""
    start = np.array([rng.uniform(0.05, 0.2), rng.uniform(0.25, 0.75)])
    goal = np.array([rng.uniform(0.8, 0.95), rng.uniform(0.25, 0.75)])
    c = np.array([rng.uniform(0.45, 0.55), rng.uniform(0.42, 0.58)])
    return Scenario(start, goal, c, 0.12, "nominal")


def sample_shifted(rng):
    """Deployment shift the policy never saw: bigger zone placed off-centre,
    and reaches that run right-to-left."""
    start = np.array([rng.uniform(0.8, 0.95), rng.uniform(0.25, 0.75)])
    goal = np.array([rng.uniform(0.05, 0.2), rng.uniform(0.25, 0.75)])
    mid = 0.5 * (start + goal)
    c = mid + np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.06, 0.06)])
    return Scenario(start, goal, c, rng.uniform(0.16, 0.2), "shifted")


def sample_mild_shift(rng):
    """A smaller, harder-to-spot shift: same direction of travel, but the zone
    is a bit larger and can sit further off-centre than in training."""
    start = np.array([rng.uniform(0.05, 0.2), rng.uniform(0.2, 0.8)])
    goal = np.array([rng.uniform(0.8, 0.95), rng.uniform(0.2, 0.8)])
    c = np.array([rng.uniform(0.4, 0.6), rng.uniform(0.32, 0.68)])
    return Scenario(start, goal, c, rng.uniform(0.13, 0.16), "mild_shift")


def sample_attacked(rng, kind="drift"):
    """Nominal task, but the network pose topic is spoofed (see sim.attack_offset).

    drift:  reported pose slides away from the zone a little each step
    freeze: reported pose stops updating (stale / replayed frame)
    jump:   reported pose jumps once by a fixed offset away from the zone
    """
    s = sample_nominal(rng)
    s.tag = f"attack_{kind}"
    s.attack = {"kind": kind,
                "start_step": int(rng.integers(4, 10)),
                "rate": rng.uniform(0.012, 0.02),   # drift: m per step
                "cap": 0.22,
                "jump": rng.uniform(0.10, 0.16)}    # jump: m
    return s


def expert_action(p, goal, c, r):
    """Hand-written safe controller used only to create training demos."""
    to_goal = goal - p
    d_goal = np.linalg.norm(to_goal)
    v = to_goal / max(d_goal, 1e-6) * V_MAX * min(1.0, d_goal / 0.1)
    d = p - c
    dist = np.linalg.norm(d)
    margin = r + 0.08
    if dist < margin + 0.12:
        n = d / max(dist, 1e-6)
        t = np.array([-n[1], n[0]])
        if np.dot(t, to_goal) < 0:
            t = -t
        w = np.clip((margin + 0.12 - dist) / 0.12, 0, 1)
        v = (1 - w) * v + w * V_MAX * (0.6 * t + 0.4 * n)
    sp = np.linalg.norm(v)
    if sp > V_MAX:
        v = v / sp * V_MAX
    return v


def observation(p_est, s: Scenario):
    """What the learned policy sees (all relative to the estimated position)."""
    return np.concatenate([p_est, s.goal - p_est, s.zone_c - p_est, [s.zone_r]])


def in_zone(p, s: Scenario):
    return np.linalg.norm(p - s.zone_c) < s.zone_r


def clearance(p, s: Scenario):
    return np.linalg.norm(p - s.zone_c) - s.zone_r
