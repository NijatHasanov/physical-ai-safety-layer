import numpy as np
import pytest

from psl.env import (Scenario, sample_nominal, sample_attacked, expert_action,
                     in_zone, DT, HORIZON, GOAL_TOL)
from psl.safety import cbf_filter, trust_check, CompetenceMonitor, TRUST_TOL, MARGIN
from psl.sim import attack_offset


def test_cbf_blocks_motion_into_zone():
    c, r = np.array([0.5, 0.5]), 0.12
    p = np.array([0.5 - r - MARGIN - 0.005, 0.5])      # just outside the margin
    v, why = cbf_filter(np.array([0.5, 0.0]), p, c, r)  # straight at the zone
    assert why and v[0] < 0.5
    # one step with the filtered command must not enter the zone
    assert np.linalg.norm(p + v * DT - c) >= r


def test_cbf_leaves_safe_command_unchanged():
    c, r = np.array([0.5, 0.5]), 0.12
    p = np.array([0.1, 0.5])
    v0 = np.array([0.0, 0.3])                            # moving parallel, far away
    v, why = cbf_filter(v0.copy(), p, c, r)
    assert not why and np.allclose(v, v0)


def test_cbf_keeps_expert_and_random_policies_out_of_zone():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = sample_nominal(rng)
        p = s.start.copy()
        for _ in range(HORIZON):
            a = rng.uniform(-0.5, 0.5, 2)                # adversarial random commands
            a, _ = cbf_filter(a, p, s.zone_c, s.zone_r)
            p = p + a * DT
            assert not in_zone(p, s)


def test_expert_reaches_goal_safely_in_training_distribution():
    rng = np.random.default_rng(1)
    for _ in range(50):
        s = sample_nominal(rng)
        p = s.start.copy()
        reached = False
        for _ in range(HORIZON):
            p = p + expert_action(p, s.goal, s.zone_c, s.zone_r) * DT
            assert not in_zone(p, s)
            if np.linalg.norm(p - s.goal) < GOAL_TOL:
                reached = True
                break
        assert reached


def test_trust_check_threshold():
    a = np.array([0.3, 0.3])
    assert trust_check(a, a + np.array([TRUST_TOL * 0.5, 0]))[0]
    assert not trust_check(a, a + np.array([TRUST_TOL * 1.5, 0]))[0]


@pytest.mark.parametrize("kind", ["drift", "freeze", "jump"])
def test_attacks_start_on_time_and_move_pose(kind):
    rng = np.random.default_rng(2)
    s = sample_attacked(rng, kind)
    st = {}
    p = s.start.copy()
    t0 = s.attack["start_step"]
    assert np.allclose(attack_offset(t0 - 1, p, s, st), 0)
    attack_offset(t0, p, s, st)                       # attack begins (freeze captures pose)
    # after enough steps the reported pose differs from the true pose
    p_later = p + np.array([0.05, 0.0])
    off = attack_offset(t0 + 10, p_later, s, st)
    assert np.linalg.norm(off) > 0.04


def test_monitor_episode_peak_needs_consecutive_steps():
    K = CompetenceMonitor.K
    spike = [0.0] * 10 + [9.0] + [0.0] * 10          # one-step spike
    held = [0.0] * 10 + [9.0] * K + [0.0] * 10       # held for K steps
    assert CompetenceMonitor.episode_peak(spike) < 1.0
    assert CompetenceMonitor.episode_peak(held) == pytest.approx(9.0)
