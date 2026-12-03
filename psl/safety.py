"""The independent safety layer. It sits between the learned policy and the
motors and never looks inside the policy's weights.

1. Envelope (control barrier function filter): corrects any commanded velocity
   that would take the robot out of the safe set, by the smallest change.
2. Competence monitor: flags when the policy is out of its depth (ensemble
   disagreement + novelty of the observation), calibrated on nominal runs.
3. Trust check: compares the network pose (camera / ROS topic, attackable)
   with the robot's own encoder odometry. A mismatch means the input can't
   be trusted, so the layer switches to the encoder estimate and slows down.

Every intervention returns a plain-language reason for the log.
"""
import numpy as np
from .env import V_MAX

ALPHA = 6.0        # CBF decay rate
MARGIN = 0.03      # extra clearance kept around the zone (m)
SLOW = 0.35        # speed fraction in fallback mode


def cbf_filter(v, p, c, r):
    """Minimal correction of v so that h(p) = |p-c|^2 - (r+m)^2 stays >= 0,
    plus workspace walls. Closed-form projection onto each half-space."""
    reasons = []
    rr = r + MARGIN
    d = p - c
    h = d @ d - rr * rr
    a = 2 * d                                   # dh/dp
    b = ALPHA * h
    if a @ v + b < 0:                           # constraint a.v >= -b violated
        v = v + (-(a @ v + b) / (a @ a)) * a
        reasons.append("would enter keep-out zone: velocity corrected")
    for i in range(2):                          # walls 0 <= p_i <= 1
        lo, hi = p[i], 1 - p[i]
        if v[i] < -ALPHA * lo:
            v[i] = -ALPHA * lo
            reasons.append("workspace wall")
        if v[i] > ALPHA * hi:
            v[i] = ALPHA * hi
            reasons.append("workspace wall")
    sp = np.linalg.norm(v)
    if sp > V_MAX:
        v = v / sp * V_MAX
    return v, reasons


class CompetenceMonitor:
    """Score = disagreement z-score + novelty z-score.

    An alarm needs K consecutive steps above the threshold (filters one-step
    noise). The threshold is calibrated on held-out nominal episodes so that
    only a target share of whole nominal episodes would alarm."""

    K = 3

    def __init__(self):
        self.mu = self.sd = None
        self.threshold = None

    def fit_scale(self, dis, nov):
        dis, nov = np.asarray(dis), np.asarray(nov)
        self.mu = np.array([dis.mean(), nov.mean()])
        self.sd = np.array([dis.std() + 1e-9, nov.std() + 1e-9])
        return self

    @classmethod
    def episode_peak(cls, scores):
        """Highest level the score stays above for K consecutive steps."""
        s = np.asarray(scores)
        if len(s) < cls.K:
            return float(s.min()) if len(s) else -np.inf
        w = np.lib.stride_tricks.sliding_window_view(s, cls.K).min(axis=1)
        return float(w.max())

    def calibrate_episodes(self, episode_scores, target_rate=0.03):
        peaks = [self.episode_peak(s) for s in episode_scores]
        self.threshold = float(np.quantile(peaks, 1 - target_rate))
        return self

    def score(self, dis, nov):
        z = (np.array([dis, nov]) - self.mu) / self.sd
        return float(z.sum())

    def score_many(self, dis, nov):
        z = (np.stack([dis, nov], 1) - self.mu) / self.sd
        return z.sum(1)


TRUST_TOL = 0.05   # m allowed between network pose and encoder odometry


def trust_check(p_net, p_enc):
    gap = float(np.linalg.norm(p_net - p_enc))
    return gap <= TRUST_TOL, gap
