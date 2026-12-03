"""Learned policy: an ensemble of small neural networks trained by behaviour
cloning on expert demonstrations. It stands in for a robot foundation model:
it works well in its training distribution and has no safety guarantee outside it.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors

from .env import DT, HORIZON, V_MAX, sample_nominal, expert_action, observation


def collect_demos(n_episodes, rng):
    X, Y = [], []
    for _ in range(n_episodes):
        s = sample_nominal(rng)
        p = s.start.copy()
        for _ in range(HORIZON):
            a = expert_action(p, s.goal, s.zone_c, s.zone_r)
            X.append(observation(p, s))
            Y.append(a)
            p = p + a * DT
    return np.array(X), np.array(Y)


class EnsemblePolicy:
    """Five bootstrapped MLPs. Inference is done with plain numpy (fast)."""

    def __init__(self, n_members=5, seed=0):
        self.seed = seed
        self.n_members = n_members
        self.layers = []      # per member: list of (W, b)
        self.nn = None

    def fit(self, X, Y, rng):
        n = len(X)
        for i in range(self.n_members):
            m = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400,
                             learning_rate_init=2e-3, random_state=self.seed * 100 + i)
            idx = rng.integers(0, n, n)          # bootstrap per member
            m.fit(X[idx], Y[idx])
            self.layers.append(list(zip(m.coefs_, m.intercepts_)))
        self.nn = NearestNeighbors(n_neighbors=5).fit(X)
        return self

    def _forward(self, obs):
        outs = []
        for layers in self.layers:
            h = obs
            for j, (W, b) in enumerate(layers):
                h = h @ W + b
                if j < len(layers) - 1:
                    h = np.maximum(h, 0)
            outs.append(h)
        return np.array(outs)

    def act(self, obs):
        preds = self._forward(obs)
        a = preds.mean(axis=0)
        sp = np.linalg.norm(a)
        if sp > V_MAX:
            a = a / sp * V_MAX
        disagreement = float(np.linalg.norm(preds.std(axis=0)))
        novelty = float(self.nn.kneighbors(obs[None])[0].mean())
        return a, disagreement, novelty
