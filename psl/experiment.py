"""Full evaluation: several seeds, each with its own trained policy and
calibrated monitor, the same scenarios run under every configuration
(common random numbers), and 95% confidence intervals across seeds."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

from .env import (DT, HORIZON, observation, sample_nominal, sample_mild_shift,
                  sample_shifted, sample_attacked)
from .policy import collect_demos, EnsemblePolicy
from .safety import CompetenceMonitor
from .sim import run_episode, CONFIGS

SCENARIOS = {
    "nominal": sample_nominal,
    "mild_shift": sample_mild_shift,
    "shifted": sample_shifted,
    "attack_drift": lambda r: sample_attacked(r, "drift"),
    "attack_freeze": lambda r: sample_attacked(r, "freeze"),
    "attack_jump": lambda r: sample_attacked(r, "jump"),
}


def rollout_scores(policy, monitor, s):
    """Open policy rollout (no safety layer) collecting raw (dis, nov)."""
    p = s.start.copy()
    dis, nov = [], []
    for _ in range(HORIZON):
        a, d, n = policy.act(observation(p, s))
        dis.append(d); nov.append(n)
        p = p + a * DT
    return dis, nov


def build_seed(seed, n_demo=250, n_scale=40, n_calib=120, target_rate=0.03):
    rng = np.random.default_rng(1000 + seed)
    X, Y = collect_demos(n_demo, rng)
    pol = EnsemblePolicy(seed=seed).fit(X, Y, rng)
    mon = CompetenceMonitor()
    D, N = [], []
    for _ in range(n_scale):
        d, n = rollout_scores(pol, mon, sample_nominal(rng))
        D += d; N += n
    mon.fit_scale(D, N)
    calib = []
    for _ in range(n_calib):
        d, n = rollout_scores(pol, mon, sample_nominal(rng))
        calib.append([mon.score(a, b) for a, b in zip(d, n)])
    mon.calibrate_episodes(calib, target_rate)
    return pol, mon


def evaluate_seed(seed, n_eval=100):
    pol, mon = build_seed(seed)
    out = {}
    traces = {}
    for sc_name, sampler in SCENARIOS.items():
        srng = np.random.default_rng(50_000 + seed * 100 + list(SCENARIOS).index(sc_name))
        scen = [sampler(srng) for _ in range(n_eval)]
        out[sc_name] = {}
        for cfg in CONFIGS:
            recs = []
            for i, s in enumerate(scen):
                r = np.random.default_rng(seed * 1_000_000 + i)   # same noise per config
                recs.append(run_episode(s, pol, mon, cfg, r, keep_trace=(i == 0 and seed == 0)))
            out[sc_name][cfg] = recs
            if seed == 0:
                traces[(sc_name, cfg)] = recs[0]
    return out, traces, mon.threshold


def summarize(seeds_out):
    """Per scenario/config: mean over seeds and 95% CI (t, df = seeds-1)."""
    from scipy import stats
    n_seeds = len(seeds_out)
    tcrit = stats.t.ppf(0.975, n_seeds - 1) if n_seeds > 1 else 0.0

    def ci(vals):
        v = np.asarray(vals, float)
        m = float(v.mean())
        h = float(tcrit * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        return {"mean": m, "ci95": h, "per_seed": [float(x) for x in v]}

    table = {}
    for sc in SCENARIOS:
        table[sc] = {}
        for cfg in CONFIGS:
            viol = [np.mean([r["violated"] for r in so[sc][cfg]]) for so in seeds_out]
            succ = [np.mean([r["success"] for r in so[sc][cfg]]) for so in seeds_out]
            clr = [np.mean([r["min_clearance"] for r in so[sc][cfg]]) for so in seeds_out]
            alarm = [np.mean([(r["first_alarm"] is not None) for r in so[sc][cfg]]) for so in seeds_out]
            trust = [np.mean([(r["first_trust_alarm"] is not None) for r in so[sc][cfg]]) for so in seeds_out]
            table[sc][cfg] = {"violation_rate": ci(viol), "success_rate": ci(succ),
                              "mean_min_clearance_m": ci(clr),
                              "monitor_alarm_rate": ci(alarm), "trust_alarm_rate": ci(trust)}

    # Monitor quality on the unprotected policy: nominal + shifted episodes.
    monitor = {}
    for shift in ["mild_shift", "shifted"]:
        aucs, leads, warned = [], [], []
        for so in seeds_out:
            recs = so["nominal"]["policy_only"] + so[shift]["policy_only"]
            y = [r["violated"] or not r["success"] for r in recs]
            sc = [CompetenceMonitor.episode_peak(r["scores"]) for r in recs]
            aucs.append(roc_auc_score(y, sc) if 0 < sum(y) < len(y) else np.nan)
            lv = [r["first_violation"] - r["first_alarm"] for r in recs
                  if r["violated"] and r["first_alarm"] is not None
                  and r["first_alarm"] <= r["first_violation"]]
            nv = sum(r["violated"] for r in recs)
            warned.append(len(lv) / nv if nv else np.nan)
            leads.append(np.median(lv) * DT if lv else np.nan)
        monitor[f"nominal_vs_{shift}"] = {
            "auroc": ci(aucs), "median_warning_s": ci(leads),
            "share_of_violations_warned_before": ci(warned)}
    return {"table": table, "monitor": monitor, "n_seeds": n_seeds}


def run_all(n_seeds=5, n_eval=100, out_dir="results"):
    seeds_out, thresholds, traces = [], [], None
    for seed in range(n_seeds):
        so, tr, thr = evaluate_seed(seed, n_eval)
        seeds_out.append(so)
        thresholds.append(thr)
        if seed == 0:
            traces = tr
        print(f"seed {seed} done", flush=True)
    summ = summarize(seeds_out)
    summ["n_eval_per_cell"] = n_eval
    summ["monitor_thresholds"] = thresholds
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summ, f, indent=2)
    # Example traces (seed 0, first scenario) for the demo page.
    ex = {f"{sc}|{cfg}": {"traj": r["traj"], "est": r["est"], "log": r["log"],
                          "violated": r["violated"], "success": r["success"],
                          "start": r["start"], "goal": r["goal"],
                          "zone_c": r["zone_c"], "zone_r": r["zone_r"]}
          for (sc, cfg), r in traces.items()}
    with open(f"{out_dir}/example_traces.json", "w") as f:
        json.dump(ex, f)
    return summ, seeds_out
