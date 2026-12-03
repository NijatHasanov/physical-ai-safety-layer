"""Reproduce all results: 5 seeds x 100 episodes per scenario and configuration.
Writes results/summary.json and results/example_traces.json (~15-20 min on a laptop CPU)."""
import argparse
from psl.experiment import run_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100)
    a = ap.parse_args()
    run_all(a.seeds, a.episodes, "results")
