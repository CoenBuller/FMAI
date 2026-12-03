"""Zero-shot scaling test: every checkpoint of a run, trained with NUM_AGENTS agents, is rolled out without any
retraining on environments with other numbers of agents (--n-agents). This works because the policy shares its
parameters over the agents and an agent's observation does not depend on how many agents there are. Every model
sees the same environments per number of agents (fixed seed, deterministic policy, full MAX_STEPS); the metrics are
the ones of the normal evaluation (train.evaluate, spec-independent robustness), as mean +/- std over seeds.

    PYTHONPATH=src python -m experiments.scaling --results results/navigation --run-id <run_id> --n-agents 2 4 6 8

Finds the run like analyze.py (--results + --run-id, or --traces). Writes scaling.png and scaling.csv into
<results>/comparison/<run_id> (or --out).

Only redraw the figure from an existing scaling.csv (no rollouts, no checkpoints needed):

    PYTHONPATH=src python -m experiments.scaling --results results/navigation --run-id <run_id> --n-agents 2 4 6 8 --from-csv
"""
import argparse, csv, dataclasses, json, textwrap
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config
from environment.environment import make_env
from fmai.agents import Agent
from fmai.train import evaluate
from fmai.sfo import build_spec
from fmai.utils import option_label, option_color, OPTION_ORDER, agents_dir
from experiments.analyze import add_run_args, run_folders

METRICS = [("success_rate", "Success (all agents at goal at the end)"), ("pass_rate", "Pass rate (ρ ≥ 0)"),
           ("agent_pass_rate", "Per-agent pass rate"),
           ("return_mean", "Eval return (native)"), ("violation_rate", "Safety violation rate"),
           ("collision_steps", "Collisions per episode"), ("zone_entry_rate", "Zone entry rate")]


def zero_shot(cfg_dict, ckpt, n_agents, episodes, seed, device):
    """Roll out the policy in `ckpt` on `episodes` envs with `n_agents` agents -> (cfg, evaluate() dict)."""
    fields = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in cfg_dict.items() if k in fields})
    cfg.ACTIVATION = {"ReLu": "ReLU"}.get(cfg.ACTIVATION, cfg.ACTIVATION)   # runs from before the yaml fix
    trained = cfg.NUM_AGENTS
    cfg.NUM_AGENTS, cfg.DEVICE, cfg.EVAL_EPISODES = n_agents, device, episodes
    env = make_env(cfg, num_envs=episodes, seed=seed, spec=None, mode="none")
    agent = Agent()
    agent.make_agent(env=env, cfg=cfg)                                   # the critic is built for n_agents but unused
    agent.policy.load_state_dict(torch.load(ckpt, map_location=device)["policy"])
    cfg.NUM_AGENTS = trained                                             # keep the label/title on the trained setting
    spec = build_spec(cfg)[0] if cfg.SCENARIO == "flocking" else None     # as in training: flocking spec, else sfo_rho
    return cfg, evaluate(env, agent, spec, cfg, training_episode=0)


TITLE_SIZE = 24        # panel titles (2x the matplotlib default of 12)
SUPTITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 15
LEGEND_SIZE = 15


def plot(stats, trained, ns, episodes, out_path):
    """stats[label] = (metrics, {n: (mean dict, std dict, seeds)}) -> scaling.png (all text bold)"""
    with plt.rc_context({"font.weight": "bold", "axes.titleweight": "bold", "axes.labelweight": "bold",
                         "figure.titleweight": "bold"}):
        _plot(stats, trained, ns, episodes, out_path)


def _plot(stats, trained, ns, episodes, out_path):
    labels = sorted(stats, key=lambda l: OPTION_ORDER.index(l) if l in OPTION_ORDER else 99)
    metrics = next(iter(stats.values()))[0]
    fig, axes = plt.subplots(2, 4, figsize=(22, 10), sharex=True)
    for label in labels:
        per_n = stats[label][1]
        seeds = per_n[ns[0]][2]
        for ax, (key, name) in zip(axes.flat, metrics):
            m = np.array([per_n[n][0][key] for n in ns])
            s = np.array([per_n[n][1][key] for n in ns])
            ax.plot(ns, m, "o-", color=option_color(label), lw=2.5, ms=8, label=f"{label} ({seeds} seeds)")
            ax.fill_between(ns, m - s, m + s, color=option_color(label), alpha=0.15, lw=0)
            ax.set_title(textwrap.fill(name, 24), fontsize=TITLE_SIZE)
    for ax in axes.flat[:len(metrics)]:
        for t in trained:
            ax.axvline(t, color="gray", ls="--", lw=1)                   # the number of agents it was trained on
        ax.grid(True, alpha=0.3)
        ax.set_xticks(ns)
        ax.tick_params(labelsize=TICK_SIZE)
    spare = axes.flat[len(metrics):]                                     # unused panels (bottom right)
    for ax in spare:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("Number of agents at test time", fontsize=LABEL_SIZE)
    handles, names = axes[0, 0].get_legend_handles_labels()
    if len(spare):
        spare[-1].legend(handles, names, loc="center", fontsize=LEGEND_SIZE * 1.3)
    else:
        axes[0, 0].legend(fontsize=LEGEND_SIZE)
    fig.suptitle(f"IPPO | zero-shot scaling (trained on {', '.join(map(str, sorted(trained)))} agents, dashed) | "
                 f"mean ± std over seeds | {episodes} episodes per point (same envs)", fontsize=SUPTITLE_SIZE)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def from_csv(path, ns):
    """Read scaling.csv back into the stats plot() takes."""
    stats, trained = {}, set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["test_agents"])
            if n not in ns:
                continue
            metrics = [(k, name) for k, name in METRICS if f"{k}_mean" in r]
            trained.update(int(t) for t in r["trained_agents"].split("/"))
            entry = stats.setdefault(r["option"], (metrics, {}))
            entry[1][n] = ({k: float(r[f"{k}_mean"]) for k, _ in metrics},
                           {k: float(r[f"{k}_std"]) for k, _ in metrics}, int(r["seeds"]))
    return stats, trained


def main():
    p = argparse.ArgumentParser(prog="scaling")
    add_run_args(p)
    p.add_argument("--n-agents", type=int, nargs="+", required=True, help="numbers of agents to test on")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=12345, help="env seed, the same for every model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--from-csv", action="store_true", help="only redraw scaling.png from the existing scaling.csv")
    a = p.parse_args()
    trace_dirs, out_dir = run_folders(p, a)
    ns = list(a.n_agents)

    if a.from_csv:
        stats, trained = from_csv(out_dir / "scaling.csv", ns)
        if not stats:
            raise SystemExit(f"[scaling] no rows for {ns} agents in {out_dir / 'scaling.csv'}")
        plot(stats, trained, ns, a.episodes, out_dir / "scaling.png")
        print(f"[scaling] redrew {out_dir / 'scaling.png'} from scaling.csv")
        return

    res, trained = {}, set()                                   # res[label][n] = [info per seed]
    for js in sorted(js for d in trace_dirs for js in d.glob("*.json")):
        ckpt = agents_dir(js.parent) / js.with_suffix(".pt").name
        if not ckpt.exists():
            print(f"[scaling] no checkpoint for {js.name}, skipped")
            continue
        cfg_dict = json.load(open(js))["config"]
        for n in ns:
            cfg, info = zero_shot(cfg_dict, ckpt, n, a.episodes, a.seed, a.device)
            res.setdefault(option_label(cfg), {}).setdefault(n, []).append(info)
            print(f"[scaling] {js.stem} (trained on {cfg.NUM_AGENTS}) -> {n} agents: "
                  f"success {info['success_rate']:.2f}, pass {info['pass_rate']:.2f}, return {info['return_mean']:.2f}")
        trained.add(cfg.NUM_AGENTS)
    if not res:
        raise SystemExit("[scaling] nothing to test")

    metrics = [(k, name) for k, name in METRICS if k in next(iter(next(iter(res.values())).values()))[0]]
    stats, rows = {}, []
    for label, per_n in res.items():
        stats[label] = (metrics, {n: ({k: float(np.mean([i[k] for i in infos])) for k, _ in metrics},
                                      {k: float(np.std([i[k] for i in infos])) for k, _ in metrics}, len(infos))
                                  for n, infos in per_n.items()})
        for n in ns:
            infos = per_n[n]
            rows.append({"option": label, "trained_agents": "/".join(map(str, sorted(trained))), "test_agents": n,
                         "seeds": len(infos),
                         **{f"{k}_{st}": round(float(f([i[k] for i in infos])), 4)
                            for k, _ in metrics for st, f in (("mean", np.mean), ("std", np.std))}})
    plot(stats, trained, ns, a.episodes, out_dir / "scaling.png")

    with open(out_dir / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[scaling] wrote {out_dir / 'scaling.png'} and scaling.csv")


if __name__ == "__main__":
    main()
