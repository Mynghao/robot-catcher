"""Train a catching policy with PPO (catcher/catch/rl.py).

    python scripts/train_catch_ppo.py --throws outputs/catch/ppo_throws.npz --sigma own --out outputs/catch/ppo/own_seed0

--sigma is what the policy is told of the predictor's uncertainty: "none" (the mean alone), "own"
(the mean and its standard deviations) or "shuffled" (the mean and another throw's standard
deviations, as a control). Everything else is the same for the three. Writes <out>/policy.pt every
--save-every iterations and at the end, and <out>/log.jsonl; --resume carries on from policy.pt,
and --hours stops in time for a job's limit.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from catcher.catch.arm import Arm
from catcher.catch.obstacles import ArmShape
from catcher.catch.rl import SIGMAS, ActorCritic, CatchEnv, PPOConfig, load_throws, ppo_iteration


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--throws", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", choices=SIGMAS, default="none")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first n throws")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--print-every", type=int, default=50)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this long (0: no limit)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    throws = load_throws(args.throws, args.device, args.limit)
    arm = Arm()
    env = CatchEnv(throws, arm, ArmShape(arm), args.envs, sigma=args.sigma, seed=args.seed)
    model = ActorCritic(env.actor_dim, env.critic_dim).to(args.device)
    cfg = PPOConfig()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    first = 0
    if args.resume and (out / "policy.pt").exists():
        saved = torch.load(out / "policy.pt", map_location=args.device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["iteration"]
    print(f"{len(throws.truth)} throws, {0 if throws.fields is None else len(throws.fields)} rooms with surfaces; "
          f"{args.envs} arms on {args.device}; sigma {args.sigma}; from iteration {first}", flush=True)

    def save(iteration: int) -> None:
        partial = out / "policy.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration, "sigma": args.sigma,
                    "actor_dim": env.actor_dim, "critic_dim": env.critic_dim, "clock": "elapsed", "seed": args.seed, "throws": str(args.throws)}, partial)
        partial.replace(out / "policy.pt")

    started, obs, iteration = time.time(), None, first
    for iteration in range(first + 1, args.iterations + 1):
        info, obs = ppo_iteration(env, model, optimizer, cfg, obs)
        if iteration % args.print_every == 0:
            counts, episodes = env.counts, max(env.counts["episodes"], 1)
            line = {"iteration": iteration, "hours": round((time.time() - started) / 3600, 3), **{k: round(v, 5) for k, v in info.items()},
                    "episodes": counts["episodes"], **{k: round(counts[k] / episodes, 4) for k in ("caught", "touched", "blocked")}}
            env.counts = {key: 0 for key in counts}
            print(json.dumps(line), flush=True)
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
        if iteration % args.save_every == 0:
            save(iteration)
        if args.hours and time.time() - started > 3600 * args.hours:
            print(f"out of time at iteration {iteration}", flush=True)
            break
    save(iteration)
    print("done" if iteration >= args.iterations else "PAUSED", flush=True)


if __name__ == "__main__":
    main()
