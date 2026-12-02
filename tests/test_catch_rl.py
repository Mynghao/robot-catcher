import numpy as np
import pytest
import torch

from catcher.catch.arm import Arm, ArmSim
from catcher.catch.episode import Method, Throw, run_episode
from catcher.catch.obstacles import ArmShape
from catcher.catch.rl import ActorCritic, CatchEnv, Policy, PPOConfig, Throws, TorchArm, ppo_iteration
from catcher.mujoco_scene import Q_READY, build_model

GRAVITY = np.array([0.0, 0.0, -9.81])


@pytest.fixture(scope="module")
def arm():
    return Arm(build_model())


def lobs(count: int = 6, steps: int = 201):
    """Balls dropping onto points in front of the robot, with the true path as the prediction and a spread that grows with the lead."""
    rng, t = np.random.default_rng(0), np.arange(steps) * 0.01
    truth, ends, windows, mean, std = [], [], [], [], []
    for _ in range(count):
        land = np.array([rng.uniform(0.4, 0.7), rng.uniform(-0.3, 0.3), 0.5])
        velocity = np.array([rng.uniform(-1.0, 0.0), rng.uniform(-0.3, 0.3), 3.0])
        path = land + np.outer(t - 1.0, velocity + GRAVITY * 1.0) + 0.5 * np.outer((t - 1.0) ** 2, GRAVITY)
        truth.append(path)
        ends.append(120)
        steps_seen = np.arange(9, 115, 5)
        windows.append(steps_seen)
        ahead = steps_seen[:, None] + 2 * np.arange(1, 101)[None]
        mean.append(path[np.minimum(ahead, steps - 1)])
        std.append(np.broadcast_to((0.002 * np.arange(1, 101))[None, :, None], (len(steps_seen), 100, 3)))
    return truth, ends, windows, mean, std


def as_throws(truth, ends, windows, mean, std) -> Throws:
    t = lambda x, kind: torch.as_tensor(np.asarray(x), dtype=kind)  # noqa: E731
    counts = [len(w) for w in windows]
    return Throws(truth=t(np.stack(truth), torch.float32), end_step=t(ends, torch.long), room=torch.full((len(ends),), -1),
                  first=t(np.concatenate([[0], np.cumsum(counts)[:-1]]), torch.long), updates=t(counts, torch.long),
                  window_step=t(np.concatenate(windows), torch.long), mean=t(np.concatenate(mean), torch.float16), std=t(np.concatenate(std), torch.float16))


def test_torch_arm_is_the_arm(arm):
    shape = ArmShape(arm)
    q = np.random.default_rng(1).uniform(0.9 * arm.lower, 0.9 * arm.upper, size=(16, 7))
    mouth, axis, origins = TorchArm(arm, shape, "cpu").kinematics(torch.as_tensor(q, dtype=torch.float32))
    expected = arm.kinematics(q, jacobian=False)
    for got, want in zip((mouth, axis, origins), expected):
        assert np.allclose(got.numpy(), want, atol=1e-5)
    assert np.allclose(TorchArm(arm, shape, "cpu").spheres(mouth, origins).numpy(), shape.spheres(q), atol=1e-5)


def test_env_rewards_a_catch_and_ends_the_throw(arm):
    data = lobs()
    throws = as_throws(*data)
    env = CatchEnv(throws, arm, ArmShape(arm), num_envs=len(throws.truth), sigma="own", seed=0)
    env.throw[:] = torch.arange(env.n)  # one arm per throw
    actor, critic = env.observe()
    assert actor.shape == (env.n, env.actor_dim) and critic.shape == (env.n, env.critic_dim) and torch.isfinite(critic).all()
    # Send each arm to the pose that catches its ball, as fast as it may go; every one should catch.
    target = np.stack([arm.solve_ik(path[100][None], np.array([[0.0, 0.0, 1.0]]), Q_READY)[0][0] for path in data[0]])
    caught, total = torch.zeros(env.n, dtype=torch.bool), torch.zeros(env.n)
    live = torch.ones(env.n, dtype=torch.bool)
    for _ in range(60):
        error = torch.as_tensor(target, dtype=torch.float32) - env.q
        reward, done, _ = env.step((4.0 * error / env.arm.speed).clamp(-1, 1))
        caught |= live & done & (reward > 5.0)
        total += reward * live
        live &= ~done
    assert caught.all() and not live.any() and (total > 9.0).all()
    assert env.counts["caught"] == env.n
    # Doing nothing catches nothing and earns next to nothing.
    idle = CatchEnv(throws, arm, ArmShape(arm), num_envs=6, sigma="none", seed=1)
    rewards = torch.stack([idle.step(torch.zeros(6, 7))[0] for _ in range(60)])
    assert idle.counts["caught"] == 0 and rewards.max() < 1.0


def test_ppo_step_runs_and_a_policy_plays_in_the_test(arm, tmp_path):
    throws = as_throws(*lobs())
    shape = ArmShape(arm)
    for sigma in ("none", "shuffled"):
        env = CatchEnv(throws, arm, shape, num_envs=32, sigma=sigma)
        model = ActorCritic(env.actor_dim, env.critic_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = [p.detach().clone() for p in model.actor.parameters()]
        info, obs = ppo_iteration(env, model, optimizer, PPOConfig(steps=8))
        assert np.isfinite(info["reward"]) and any(not torch.equal(a, b) for a, b in zip(before, model.actor.parameters()))
        torch.save({"model": model.state_dict(), "iteration": 1, "sigma": sigma, "actor_dim": env.actor_dim, "critic_dim": env.critic_dim, "clock": "elapsed"},
                   tmp_path / "policy.pt")
        policy = Policy(tmp_path / "policy.pt", arm, shape)
        truth, ends, windows, mean, std = lobs(1)
        throw = Throw(truth=truth[0], length=len(truth[0]), end_step=ends[0], window_step=windows[0], mean=mean[0].astype(np.float16),
                      std=std[0].astype(np.float16), key=("made", 0, 0))
        result = run_episode(throw, Method("policy", "mean", planner="policy"), ArmSim(build_model()), arm, shape=shape, policy=policy)
        assert np.isfinite(result["closest"]) and result["saturated"] < 0.2
        # What the policy is shown in the test is what it was shown in training: same size, and the same numbers at the start.
        env = CatchEnv(throws, arm, shape, num_envs=1, sigma=sigma)  # a fresh arm, at rest in the ready pose
        env.throw[:] = 0
        shown = env.observe()[0][0]
        policy.reset()
        policy.act(throw, -1, 0.0, Q_READY, np.zeros(7), truth[0][0], shape, None)
        assert torch.allclose(policy.shown[0], shown, atol=1e-4)
        # ... and once predictions have arrived (the arm still at rest where it started).
        env.tick[:] = 20
        shown = env.observe()[0][0]
        policy.reset()  # no last action, as in the fresh arm
        policy.act(throw, int(np.searchsorted(windows[0], 40, side="right")) - 1, 0.4, Q_READY, np.zeros(7), truth[0][40], shape, None)
        assert torch.allclose(policy.shown[0][:71], shown[:71], atol=2e-3)  # all but the spreads, which "shuffled" takes from elsewhere
        assert sigma == "shuffled" or torch.allclose(policy.shown[0], shown, atol=2e-3)


def test_the_spread_of_actions_stays_bounded():
    import math

    from catcher.catch.rl import SPREAD, ActorCritic

    model = ActorCritic(8, 9)
    assert torch.allclose(model.spread(), torch.full((7,), SPREAD[1]))
    with torch.no_grad():
        model.log_std.fill_(math.log(3000.0))  # as an unbounded run left it
    assert torch.allclose(model.spread(), torch.full((7,), SPREAD[1]))
    assert torch.allclose(model.distribution(torch.zeros(2, 8)).stddev, torch.full((2, 7), SPREAD[1]))


def test_the_policy_is_not_told_when_the_episode_ends(arm):
    """An episode ends just after the ball's last real chance of a catch, so its time left is a
    fact about the true future: for the critic, not for the policy."""
    throws = as_throws(*lobs())
    env = CatchEnv(throws, arm, ArmShape(arm), num_envs=4, sigma="own")
    env.tick[:] = 20
    actor, critic = env.observe()
    throws.end_step -= 30
    actor_after, critic_after = env.observe()
    assert torch.equal(actor, actor_after) and not torch.equal(critic, critic_after)
