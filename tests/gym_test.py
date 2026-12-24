import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import sumo_rl


def test_api():
    env = gym.make(
        "sumo-rl-v0",
        num_seconds=100,
        use_gui=False,
        net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
    )
    env.reset()
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_reward_weights():
    def rollout(**kwargs):
        env = sumo_rl.SumoEnvironment(
            net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
            route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
            num_seconds=100,
            sumo_seed=42,
            single_agent=True,
            **kwargs,
        )
        env.reset()
        rewards = np.array([env.step(step % 2)[1] for step in range(20)])
        env.close()
        return rewards

    reward_fn = ["diff-waiting-time", "average-speed"]
    waiting_time, speed = (rollout(reward_fn=fn) for fn in reward_fn)
    weighted = rollout(reward_fn=reward_fn, reward_weights=[1, 0.1])
    np.testing.assert_allclose(weighted, waiting_time + 0.1 * speed, atol=1e-6)


if __name__ == "__main__":
    test_api()
    test_reward_weights()
