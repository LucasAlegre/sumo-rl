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


def test_encode():
    env = sumo_rl.SumoEnvironment(
        net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
        num_seconds=100,
    )
    state = np.array([0, 1, 1, 0.0, 0.04, 0.35, 1.0, 0.5, 0.0, 0.25, 0.99], dtype=np.float32)
    assert env.encode(state, env.ts_ids[0]) == (1, 1, 0, 0, 3, 9, 5, 0, 2, 9)
    env.close()


if __name__ == "__main__":
    test_api()
    test_encode()
