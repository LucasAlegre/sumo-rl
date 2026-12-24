import gymnasium as gym
import sumolib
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


def test_out_lanes():
    net_file = "sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.net.xml"
    env = sumo_rl.SumoEnvironment(
        net_file=net_file,
        route_file="sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.rou.xml",
    )
    for tls in sumolib.net.readNet(net_file).getTrafficLights():
        expected = {out_lane.getID() for _, out_lane, _ in tls.getConnections()}
        assert sorted(env.traffic_signals[tls.getID()].out_lanes) == sorted(expected)
    env.close()


def test_out_lanes_order():
    env = sumo_rl.SumoEnvironment(
        net_file="sumo_rl/nets/single-intersection/single-intersection.net.xml",
        route_file="sumo_rl/nets/single-intersection/single-intersection.rou.xml",
    )
    assert env.traffic_signals["t"].out_lanes == ["t_s_0", "t_s_1", "t_e_0", "t_e_1"]
    env.close()


if __name__ == "__main__":
    test_api()
    test_out_lanes()
    test_out_lanes_order()
