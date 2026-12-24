from pettingzoo.test import api_test, parallel_api_test

import sumo_rl


def test_api():
    env = sumo_rl.env(
        net_file="sumo_rl/nets/4x4-Lucas/4x4.net.xml",
        route_file="sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml",
        out_csv_name="outputs/4x4grid/test",
        use_gui=False,
        num_seconds=100,
    )
    api_test(env)
    env.close()


def test_parallel_api():
    env = sumo_rl.parallel_env(
        net_file="sumo_rl/nets/4x4-Lucas/4x4.net.xml",
        route_file="sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml",
        out_csv_name="outputs/4x4grid/test",
        use_gui=False,
        num_seconds=100,
    )
    parallel_api_test(env, num_cycles=10)
    env.close()


def test_agent_infos():
    env = sumo_rl.env(
        net_file="sumo_rl/nets/4x4-Lucas/4x4.net.xml",
        route_file="sumo_rl/nets/4x4-Lucas/4x4c1c2c1c2.rou.xml",
        num_seconds=100,
    )
    env.reset()
    for agent in env.agents:
        keys = {key for key in env.infos[agent] if not key.startswith("system")}
        assert keys == {f"{agent}_stopped", f"{agent}_accumulated_waiting_time", f"{agent}_average_speed"}
    env.close()


if __name__ == "__main__":
    test_api()
    test_parallel_api()
    test_agent_infos()
