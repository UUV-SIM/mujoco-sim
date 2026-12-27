"""Small free-water checks for independent CUDA worlds and graph replay."""
import numpy as np
import pytest
import warp as wp

from tools.vehicle_worlds import setup

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")


def advance(runner, count):
    for _ in range(count):
        runner.advance(1)
    wp.synchronize_device(runner.plant.device)


def body_state(plant):
    return plant.state.body_q.numpy()[plant.ids], plant.state.body_qd.numpy()[plant.ids]


@pytest.mark.slow
def test_world_reset_matches_fresh_counterfactual_and_does_not_change_peers():
    reset, _ = setup(3, 45, graph=False)
    fresh, _ = setup(3, 45, graph=False)
    seeds = np.array([710, 710, 710], np.int32)
    reset.seeds.assign(seeds)
    fresh.seeds.assign(seeds)
    advance(reset, 8)
    before_pose, before_velocity = body_state(reset.plant)
    reset.reset_world(1)
    wp.synchronize_device(reset.plant.device)
    after_pose, after_velocity = body_state(reset.plant)
    np.testing.assert_array_equal(after_pose[[0, 2]], before_pose[[0, 2]])
    np.testing.assert_array_equal(after_velocity[[0, 2]], before_velocity[[0, 2]])
    advance(reset, 24)
    advance(fresh, 24)
    position, velocity = body_state(reset.plant)
    expected_pos, expected_vel = body_state(fresh.plant)
    np.testing.assert_allclose(position[0], position[2], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(velocity[0], velocity[2], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(position[1], expected_pos[1], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(velocity[1], expected_vel[1], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(reset.plant.motors.rpm.numpy()[1], fresh.plant.motors.rpm.numpy()[1], atol=1.e-4)
    np.testing.assert_array_equal(reset.plant.ticks.numpy(), [32, 24, 32])
    reset.reset_world(0)
    wp.synchronize_device(reset.plant.device)
    np.testing.assert_array_equal(reset.plant.ticks.numpy(), [0, 24, 32])


@pytest.mark.slow
@pytest.mark.parametrize("graph_steps", [1, 2, 5])
def test_graph_and_regular_repeat_seeded_commands(graph_steps):
    captured, _ = setup(2, 731, graph_steps=graph_steps, graph=True)
    regular, _ = setup(2, 731, graph_steps=graph_steps, graph=False)
    for _ in range(25 // graph_steps):
        captured.advance()
        regular.advance()
    if 25 % graph_steps:
        captured.advance(25 % graph_steps)
        regular.advance(25 % graph_steps)
    for runner in (captured, regular):
        wp.synchronize_device(runner.plant.device)
    actual, actual_velocity = body_state(captured.plant)
    expected, expected_velocity = body_state(regular.plant)
    np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=0)
    np.testing.assert_allclose(actual_velocity, expected_velocity, atol=1.e-6, rtol=0)
    np.testing.assert_allclose(captured.plant.motors.rpm.numpy(), regular.plant.motors.rpm.numpy(), atol=1.e-4)
    np.testing.assert_array_equal(captured.plant.targets.numpy(), regular.plant.targets.numpy())
    np.testing.assert_array_equal(captured.plant.ticks.numpy(), [25, 25])
    assert not np.array_equal(captured.plant.targets.numpy()[0], captured.plant.targets.numpy()[1])


def test_per_world_current_does_not_change_other_worlds():
    runner, _ = setup(3, 17, graph=False)
    runner.seeds.assign(np.array([101, 101, 101], np.int32))
    current = np.zeros((3, 3), np.float32)
    current[2, 0] = .3
    runner.plant.hull.currents.assign(current)
    advance(runner, 24)
    position, velocity = body_state(runner.plant)
    np.testing.assert_allclose(position[0], position[1], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(velocity[0], velocity[1], rtol=0, atol=1.e-6)
    assert abs(float(velocity[2, 0] - velocity[0, 0])) > 1.e-5


@pytest.mark.slow
def test_cad_shared_schedule_matches_cpu_and_separate_reset(tmp_path):
    from tools.vehicle_worlds import run
    from tools.vehicle_worlds_cpu import run as cpu_run
    from tools.blue_world_check import compare

    config = dict(worlds=3, seed=731, graph_steps=5, profile="bluerov2_cad")
    result = run(tmp_path / "all", steps=43, **config)
    assert result["contact_points"] == [0]*3
    cpu = cpu_run(tmp_path / "cpu", 3, 43, 731, 0., tmp_path / "all", profile="bluerov2_cad")
    assert cpu["command_sha256"] == result["command_sha256"]
    assert all(x["position_error_m"] < .01 for x in cpu["endpoint_comparison"])
    run(tmp_path / "reset", steps=43, reset_world=1, reset_step=21, **config)
    run(tmp_path / "fresh", steps=22, **config)
    results = compare(tmp_path / "all", tmp_path / "reset", fresh=tmp_path / "fresh")
    assert all(r["within_limits"] for r in results)
    with pytest.raises(ValueError, match="fresh reference"):
        compare(tmp_path / "all", tmp_path / "reset")


@pytest.mark.slow
def test_assembled_batch_has_independent_arms_mounts_and_exact_initial_state():
    from tools.vehicle_worlds import setup_assemblies
    from uuv_mujoco.station_setup import Setup

    heavy = Setup("heavy", "arm", "off", False, "pool")
    scout = Setup("scout", "none", "ping360", True, "reef")
    groups = setup_assemblies([heavy, scout, heavy], [27, 30, 27], graph_steps=5, mounts=True)
    assert [indices for indices, _ in groups] == [(0, 2), (1,)]
    a, b = [runner for _, runner in groups]
    assert a.plant.motors.nu == 8 and b.plant.motors.nu == 3
    assert a.plant.mounts.has_dvl is False and b.plant.mounts.has_dvl is True
    single = setup_assemblies([heavy], [27], graph_steps=5, mounts=True)[0][1]
    for runner in (a, single):
        assert runner.plant.device.is_cuda
        np.testing.assert_array_equal(runner.plant.ticks.numpy(), 0)
        np.testing.assert_allclose(runner.plant.state.joint_q.numpy()[:3], [-3.25, 0, -2])
        runner.plant.payload.command(0, [.15, -.1, .05, .08], pwm=1100)
    a.plant.payload.command(1, [-.1, .2, -.1, .05], pwm=1900)
    for _ in range(9):
        for runner in (a, single, b):
            runner.advance()
    for arr in ("qpos", "qvel", "ctrl"):
        np.testing.assert_allclose(getattr(a.plant.data, arr).numpy()[0],
                                   getattr(single.plant.data, arr).numpy()[0], atol=2.e-5)
    np.testing.assert_allclose(a.plant.mount_samples.numpy()[:12],
                               single.plant.mount_samples.numpy(), atol=3.e-5)
    np.testing.assert_array_equal(a.plant.mount_samples.numpy().reshape(-1, 12)[:, 3:6], 0.)
    assert np.linalg.norm(b.plant.mount_samples.numpy()[3:6]) > 0.
    assert not np.allclose(a.plant.data.ctrl.numpy()[0, 8:], a.plant.data.ctrl.numpy()[1, 8:])
    a.reset_world(1)
    for _ in range(7):
        a.advance()
        single.advance()
    np.testing.assert_array_equal(a.plant.ticks.numpy(), [80, 35])
    np.testing.assert_allclose(a.plant.data.qvel.numpy()[0], single.plant.data.qvel.numpy()[0], atol=3.e-5)
    np.testing.assert_array_equal(a.plant.data.ctrl.numpy()[1, 8:], 0)
    assert np.any(a.plant.data.ctrl.numpy()[0, 8:] != 0)
    a.check()
    b.check()
    single.check()


def test_masked_reset_preserves_other_worlds_solved_contacts_and_reports_overflow():
    runner, _ = setup(2, 73, graph=False)
    p = runner.plant
    # MJWarp stores a global valid prefix shared by all worlds. A masked
    # reset invalidates selected entries without compacting the prefix.
    p.data.nacon.assign(np.array([2], np.int32))
    p.data.contact.worldid[:2].assign(np.array([0, 1], np.int32))
    p.data.contact.dim[:2].assign(np.array([3, 3], np.int32))
    runner.reset_world(0)
    assert p.data.nacon.numpy()[0] == 2
    np.testing.assert_array_equal(p.data.contact.worldid.numpy()[:2], [-1, 1])
    p.errors.assign(np.array([0, 1], np.int32))
    with pytest.raises(RuntimeError, match="capacity"):
        runner.check()
    runner.reset_world(1)
    runner.check()


@pytest.mark.slow
def test_world_observers_match_single_cuda_with_independent_clocks_and_noise():
    from tools.ut27_matrix import compare_sensors, run_case
    from tools.vehicle_worlds import setup_assemblies
    from uuv_mujoco.station_setup import Setup

    config = Setup("heavy", "arm", "echo", True, "pool")
    steps, seed = 280, 27
    single = run_case(config, "cuda", steps, seed, sensors=True)
    names = single["motor_names"]
    order = [names.index(m) for m in single["actuators"] if m in names]
    schedule = np.random.default_rng(seed).uniform(-.5, .5, (steps // 20, len(names)))[:, order]
    delivered = [{name: [] for name in single["sensors"]} for _ in range(3)]

    def receive(index, name, packet):
        delivered[index][name].append(packet)

    groups = setup_assemblies([config] * 3, [seed, seed, seed+1], graph_steps=5, observe=receive,
                              scene_seed=seed, commands=[schedule]*3)
    runner = groups[0][1]
    try:
        for world in range(3):
            runner.plant.payload.command(world, [.1, -.1, .1, .1], pwm=1100)
        for i in range(steps // 5):
            if i == 7:
                runner.reset_world(1)
                for packets in delivered[1].values():
                    packets.clear()
                runner.plant.payload.command(1, [.1, -.1, .1, .1], pwm=1100)
            runner.advance()
        runner.check()
        np.testing.assert_array_equal(runner.plant.ticks.numpy(), [280, 245, 280])
        states = {key: getattr(runner.plant.data, key).numpy().astype(float) for key in ("qpos", "qvel", "ctrl")}
        for world, index in enumerate((279, 244, 279)):
            runner.observers.overlay_visuals(world, states["qpos"][world], states["qvel"][world])
            for key, values in states.items():
                np.testing.assert_allclose(values[world], single[key][index], atol=2.e-5)
            expected = np.asarray(single["rpm"][index])[order]
            np.testing.assert_allclose(runner.plant.motors.rpm.numpy()[world], expected, atol=1.e-5)
        metrics = compare_sensors(single["sensors"], delivered[0])
        assert metrics["echo"]["count"] == 1 and metrics["echo"]["jpeg"] == 0
        assert metrics["imu"]["gyro_rad_s"] < 1.e-5
        assert metrics["bar30"]["pressure_pa"] < 1.e-4
        assert metrics["dvl"]["velocity_frd_m_s"] < 1.e-5
        for sensor in ("imu", "bar30", "dvl", "echo", "tool"):
            assert delivered[1][sensor][0] == delivered[0][sensor][0]
        assert delivered[0]["imu"][0] != delivered[2]["imu"][0]
    finally:
        runner.close()
