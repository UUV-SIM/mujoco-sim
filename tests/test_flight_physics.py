"""Shared native input and PWM contract regressions."""
import numpy as np
import pytest
from sim.runtime.sitl_servo_pwm import packet_commands_from_pwm, sitl_pwm_to_norm


def test_pwm_neutral_saturation_and_invalid_sentinels():
    assert sitl_pwm_to_norm(1500) == 0
    assert sitl_pwm_to_norm(0) == 0
    assert sitl_pwm_to_norm(65535) == 0
    assert sitl_pwm_to_norm(2000) == 1
    assert sitl_pwm_to_norm(1000) == -1
    values = packet_commands_from_pwm(all_thruster_names=['a', 'b'], raw_map=['a', 'b'],
                                      servo_signs=[1, -1], pwm_values=[1700])
    assert values == {'a': .5, 'b': 0}


def test_rotating_imu_lever_arm():
    from bridge.rigid_sensors import BodyMotion, SensorMounts
    motion = BodyMotion(0., [0, 0, 0], [1, 0, 0, 0], [0, 0, 0],
                        [0, 0, 2], [0, 0, 0], [0, 0, 0], [0, 0, -9.81])
    mounts = SensorMounts(np.array([.058, -.021, 0]), np.zeros(3), np.zeros(3))
    sample = mounts.observe(motion)
    assert sample.specific_force_body == pytest.approx([-.232, .084, 9.81])
