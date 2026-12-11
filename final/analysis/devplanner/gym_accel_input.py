"""Acceleration-input mode for f1tenth_gym WITHOUT modifying the gym source.

f1tenth_gym's env.step() takes [steering angle, speed] per agent; inside
RaceCar.update_pose() the module-level `pid()` turns the speed command into an
acceleration (and the steering command into a steering rate). This helper wraps
update_pose() of selected agents so that, for those agents only, the second action
value is used as the longitudinal acceleration [m/s^2] directly:

    from gym_accel_input import enable_accel_input
    enable_accel_input(env, agent_idx=0)
    env.step(np.array([[steer, accel]]))         # agent 0: second value = acceleration

Everything else is the original gym code path: steering delay buffer, steering-rate
P control (pid's steering part), the dynamics' own limits (accl_constraints: a_max,
v_switch, v_min/v_max), RK4/Euler integration, LiDAR scan and collision checks.
Implementation: during that agent's update_pose() call the module global
`base_classes.pid` is temporarily swapped for a version that returns the given
acceleration; it is restored right after (also on exceptions).
"""
import f110_gym.envs.base_classes as _bc


def enable_accel_input(env, agent_idx=0, allow_reverse=False):
    sim = env.unwrapped.sim if hasattr(env, 'unwrapped') else env.sim
    agent = sim.agents[agent_idx]
    if getattr(agent, '_accel_input', False):
        return agent
    orig_update_pose = agent.update_pose

    def update_pose_accel(raw_steer, accel):
        pid_orig = _bc.pid
        accel = float(accel)

        def pid_accel(speed, steer, current_speed, current_steer, max_sv, max_a, max_v, min_v):
            # steering part of the original controller (speed target = current speed -> its accel = 0)
            _, sv = pid_orig(current_speed, steer, current_speed, current_steer, max_sv, max_a, max_v, min_v)
            a = accel
            if not allow_reverse and current_speed <= 0.0 and a < 0.0:
                a = 0.0                    # braking at standstill must not start reversing
            return a, sv

        _bc.pid = pid_accel
        try:
            return orig_update_pose(raw_steer, accel)
        finally:
            _bc.pid = pid_orig

    agent.update_pose = update_pose_accel
    agent._accel_input = True
    return agent
