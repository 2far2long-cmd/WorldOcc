"""numba-JIT iLQR for the ego planner.

The numpy solver (tools/ilqr/lqr_solver.py) spends ~79 ms/step on Python/numpy
per-op overhead across the 60-step sequential recurrences (forward dynamics,
backward Riccati, policy update).  This module JIT-compiles those loops with
numba so they run at native speed, keeping the exact float64 math and warm
start so the closed-loop metrics do not regress.

The warm start (the velocity/curvature least-squares fits) is still computed
with numpy (a fixed ~15 ms); the iterative refinement is fully numba-JIT.
"""
import numpy as np
from numba import njit

# JIT with the on-disk cache enabled so repeated training/eval processes skip
# the re-compilation (a fresh eval used to spend several minutes re-JIT-ing the
# solver under load).  If a deployment exposes the repo through a mounted path
# Numba cannot cache-locate, set cache=False.

@njit(cache=True)
def _principal(a):
    return np.mod(a + np.pi, 2.0 * np.pi) - np.pi


@njit(cache=True)
def _dynamics(state, u, dt, L, a_max, p_max, d_max):
    x, y, h, v, d = state
    a = max(-a_max, min(a_max, u[0]))
    p = max(-p_max, min(p_max, u[1]))
    h_next = _principal(h + v * np.tan(d) / L * dt)
    d_next = max(-d_max, min(d_max, d + p * dt))
    p_app = (d_next - d) / dt
    ns = np.zeros(5)
    ns[0] = x + v * np.cos(h) * dt
    ns[1] = y + v * np.sin(h) * dt
    ns[2] = h_next
    ns[3] = v + a * dt
    ns[4] = d_next
    return ns, np.array([a, p_app])


@njit(cache=True)
def _jacobian(state, dt, L, v_lin_min):
    x, y, h, v, d = state
    if -v_lin_min <= v <= v_lin_min:
        v = v_lin_min if v >= 0.0 else -v_lin_min
    A = np.eye(5)
    A[0, 2] = -v * np.sin(h) * dt
    A[0, 3] = np.cos(h) * dt
    A[1, 2] = v * np.cos(h) * dt
    A[1, 3] = np.sin(h) * dt
    A[2, 3] = np.tan(d) / L * dt
    A[2, 4] = v * dt / (L * np.cos(d) ** 2)
    B = np.zeros((5, 2))
    B[3, 0] = dt
    B[4, 1] = dt
    return A, B


@njit(cache=True)
def _forward(state0, inputs, dt, L, a_max, p_max, d_max, v_lin_min):
    N = inputs.shape[0]
    states = np.zeros((N + 1, 5))
    states[0] = state0
    applied = np.zeros((N, 2))
    A_traj = np.zeros((N, 5, 5))
    B_traj = np.zeros((N, 5, 2))
    for k in range(N):
        ns, au = _dynamics(states[k], inputs[k], dt, L, a_max, p_max, d_max)
        states[k + 1] = ns
        applied[k] = au
        A_traj[k], B_traj[k] = _jacobian(states[k], dt, L, v_lin_min)
    return states, applied, A_traj, B_traj


@njit(cache=True)
def _inv22(M):
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return np.array([[M[1, 1] / det, -M[0, 1] / det],
                     [-M[1, 0] / det, M[0, 0] / det]])


@njit(cache=True)
def _backward(states, inputs, A_traj, B_traj, reference, Q, R, Qt, Rt):
    N = inputs.shape[0]
    error = states - reference
    error[:, 2] = _principal(error[:, 2])
    P = Q + Qt
    rho = Q @ error[-1]
    Ks = np.zeros((N, 2, 5))
    ks = np.zeros((N, 2))
    for i in range(N - 1, -1, -1):
        A = A_traj[i]
        B = B_traj[i]
        u = inputs[i]
        e = error[i]
        inv_term = _inv22(R + Rt + B.T @ P @ B)
        K = -inv_term @ B.T @ P @ A
        k = -inv_term @ (R @ u + B.T @ rho)
        a_cl = A + B @ K
        P_new = Q + Qt + K.T @ R @ K + K.T @ Rt @ K + a_cl.T @ P @ a_cl
        rho = (Q @ e + K.T @ R @ (k + u) + K.T @ Rt @ k
               + a_cl.T @ P @ B @ k + a_cl.T @ rho)
        P = P_new
        Ks[i] = K
        ks[i] = k
    return Ks, ks


@njit(cache=True)
def _update(states, inputs, Ks, ks, dt, L, a_max, p_max, d_max):
    N = inputs.shape[0]
    next_inputs = np.zeros_like(inputs)
    delta = np.zeros(5)
    for i in range(N):
        du = Ks[i] @ delta + ks[i]
        u_pert = inputs[i] + du
        s_pert = states[i] + delta
        s_pert[2] = _principal(s_pert[2])
        s_next, u_app = _dynamics(s_pert, u_pert, dt, L, a_max, p_max, d_max)
        delta = s_next - states[i + 1]
        delta[2] = _principal(delta[2])
        next_inputs[i] = u_app
    return next_inputs


@njit(cache=True)
def _solve_iter(state0, warm_inputs, reference, dt, L,
                Q, R, Qt, Rt, a_max, p_max, d_max, v_lin_min,
                max_iters, conv):
    """Iterative iLQR refinement from the warm-start inputs."""
    states, inputs, A_traj, B_traj = _forward(
        state0, warm_inputs, dt, L, a_max, p_max, d_max, v_lin_min)
    for _ in range(max_iters):
        Ks, ks = _backward(states, inputs, A_traj, B_traj, reference, Q, R, Qt, Rt)
        next_inputs = _update(states, inputs, Ks, ks, dt, L, a_max, p_max, d_max)
        if np.linalg.norm(next_inputs - inputs) < conv:
            return next_inputs
        inputs = next_inputs
        states, inputs, A_traj, B_traj = _forward(
            state0, inputs, dt, L, a_max, p_max, d_max, v_lin_min)
    return inputs


class NumbaILQRSolver:
    """Drop-in for ``ILQRSolver`` — warm start in numpy, iterations JIT'd."""

    def __init__(self, dt=None, wheelbase=None,
                 state_cost=None, input_cost=None,
                 state_trust=None, input_trust=None,
                 max_iters=None, conv_threshold=None,
                 max_acceleration=None, max_steering_angle=None,
                 max_steering_angle_rate=None, min_velocity_linearization=None,
                 horizon=None):
        from .ilqr.lqr import solver_params
        sp = solver_params
        self.dt = float(dt if dt is not None else sp.discretization_time)
        self.L = float(wheelbase if wheelbase is not None else sp.wheelbase)
        self.horizon = horizon
        self.max_iters = int(max_iters if max_iters is not None
                             else sp.max_ilqr_iterations)
        self.conv = float(conv_threshold if conv_threshold is not None
                          else sp.convergence_threshold)
        self.a_max = float(max_acceleration if max_acceleration is not None
                           else sp.max_acceleration)
        self.d_max = float(max_steering_angle if max_steering_angle is not None
                           else sp.max_steering_angle)
        self.p_max = float(max_steering_angle_rate
                           if max_steering_angle_rate is not None
                           else sp.max_steering_angle_rate)
        self.v_lin = float(min_velocity_linearization
                           if min_velocity_linearization is not None
                           else sp.min_velocity_linearization)
        self.Q = np.diag(np.asarray(state_cost if state_cost is not None
                                    else sp.state_cost_diagonal_entries,
                                    dtype=np.float64))
        self.R = np.diag(np.asarray(input_cost if input_cost is not None
                                    else sp.input_cost_diagonal_entries,
                                    dtype=np.float64))
        self.Qt = np.diag(np.asarray(state_trust if state_trust is not None
                                     else sp.state_trust_region_entries,
                                     dtype=np.float64))
        self.Rt = np.diag(np.asarray(input_trust if input_trust is not None
                                     else sp.input_trust_region_entries,
                                     dtype=np.float64))

    def _warm_start_inputs(self, state0, reference):
        """numpy warm start (exact match to lqr_solver.py)."""
        from .ilqr.utils import complete_kinematic_state_and_inputs_from_poses, \
            compute_steering_angle_feedback
        from .ilqr.lqr_solver import ILQRWarmStartParameters
        ws = ILQRWarmStartParameters(
            k_velocity_error_feedback=0.5,
            k_steering_angle_error_feedback=0.05,
            lookahead_distance_lateral_error=15.0,
            k_lateral_error=0.1,
            jerk_penalty_warm_start_fit=1e-4,
            curvature_rate_penalty_warm_start_fit=1e-2)
        states, inputs = complete_kinematic_state_and_inputs_from_poses(
            discretization_time=self.dt, wheel_base=self.L,
            poses=reference[:, :3],
            jerk_penalty=ws.jerk_penalty_warm_start_fit,
            curvature_rate_penalty=ws.curvature_rate_penalty_warm_start_fit)
        _, _, _, v0, d0 = state0
        a_fb = -ws.k_velocity_error_feedback * (v0 - states[0, 3])
        d_fb = compute_steering_angle_feedback(
            pose_reference=state0[:3], pose_current=states[0, :3],
            lookahead_distance=ws.lookahead_distance_lateral_error,
            k_lateral_error=ws.k_lateral_error)
        d_des = d_fb + states[0, 4]
        p_fb = -ws.k_steering_angle_error_feedback * (d0 - d_des)
        inputs = inputs.copy()
        inputs[0, 0] += a_fb
        inputs[0, 1] += p_fb
        return inputs

    def solve(self, current_state, reference_trajectory):
        """Reference [N+1,5] -> an object with ``.input_trajectory`` [N,2]
        (numpy ``ILQRSolver``-compatible interface)."""
        ref = np.ascontiguousarray(reference_trajectory, dtype=np.float64)
        N = ref.shape[0] - 1
        if self.horizon is not None and self.horizon < N:
            ref = ref[:self.horizon + 1]
        state0 = np.asarray(current_state, dtype=np.float64)
        warm = self._warm_start_inputs(state0, ref)
        u = _solve_iter(state0, warm, ref, self.dt, self.L,
                        self.Q, self.R, self.Qt, self.Rt,
                        self.a_max, self.p_max, self.d_max, self.v_lin,
                        self.max_iters, self.conv)
        return type("Sol", (), {"input_trajectory": u})()
