"""Quaternion-only inner loop for the pinned NeuroLogger R2024b AHRS filter."""

import math

import numpy as np
from numba import njit


def orientations(module, samples, rate):
    """Start each uninterrupted run with NeuroLogger's own compass and filter state."""
    state = module.AhrsFilter(sample_rate_hz=rate)
    state.process(samples[:1, :3], samples[:1, 3:6], samples[:1, 6:9], include_diagnostics=False)
    return _advance(
        np.ascontiguousarray(samples[1:], dtype=np.float64), state.orientation,
        state.gyroscope_offset, state.linear_acceleration, state.magnetic_vector,
        state.covariance, state._measurement_covariance(), state.dt, module.STANDARD_GRAVITY,
        state.expected_magnetic_field_strength, state.gyroscope_drift_noise,
        state.gyroscope_noise, state.linear_acceleration_decay, state.linear_acceleration_noise,
        state.magnetic_disturbance_decay, state.magnetic_disturbance_noise,
    )


@njit(cache=True)
def _rotate(q, vector):
    angle = math.sqrt(vector @ vector)
    half = 0.5 * angle
    scale = math.sin(half) / angle if angle else 0.0
    a, b, c, d = q
    w = math.cos(half)
    x, y, z = vector * scale
    result = np.array((a*w - b*x - c*y - d*z, a*x + b*w + c*z - d*y,
                       a*y - b*z + c*w + d*x, a*z + b*y - c*x + d*w))
    return -result if result[0] < 0 else result


@njit(cache=True)
def _frame(q):
    w, x, y, z = q
    return np.array((
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    )).T


@njit(cache=True)
def _observe(h, row, vector, dt):
    x, y, z = vector
    h[row, 1], h[row, 2] = z, -y
    h[row + 1, 0], h[row + 1, 2] = -z, x
    h[row + 2, 0], h[row + 2, 1] = y, -x
    for i in range(row, row + 3):
        for j in range(3):
            h[i, j + 3] = -h[i, j] * dt


@njit(cache=True, nogil=True)
def _advance(samples, orientation, bias, linear, field, cov, noise, dt, gravity, strength,
             drift_noise, gyro_noise, linear_decay, linear_noise, mag_decay, mag_noise):
    # Keep the sequential, double-precision state update. Only the 3x3 skew
    # blocks of H change. After the first update cov has just 18 live entries.
    output = np.empty((len(samples), 4))
    h = np.zeros((6, 12))
    for j in range(3):
        h[j, j + 6] = 1.0
        h[j + 3, j + 9] = -1.0
    residual = np.empty(6)
    for i in range(len(samples)):
        prior = _rotate(orientation, (samples[i, 3:6] - bias) * dt)
        rotation = _frame(prior)
        g = rotation[:, 2] * gravity
        m = rotation @ field
        linear_prior = linear_decay * linear
        residual[:3] = samples[i, :3] + linear_prior - g
        residual[3:] = samples[i, 6:9] - m
        _observe(h, 0, g, dt)
        _observe(h, 3, m, dt)
        hc = h @ cov
        gain = np.linalg.solve(hc @ h.T + noise, (cov @ h.T).T).T
        mag_error = np.ascontiguousarray(gain[9:12]) @ residual
        jammed = mag_error @ mag_error > 4.0 * strength**2
        if jammed:
            error = np.ascontiguousarray(gain[:9, :3]) @ residual[:3]
        else:
            error = gain @ residual

        orientation = _rotate(prior, -error[:3])
        orientation /= math.sqrt(orientation @ orientation)
        bias -= error[3:6]
        linear = linear_prior - error[6:9]
        if not jammed:
            disturbed = field - _frame(orientation).T @ mag_error
            inclination = min(math.pi/2, max(-math.pi/2, math.atan2(disturbed[2], disturbed[0])))
            field[0] = strength * math.cos(inclination)
            field[2] = strength * math.sin(inclination)

        posterior = cov - gain @ hc
        for j in range(3):
            gyro_var = posterior[j + 3, j + 3]
            cov[j, j] = posterior[j, j] + dt**2 * (gyro_var + drift_noise + gyro_noise)
            cov[j + 3, j + 3] = gyro_var + drift_noise
            cov[j, j + 3] = cov[j + 3, j] = -dt * cov[j + 3, j + 3]
            cov[j + 6, j + 6] = linear_decay**2 * posterior[j + 6, j + 6] + linear_noise
            cov[j + 9, j + 9] = mag_decay**2 * posterior[j + 9, j + 9] + mag_noise
        output[i] = orientation
    return output
