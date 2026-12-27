"""Original kinematic walk and run clips for offline policy initialisation.

The functions take arrays of seconds from rest and difficulty values. World axes
are X left, -Y forward, Z up. Joint angles are offsets from the measured bind
pose in radians. Only the speed and clock definitions are shared with the task.
No animation, root displacement or ground force is applied by the simulator.
"""

import numpy as np

RAMP_SECONDS = 0.75


def nominal_speed(difficulty, running):
    """Commanded metres per second, compatible with NumPy and torch tensors."""
    return 1.6 + 1.6 * difficulty if running else 0.30 + 1.05 * difficulty


def stride_hz(speed):
    """Full cycles per second. Two alternating steps make one cycle."""
    return 0.75 + 0.24 * speed


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _distance(t, speed):
    # Exact integral of the task's smoothstep velocity ramp.
    x = np.clip(t / RAMP_SECONDS, 0.0, 1.0)
    return speed * (RAMP_SECONDS * x**3 * (1.0 - 0.5 * x) + np.maximum(t - RAMP_SECONDS, 0.0))


def _trajectory(elapsed, difficulty, running):
    t, d = np.broadcast_arrays(np.asarray(elapsed, float), np.asarray(difficulty, float))
    if t.ndim != 1:
        raise ValueError("Expected one-dimensional elapsed time and difficulty")
    t, d = np.maximum(t, 0.0), d.clip(0.0, 1.0)
    speed = nominal_speed(d, running)
    hz = stride_hz(speed)
    duty = 0.37 - 0.02 * d if running else 0.63 - 0.06 * d
    cycles = t * hz
    # Left stance begins at phase zero. The second foot lands half a cycle later.
    angle = 2 * np.pi * (cycles - duty * 0.5)
    blend = _smooth(t / 0.48)
    if running:
        # Ballistic rise between take-off and touchdown. The stance compression
        # matches vertical velocity at either end of flight.
        phase = cycles % 0.5
        flight = (0.5 - duty) / hz
        air = np.maximum(phase - duty, 0.0) / hz
        stance = np.sin(np.pi * np.minimum(phase / duty, 1.0))
        compression = 9.81 * flight * duty / (2 * np.pi * hz)
        depth = (
            0.078
            + 0.027 * d
            + compression * stance
            + 0.010 * stance**2
            - 4.905 * air * (flight - air)
        )
        sway = 0.016
    else:
        # At walking speeds the body is highest as it passes over the stance leg.
        # Extra clearance at long strides keeps the stance knee off its extension stop.
        depth = 0.014 + .008*d**4 + (0.016 + 0.060 * d) * np.sin(angle) ** 2
        sway = 0.040 - 0.013 * d
    root = np.stack((blend * sway * np.cos(angle), -_distance(t, speed), -blend * depth), axis=1)
    return root, t, d, speed, hz, duty, angle, blend


def gait_root(elapsed, difficulty, running):
    """Reference pelvis displacement for kinematic inspection, in metres."""
    return _trajectory(elapsed, difficulty, running)[0]


def _leg(rig, q, suffix, side, forward, inward, lift, pitch):
    """Solve the lateral hip rotation first, then the planar two-link chain."""
    hip, knee, ankle = [
        rig.anchors[rig.index(b + suffix)] for b in ("upperleg01", "lowerleg01", "foot")
    ]
    a, b = knee - hip, ankle - knee
    dx, dy, dz = ankle - hip
    # Undo abduction in the XZ plane, respecting the rig's nonzero bind spread.
    x = dx - side * inward
    # The heel collider belongs to the ankle frame *before* the roll hinge.
    # Leveling only the forefoot would bury an edge of that heel in the floor.
    # Find the small plantar pitch and ankle elevation that keep the toe and
    # the lowest heel corner grounded together. Two passes account for the
    # change in adduction as the ankle rises.
    heel, toe = (rig.names.index(name + suffix) for name in ("ankle_frame", "toe1-1"))
    hx, hy, bottom = rig.centers[heel] - ankle
    hy -= rig.sizes[heel][1] * 0.5
    ty = rig.centers[toe][1] - ankle[1] - rig.sizes[toe][1] * 0.5
    h = rig.sizes[heel][2] * 0.5 - bottom
    down = -dz - lift
    for _ in range(2):
        z = np.sqrt(np.maximum(x * x + down * down - dx * dx, 0.0))
        tilt = np.arctan2(x, down) - np.arctan2(dx, z)
        c, s = np.cos(tilt), np.sin(tilt)
        edge = np.abs(s) * (0.5 * rig.sizes[heel][0]) - s * hx
        correction = np.maximum(edge + h * (c - 1), 0.0) / (c * (hy - ty))
        toe_y = c * np.sin(correction)
        raise_by = h * (np.sqrt(1.0 - toe_y**2) - 1.0) - ty * toe_y
        down = -dz - lift - raise_by
    z = np.sqrt(np.maximum(x * x + down * down - dx * dx, 0.0))
    pitch = pitch + correction
    q[:, rig.index("hip_abduction" + suffix)] = side * tilt
    q[:, rig.index("ankle_roll" + suffix)] = side * np.arctan2(s, c * np.cos(pitch))

    # Positive native X rotation carries a downward segment backwards (+Y).
    # Subtract both measured bind inclinations, including the slight knee bend.
    y = dy - forward
    l1, l2 = np.linalg.norm(a[1:]), np.linalg.norm(b[1:])
    a0, b0 = np.arctan2(a[1], -a[2]), np.arctan2(b[1], -b[2])
    bend = np.arccos(((y * y + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)).clip(-1.0, 1.0))
    thigh = np.arctan2(y, z) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
    q[:, rig.index("upperleg01" + suffix)] = thigh - a0
    q[:, rig.index("lowerleg01" + suffix)] = bend - (b0 - a0)
    q[:, rig.index("foot" + suffix)] = pitch - (thigh + bend - b0)


def gait_targets(rig, elapsed, difficulty, running, *, pelvis_xy=None):
    """Return [samples, joints] angles. End in steady motion at the time limit."""
    root, t, d, speed, hz, duty, angle, blend = _trajectory(elapsed, difficulty, running)
    if pelvis_xy is not None:
        # Solve the same world-space foot path against the corrected pelvis.
        root[:, :2] = pelvis_xy
    q = np.zeros((t.size, len(rig.joints)))
    wave = -np.sin(angle)
    q[:, rig.index("spine05")] = blend * (0.14 if running else 0.045)
    q[:, rig.index("spine_roll")] = blend * 0.025 * np.cos(angle)
    q[:, rig.index("spine_twist")] = blend * (0.10 if running else 0.065) * wave
    for side, suffix, shift in ((1, ".L", 0.0), (-1, ".R", 0.5)):
        # A planted foot holds its world position until toe-off. Interpolate
        # between consecutive supports with zero endpoint velocity. Start in
        # double support, bringing each foot in from the wider bind stance on
        # its own first swing, with the right foot taking the first step.
        n = np.floor(t * hz + shift)
        landing = (n - shift) / hz
        takeoff = np.maximum(landing + duty / hz, 0.0)
        # Leave time to unload the right leg before the first slow swing.
        if not running and side == -1:
            takeoff += np.where((d == 0) & (landing < 0), 5./60, 0.)
        next_landing = (n + 1.0 - shift) / hz
        u = ((t - takeoff) / (next_landing - takeoff)).clip(0.0, 1.0)
        swing = _smooth(u)
        first = landing <= 0.0
        midpoint = landing + 0.5 * duty / hz
        old = np.where(first, 0.0, _distance(midpoint, speed))
        new = _distance(midpoint + 1.0 / hz, speed)
        forward = old + swing * (new - old) + root[:, 1]
        inward = (0.113 if running else 0.082) * np.where(first, swing, 1.0) + side * root[:, 0]
        arc = np.sin(np.pi * u) ** 2 * (0.5 + 0.5 * _smooth(t / 0.55))
        peak = 0.19 + 0.10 * d if running else 0.055 + 0.025 * d
        lift = peak * arc - root[:, 2]
        pitch = (0.57 + 0.36 * d if running else 0.16) * arc * np.cos(np.pi * (u - 0.22))
        _leg(rig, q, suffix, side, forward, inward, lift, pitch)

        # Shoulder elevation rotates about the humeral socket. The forearm
        # already points forward in bind, so only the run needs much flexion.
        socket = rig.index("shoulder01" + suffix)
        reciprocal = side * wave
        # Preserve clearance between the pads and the hip colliders. The arm
        # can swing farther in as the hand comes in front of the body.
        spread = (0.22 if running else 0.245) - 0.065 * np.maximum(-reciprocal, 0.0) ** 2
        q[:, socket] = _smooth(t / 0.60) * (rig.neutral[socket] - spread)
        amplitude = 0.46 + 0.13 * d if running else 0.13 + 0.19 * d
        q[:, rig.index("upperarm01" + suffix)] = blend * (0.18 + amplitude * reciprocal)
        q[:, rig.index("lowerarm01" + suffix)] = blend * (
            (-0.49 + 0.13 * reciprocal) if running else (0.055 + 0.035 * reciprocal)
        )
    lo, hi = np.asarray(rig.limits).T
    return np.clip(q, lo, hi)
