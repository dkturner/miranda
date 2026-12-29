# Hotfish physics requirements for Miranda

These notes were written for Hotfish 1.3.2. The trainer now uses Hotfish 1.4.0, which reports contact partners and surface points. Forces are still reported per body, so simultaneous contacts can leave individual pad loads ambiguous.

## 1. Expose which bodies touched

The Python world supplies a net force per rigid body. Miranda currently estimates a pinch from oriented-box separation, centring, opposing pad loads and object clearance. Those tests cannot tell whether a finger also loaded the table. The same ambiguity applies to sole contact during running.

Add an opt-in, GPU-resident contact report for the last completed world step. A compact list of configured body pairs is sufficient for Miranda. The API must identify static and kinematic partners as well as dynamic bodies.

- Supply stable model handles for A and B, including the plane and table. For each lane and watched pair expose accumulated normal impulse, tangential impulse vector, impulse-weighted contact point, normal direction and number of contacting substeps. Specify world-space units and sign convention.
- Sum impulses across solver substeps once. Exclude warm-start bookkeeping and repeated solver iterations. Clear on the next step and on reset of that lane. Signal capacity overflow explicitly.
- Expose the report through the existing tensor sharing interface with the same completion guarantees as the pose tensor. Avoid a host readback on every substep. Keep reporting optional.

In Miranda, request sole–floor, pad–block, palm–block and block–table pairs. Sum reports across the three physics calls per policy tick. Require both pad–block pairs to carry opposing loads, with negligible table support through the lift hold. Keep measured clearance, object speed and duration gates. Reject trials with missing or overflowed data.

**Acceptance tests.** A resting block on the table integrates approximately its weight times elapsed time. Pressing both pads on the table beside it produces zero pad–block impulse. A suspended pinch has two positive normal impulses and negligible block–table impulse. Releasing the pads drops the block. Repeat at two substep counts and reset one lane while checking its neighbours.

## 2. Profile batched resets next

The current reset path calls Python once per dynamic body per reset lane. If the RTX 4090 profile shows significant stalls, add indexed reset from device tensors for pose, linear velocity and angular velocity, with an equivalent kinematic update. Clear constraints, contact caches and stale reports only for selected lanes. Verify equivalence against serial reset and preserve all other lanes.

## Already addressed in the rig

Serial hinges at common pivots allowed several centimetres of settling in standing trials. Translation-only constraints across the end bodies reduced this substantially in the test rig. These constraints apply no angular spring and attach nothing to the world. No balance controller, animation target, object weld or task-specific motor is needed in Hotfish.
