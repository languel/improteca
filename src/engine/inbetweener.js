// The Inbetweener loop, ported from NVIDIA's app/inbetweener_demo.py:
// start from four context poses, generate toward the next target, play up to
// its transition point, then use the last four played frames as the next
// context. Each transition builds on the motion that was actually played.

import { TF, getTf, tmul, tf, tblend, qmul, qinv, qnormalize, qslerp } from './math.js';
import { POSES_PER_TOKEN, SAMPLE_RATE, DEFAULT_TOKEN_COUNTS, FOOT_CONTACT_JOINTS } from './soma.js';

const CONTACT_MAX_Y = [0.105, 0.052, 0.105, 0.052]; // LeftFoot, LeftToeBase, RightFoot, RightToeBase

/**
 * Sample a local pose buffer at fractional frame `frameFloat` using 4-point uniform Catmull-Rom
 * cubic spline interpolation for joint positions (preserving C1 velocity continuity at 60 fps)
 * and shortest-arc SLERP for all joint quaternions.
 */
export function sampleCatmullRomPose(poses, frameFloat, endFrame, J, out = new Float64Array(J * TF)) {
  const maxIdx = Math.max(0, endFrame);
  const clamped = frameFloat <= 0 ? 0 : frameFloat >= maxIdx ? maxIdx : frameFloat;
  const f0 = Math.floor(clamped);
  const f1 = f0 < maxIdx ? f0 + 1 : maxIdx;
  const fm1 = f0 > 0 ? f0 - 1 : 0;
  const f2 = f1 < maxIdx ? f1 + 1 : maxIdx;
  const t = clamped - f0;
  const stride = J * TF;

  if (t <= 1e-6 || f0 === f1) {
    out.set(poses.subarray(f0 * stride, (f0 + 1) * stride));
    return out;
  }
  if (t >= 1 - 1e-6) {
    out.set(poses.subarray(f1 * stride, (f1 + 1) * stride));
    return out;
  }

  const t2 = t * t;
  const t3 = t2 * t;
  const w0 = 0.5 * (-t + 2 * t2 - t3);
  const w1 = 0.5 * (2 - 5 * t2 + 3 * t3);
  const w2 = 0.5 * (t + 4 * t2 - 3 * t3);
  const w3 = 0.5 * (-t2 + t3);

  const bm1 = fm1 * stride;
  const b0 = f0 * stride;
  const b1 = f1 * stride;
  const b2 = f2 * stride;

  for (let j = 0; j < J; j++) {
    const jo = j * TF;
    for (let k = 0; k < 3; k++) {
      out[jo + k] = w0 * poses[bm1 + jo + k] + w1 * poses[b0 + jo + k] + w2 * poses[b1 + jo + k] + w3 * poses[b2 + jo + k];
    }
    const q0 = [poses[b0 + jo + 3], poses[b0 + jo + 4], poses[b0 + jo + 5], poses[b0 + jo + 6]];
    const q1 = [poses[b1 + jo + 3], poses[b1 + jo + 4], poses[b1 + jo + 5], poses[b1 + jo + 6]];
    const q = qslerp(q0, q1, t);
    out[jo + 3] = q[0];
    out[jo + 4] = q[1];
    out[jo + 5] = q[2];
    out[jo + 6] = q[3];
  }
  return out;
}

/**
 * 120 ms Critically-Damped Hermite Inertialization Cross-Fader.
 * Captures exact (prev - next) position residuals and prev * inv(next) shortest-arc quaternion
 * residuals at any chunk handover or mid-chunk interrupt, decaying them smoothly to zero via
 * w(u) = 1 - u^2 * (3 - 2u) so frame 0 reproduces the exact previously displayed pose (C0/C1).
 */
export class PoseInertializer {
  constructor(J) {
    this.J = J;
    this.posDelta = new Float64Array(J * 3);
    this.quatDelta = new Float64Array(J * 4);
    this.elapsed = 0;
    this.duration = 0.12;
    this.active = false;
    this.reset();
  }

  reset() {
    this.active = false;
    this.elapsed = 0;
    this.posDelta.fill(0);
    for (let j = 0; j < this.J; j++) {
      const o = j * 4;
      this.quatDelta[o] = 0;
      this.quatDelta[o + 1] = 0;
      this.quatDelta[o + 2] = 0;
      this.quatDelta[o + 3] = 1;
    }
  }

  captureTransition(prevPose, nextPose, durationSec = 0.12) {
    if (!prevPose || !nextPose || durationSec <= 1e-5) {
      this.reset();
      return;
    }
    for (let j = 0; j < this.J; j++) {
      const jo = j * TF;
      const po = j * 3;
      this.posDelta[po] = prevPose[jo] - nextPose[jo];
      this.posDelta[po + 1] = prevPose[jo + 1] - nextPose[jo + 1];
      this.posDelta[po + 2] = prevPose[jo + 2] - nextPose[jo + 2];

      const qp = [prevPose[jo + 3], prevPose[jo + 4], prevPose[jo + 5], prevPose[jo + 6]];
      const qn = [nextPose[jo + 3], nextPose[jo + 4], nextPose[jo + 5], nextPose[jo + 6]];
      const dq = qnormalize(qmul(qp, qinv(qn)));
      const s = dq[3] < 0 ? -1 : 1;
      const qo = j * 4;
      this.quatDelta[qo] = dq[0] * s;
      this.quatDelta[qo + 1] = dq[1] * s;
      this.quatDelta[qo + 2] = dq[2] * s;
      this.quatDelta[qo + 3] = dq[3] * s;
    }
    this.elapsed = 0;
    this.duration = durationSec;
    this.active = true;
  }

  apply(pose, dt) {
    if (!this.active) return pose;
    this.elapsed += Math.max(0, dt);
    const u = Math.min(1, this.elapsed / this.duration);
    const w = 1 - u * u * (3 - 2 * u);
    if (w <= 1e-4) {
      this.active = false;
      return pose;
    }
    for (let j = 0; j < this.J; j++) {
      const jo = j * TF;
      const po = j * 3;
      pose[jo] += this.posDelta[po] * w;
      pose[jo + 1] += this.posDelta[po + 1] * w;
      pose[jo + 2] += this.posDelta[po + 2] * w;

      const qo = j * 4;
      const dq = [this.quatDelta[qo], this.quatDelta[qo + 1], this.quatDelta[qo + 2], this.quatDelta[qo + 3]];
      const blendedDq = qslerp([0, 0, 0, 1], dq, w);
      const qCur = [pose[jo + 3], pose[jo + 4], pose[jo + 5], pose[jo + 6]];
      const qOut = qnormalize(qmul(blendedDq, qCur));
      pose[jo + 3] = qOut[0];
      pose[jo + 4] = qOut[1];
      pose[jo + 5] = qOut[2];
      pose[jo + 6] = qOut[3];
    }
    return pose;
  }
}

/** Estimate 4-channel foot contacts from world height and horizontal speed when a clip has no contact labels. */
export function estimateContacts(skeleton, poses, frameCount) {
  const J = skeleton.numJoints;
  const joints = FOOT_CONTACT_JOINTS.map((n) => skeleton.jointIndex(n));
  const contacts = new Float32Array(frameCount * 4);
  const w = new Float64Array(J * TF);
  let prevW = null;
  for (let f = 0; f < frameCount; f++) {
    skeleton.world(poses.subarray(f * J * TF, (f + 1) * J * TF), w);
    for (let c = 0; c < 4; c++) {
      const o = joints[c] * TF;
      const y = w[o + 1];
      const speed = prevW ? Math.hypot(w[o] - prevW[o], w[o + 2] - prevW[o + 2]) * SAMPLE_RATE : 0;
      contacts[f * 4 + c] = y <= CONTACT_MAX_Y[c] && speed < 0.30 ? 1 : 0;
    }
    prevW = Float64Array.from(w);
  }
  return contacts;
}

/**
 * Sample four poses at 30 Hz from a clip, placed in the world
 * (sample_pose_window in the demo, for a Y-up world).
 * The anchor pose (3 for a start, whose samples end there; 0 for a target,
 * whose samples begin there) has its ground position moved to `place`,
 * keeping its height; the other samples move with it.
 */
export function sampleWindow(clip, time, place, anchor) {
  const J = clip.skeleton.numJoints;
  const poses = new Float64Array(POSES_PER_TOKEN * J * TF);
  const a = clip.sample(time);
  const root = getTf(a, 0);
  const ground = tf([-root[0], 0, -root[2]]);
  const rootOffset = tmul(place, ground);
  for (let f = 0; f < POSES_PER_TOKEN; f++) {
    clip.sample(time + (f - anchor) / SAMPLE_RATE, poses, rootOffset, f * J);
  }
  return poses;
}

/**
 * A target to reach: a pose window plus generation settings.
 * @typedef {object} Target
 * @property {Float64Array} poses  four poses from sampleWindow(..., anchor 0)
 * @property {number} [numPoses]  how many of them inform the model (1 to 4)
 * @property {number[]} [tokens]  allowed token counts
 * @property {number} [early]  transition early by this many frames
 */

export class Inbetweener {
  /** @param {import('./soma.js').SomaEngine} engine */
  /**
   * @param {import('./soma.js').SomaEngine} engine
   * @param {{ constraints?: import('./constraints.js').Constraints }} [options]
   *   constraints correct each played frame, in order, before it plays and
   *   before it becomes the next context.
   */
  constructor(engine, { constraints = null } = {}) {
    this.engine = engine;
    this.constraints = constraints;
    this.first = true;
    this.J = engine.skeleton.numJoints;
    this.context = null;
    this.segment = null;
    this.time = 0;
    this.endFrame = 0;
  }

  /** Start from a four-pose window (sampleWindow(..., anchor 3)). */
  reset(startPoses) {
    this.first = true;
    this.context = this.engine.token(startPoses, POSES_PER_TOKEN);
    this.segment = null;
    this.time = 0;
  }

  /** Generate from the current context toward a target (or stream a 30 Hz direct clip segment with endpoint alignment). */
  async generate(target) {
    const t = this.engine.token(target.poses, target.numPoses ?? POSES_PER_TOKEN);
    let out;
    if (target.directPoses && target.directPoses.length >= POSES_PER_TOKEN * this.J * TF) {
      const poses = Float64Array.from(target.directPoses);
      const frameCount = poses.length / (this.J * TF);
      out = { poses, contacts: null, frameCount, tokens: Math.min(16, Math.max(6, Math.round(frameCount / POSES_PER_TOKEN))), inferenceMs: 0, sampleRate: SAMPLE_RATE };
      if (this.context && target.correct !== false) this.engine.correctEndpoints(out, this.context, t);
      out.contacts = target.directContacts && target.directContacts.length === frameCount * 4
        ? Float32Array.from(target.directContacts)
        : estimateContacts(this.engine.skeleton, out.poses, frameCount);
    } else {
      out = await this.engine.generate(this.context, t, {
        allowedTokenCounts: target.tokens ?? DEFAULT_TOKEN_COUNTS,
      });
    }
    if (typeof target.modifier === 'function') {
      target.modifier(out.poses, out.contacts, out.frameCount, this.engine.skeleton);
    }
    this.segment = out;
    this.time = 0;
    // At least four frames play, because the next context is the last four played frames.
    this.endFrame = Math.max(POSES_PER_TOKEN - 1, out.frameCount - 1 - (target.early ?? 0));
    if (this.constraints) {
      // Frame 0 repeats the last played (already corrected) pose, except at the start.
      const from = this.first ? 0 : 1;
      const act = this.constraints.apply(out.poses, out.contacts, from, this.endFrame);
      out.activity = [];
      act.forEach((a, i) => (out.activity[from + i] = a));
    }
    this.first = false;
    return out;
  }

  get endTime() {
    return this.endFrame / SAMPLE_RATE;
  }

  /** Pose at the current playback time (Catmull-Rom position spline + shortest-arc SLERP). */
  pose(out = new Float64Array(this.J * TF)) {
    const s = this.segment;
    const f = Math.min(this.time * SAMPLE_RATE, this.endFrame);
    return sampleCatmullRomPose(s.poses, f, this.endFrame, this.J, out);
  }

  /** Advance playback. Returns true when the transition point is reached and the context is updated. */
  advance(dt) {
    if (!this.segment) return false;
    this.time = Math.min(this.time + dt, this.endTime);
    if (this.time < this.endTime) return false;
    this.commit();
    return true;
  }

  /** Make the last four played frames the next context. */
  commit() {
    const played = this.endFrame + 1;
    const J = this.J;
    const recent = this.segment.poses.subarray((played - POSES_PER_TOKEN) * J * TF, played * J * TF);
    this.context = this.engine.token(Float64Array.from(recent), POSES_PER_TOKEN);
  }
}

