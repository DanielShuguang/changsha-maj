import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_CAMERA_25D_HEIGHT,
  adjustCamera25dHeightByWheel,
  clampCamera25dHeight,
  computeTable25dCameraPose,
  formatCamera25dHeightLabel,
} from './camera25d';

test('clampCamera25dHeight clamps out-of-range and invalid inputs cleanly', () => {
  assert.equal(clampCamera25dHeight(Number.NaN), DEFAULT_CAMERA_25D_HEIGHT);
  assert.equal(clampCamera25dHeight(undefined), DEFAULT_CAMERA_25D_HEIGHT);
  assert.equal(clampCamera25dHeight(-0.4), 0);
  assert.equal(clampCamera25dHeight(1.7), 1);
  assert.equal(clampCamera25dHeight(0.356), 0.36);
});

test('2.5D default camera is significantly closer to the table than legacy (4.08, 2.78)', () => {
  const pose = computeTable25dCameraPose(DEFAULT_CAMERA_25D_HEIGHT, false, 1440 / 900);
  const legacyDist = Math.hypot(4.08 - 1.02, 2.78 - 0.04);
  const newDist = Math.hypot(pose.pos[1] - pose.lookAt[1], pose.pos[2] - pose.lookAt[2]);
  assert.ok(newDist < legacyDist * 0.86, `expected closer distance (${newDist.toFixed(2)} vs ${legacyDist.toFixed(2)})`);
  assert.ok(pose.pos[1] < 3.6 && pose.pos[2] < 2.5);
});

test('2.5D height adjustment is monotonic in elevation, pitch angle, and hand tilt', () => {
  for (const isPortrait of [false, true]) {
    const low = computeTable25dCameraPose(0, isPortrait, isPortrait ? 390 / 844 : 16 / 9);
    const mid = computeTable25dCameraPose(0.5, isPortrait, isPortrait ? 390 / 844 : 16 / 9);
    const high = computeTable25dCameraPose(1, isPortrait, isPortrait ? 390 / 844 : 16 / 9);

    assert.ok(low.pos[1] < mid.pos[1] && mid.pos[1] < high.pos[1], 'camera Y must rise monotonically');

    const pitch = (p: ReturnType<typeof computeTable25dCameraPose>) =>
      Math.atan2(p.pos[1] - p.lookAt[1], p.pos[2] - p.lookAt[2]);
    assert.ok(pitch(low) < pitch(mid) && pitch(mid) < pitch(high), 'camera pitch must steepen monotonically');

    // 手牌倾角随俯角增高而更平躺，始终正对镜头
    assert.ok(low.handTiltX > mid.handTiltX && mid.handTiltX > high.handTiltX);
  }
});

test('narrow 4:3 landscape gently backs off compared to 16:9 so 14 hand tiles stay inside frame', () => {
  const wide = computeTable25dCameraPose(0, false, 16 / 9);
  const narrow = computeTable25dCameraPose(0, false, 4 / 3);
  assert.ok(narrow.pos[1] > wide.pos[1]);
  assert.ok(narrow.pos[2] > wide.pos[2]);
});

test('wheel adjustment zooms closer on scroll-up and higher on scroll-down within [0, 1]', () => {
  const closer = adjustCamera25dHeightByWheel(0.5, -120);
  const higher = adjustCamera25dHeightByWheel(0.5, 120);
  assert.ok(closer < 0.5);
  assert.ok(higher > 0.5);
  assert.equal(adjustCamera25dHeightByWheel(0, -120), 0);
  assert.equal(adjustCamera25dHeightByWheel(1, 120), 1);
  assert.equal(formatCamera25dHeightLabel(0.1), '贴桌近景');
  assert.equal(formatCamera25dHeightLabel(0.5), '清晰近景');
  assert.equal(formatCamera25dHeightLabel(0.9), '高空全景');
});
