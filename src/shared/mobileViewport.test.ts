import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeStageDragDelta,
  mapClientPointToNdc,
  mapClientPointToStage,
  shouldUseVirtualLandscape,
} from './mobileViewport';

test('shouldUseVirtualLandscape activates only on touch portrait phones', () => {
  assert.equal(
    shouldUseVirtualLandscape({ isTouchMobile: true, viewportWidth: 390, viewportHeight: 844 }),
    true,
  );
  // 手机物理横握后自动退出虚拟旋转
  assert.equal(
    shouldUseVirtualLandscape({ isTouchMobile: true, viewportWidth: 844, viewportHeight: 390 }),
    false,
  );
  // 桌面端窄窗口不强行横转
  assert.equal(
    shouldUseVirtualLandscape({ isTouchMobile: false, viewportWidth: 390, viewportHeight: 844 }),
    false,
  );
  // 用户手动关闭横屏旋转时尊重偏好
  assert.equal(
    shouldUseVirtualLandscape({
      isTouchMobile: true,
      viewportWidth: 390,
      viewportHeight: 844,
      userDisabled: true,
    }),
    false,
  );
});

test('mapClientPointToStage & mapClientPointToNdc preserve exact corners when unrotated', () => {
  const rect = { left: 0, top: 0, width: 1000, height: 500 };
  const center = mapClientPointToNdc(500, 250, rect, false);
  assert.equal(center.x, 0);
  assert.equal(center.y, 0);

  const topLeft = mapClientPointToNdc(0, 0, rect, false);
  assert.equal(topLeft.x, -1);
  assert.equal(topLeft.y, 1);

  const pt = mapClientPointToStage(250, 125, rect, false);
  assert.deepEqual(pt, { x: 250, y: 125, width: 1000, height: 500 });
});

test('mapClientPointToStage & mapClientPointToNdc invert 90deg clockwise stage accurately', () => {
  // 竖屏手机 390x844，顺时针旋转 90° 后舞台逻辑尺寸为 844x390
  const rect = { left: 0, top: 0, width: 390, height: 844 };

  // 舞台左上角 (0, 0) 位于竖屏右上角 client=(390, 0)
  const tl = mapClientPointToStage(390, 0, rect, true);
  assert.deepEqual(tl, { x: 0, y: 0, width: 844, height: 390 });
  assert.deepEqual(mapClientPointToNdc(390, 0, rect, true), { x: -1, y: 1 });

  // 舞台右下角 (844, 390) 位于竖屏左下角 client=(0, 844)
  const br = mapClientPointToStage(0, 844, rect, true);
  assert.deepEqual(br, { x: 844, y: 390, width: 844, height: 390 });
  assert.deepEqual(mapClientPointToNdc(0, 844, rect, true), { x: 1, y: -1 });

  // 中心点映射保持 (0, 0)
  const center = mapClientPointToNdc(195, 422, rect, true);
  assert.equal(center.x, 0);
  assert.equal(center.y, 0);
});

test('computeStageDragDelta maps upward swipe and horizontal scrub cleanly in both orientations', () => {
  // 未旋转：屏幕向上拖 (curY < startY) => dyUp > 0
  assert.deepEqual(computeStageDragDelta(200, 700, 230, 640, false), { dx: 30, dyUp: 60 });

  // 顺时针旋转 90°：视觉向上推牌是沿物理屏幕向右滑 (curX > startX)，横向右划是物理向下滑 (curY > startY)
  assert.deepEqual(computeStageDragDelta(120, 400, 180, 430, true), { dx: 30, dyUp: 60 });
});
