/**
 * 移动端自动横屏舞台、视口判定与 90° 顺时针旋转坐标系转换（纯函数模块）。
 *
 * 当手机处于竖屏且浏览器未支持原生方向锁定时，舞台容器应用：
 *   width: 100dvh; height: 100vw;
 *   transform-origin: top left;
 *   transform: translateX(100vw) rotate(90deg);
 *
 * 此时舞台内逻辑点 (sx, sy)（sx ∈ [0, rect.height], sy ∈ [0, rect.width]）
 * 对应的屏幕 client 坐标为：
 *   clientX = rect.left + rect.width - sy
 *   clientY = rect.top + sx
 * 因此逆变换为：
 *   sx = clientY - rect.top
 *   sy = (rect.left + rect.width) - clientX
 */

export interface ViewportRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface StagePoint {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface VirtualLandscapeInput {
  isTouchMobile: boolean;
  viewportWidth: number;
  viewportHeight: number;
  userDisabled?: boolean;
}

/** 判定是否应激活移动端竖屏自动横屏舞台。 */
export function shouldUseVirtualLandscape(input: VirtualLandscapeInput): boolean {
  if (!input.isTouchMobile || input.userDisabled) return false;
  if (input.viewportWidth <= 0 || input.viewportHeight <= 0) return false;
  // 仅在手机竖屏（宽 < 高，且短边不超过 640px）时启用，横握手机或桌面窗口保持原生方向
  return input.viewportWidth < input.viewportHeight && input.viewportWidth <= 640;
}

/** 将屏幕 client 坐标映射为舞台逻辑像素坐标与逻辑宽高。 */
export function mapClientPointToStage(
  clientX: number,
  clientY: number,
  rect: ViewportRect,
  rotated90: boolean,
): StagePoint {
  const safeW = Math.max(1, rect.width);
  const safeH = Math.max(1, rect.height);
  if (!rotated90) {
    return {
      x: clientX - rect.left,
      y: clientY - rect.top,
      width: safeW,
      height: safeH,
    };
  }
  return {
    x: clientY - rect.top,
    y: rect.left + safeW - clientX,
    width: safeH,
    height: safeW,
  };
}

/** 将屏幕 client 坐标映射为 Three.js 射线检测使用的归一化设备坐标 (NDC)。 */
export function mapClientPointToNdc(
  clientX: number,
  clientY: number,
  rect: ViewportRect,
  rotated90: boolean,
): { x: number; y: number } {
  const pt = mapClientPointToStage(clientX, clientY, rect, rotated90);
  return {
    x: (pt.x / pt.width) * 2 - 1,
    y: 1 - (pt.y / pt.height) * 2,
  };
}

/**
 * 将起止 client 拖拽向量转换为舞台坐标系位移：
 * - dx > 0 表示在牌桌画面中向右划动
 * - dy > 0 表示在牌桌画面中向上（朝牌桌中心）推牌
 */
export function computeStageDragDelta(
  startClientX: number,
  startClientY: number,
  curClientX: number,
  curClientY: number,
  rotated90: boolean,
): { dx: number; dyUp: number } {
  if (!rotated90) {
    return {
      dx: curClientX - startClientX,
      dyUp: startClientY - curClientY,
    };
  }
  return {
    dx: curClientY - startClientY,
    dyUp: curClientX - startClientX,
  };
}
