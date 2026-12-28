export const DEFAULT_CAMERA_25D_HEIGHT = 0.5;
export const CAMERA_25D_HEIGHT_MIN = 0;
export const CAMERA_25D_HEIGHT_MAX = 1;
export const CAMERA_25D_WHEEL_STEP = 0.06;

export interface Camera25dPresetStop {
  id: 'low' | 'default' | 'high';
  label: string;
  height: number;
}

export const CAMERA_25D_PRESET_STOPS: readonly Camera25dPresetStop[] = [
  { id: 'low', label: '近桌', height: 0.05 },
  { id: 'default', label: '默认', height: DEFAULT_CAMERA_25D_HEIGHT },
  { id: 'high', label: '全景', height: 0.95 },
];

export interface Table25dCameraPose {
  pos: [number, number, number];
  lookAt: [number, number, number];
  handTiltX: number;
}

export function clampCamera25dHeight(value: unknown, fallback = DEFAULT_CAMERA_25D_HEIGHT): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(CAMERA_25D_HEIGHT_MAX, Math.max(CAMERA_25D_HEIGHT_MIN, Math.round(n * 100) / 100));
}

export function adjustCamera25dHeightByWheel(current: number, deltaY: number): number {
  if (!Number.isFinite(deltaY) || deltaY === 0) return clampCamera25dHeight(current);
  // 向上滚（deltaY < 0）拉近降低镜头，向下滚（deltaY > 0）拉高展开全景
  const dir = deltaY > 0 ? 1 : -1;
  return clampCamera25dHeight(current + dir * CAMERA_25D_WHEEL_STEP);
}

export function formatCamera25dHeightLabel(height: number): string {
  const h = clampCamera25dHeight(height);
  if (h <= 0.22) return '贴桌近景';
  if (h >= 0.78) return '高空全景';
  return '清晰近景';
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function samplePiecewise(low: number, mid: number, high: number, t: number): number {
  if (t <= 0.5) {
    return lerp(low, mid, t / 0.5);
  }
  return lerp(mid, high, (t - 0.5) / 0.5);
}

/**
 * 计算 2.5D 雀桌视角在不同高度（0 = 低角度超近贴桌，0.5 = 默认清晰近景，1 = 高空全景）下的
 * 摄像机位置、注视点与手牌联动倾角。
 * 保证 4:3 / 16:10 / 16:9 / 手机横竖屏下 14 张手牌、四方牌河与对手副露均完整清晰、不裁边。
 */
export function computeTable25dCameraPose(
  height01: number,
  isPortrait: boolean,
  aspect = 16 / 9,
): Table25dCameraPose {
  const h = clampCamera25dHeight(height01);
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : isPortrait ? 0.46 : 16 / 9;

  if (isPortrait) {
    // 竖屏：俯角更向下、距离更贴桌，减少对家牌河与副露透视压缩
    const y = samplePiecewise(3.36, 3.78, 4.68, h);
    const z = samplePiecewise(2.30, 2.16, 2.04, h);
    const lookZ = samplePiecewise(0.11, 0.14, 0.16, h);
    const handTiltX = samplePiecewise(-0.82, -0.94, -1.08, h);
    return {
      pos: [0, y, z],
      lookAt: [0, 1.04, lookZ],
      handTiltX,
    };
  }

  // 横屏：默认俯角约 55.8°（明显更向下）且距离紧凑至 ~3.04m，将视口重心前移确保 14 张大号手牌完全高于底栏不遮挡
  // 极窄横屏（如 4:3 / 5:4）轻微后退补偿，确保 14 张大号手牌两侧始终留白不裁边
  const narrowBoost = safeAspect < 1.48 ? Math.min(0.24, (1.48 - safeAspect) * 0.42) : 0;
  const y = samplePiecewise(3.16, 3.56, 4.44, h) + narrowBoost * 0.85;
  const z = samplePiecewise(2.06, 1.92, 1.78, h) + narrowBoost * 0.65;
  const lookZ = samplePiecewise(0.16, 0.21, 0.20, h);
  const handTiltX = samplePiecewise(-0.84, -0.96, -1.08, h);

  return {
    pos: [0, y, z],
    lookAt: [0, 1.04, lookZ],
    handTiltX,
  };
}
