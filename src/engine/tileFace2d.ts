import type { TileBackStyle, TileCode } from '../shared/types';
import { tileRank, tileSuit } from '../shared/mahjongRules';

const CN_DIGITS = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

/** 麻将牌源分辨率（2x 逻辑坐标 256×336 -> 512×672，高于 3D 图集 420×552 槽位，启动内存与绘制耗时降为 1/4）。 */
export const TILE_FACE_WIDTH = 512;
export const TILE_FACE_HEIGHT = 672;
const LOGICAL_W = 256;
const LOGICAL_H = 336;
const PIXEL_SCALE = TILE_FACE_WIDTH / LOGICAL_W;

const INK_WAN_NUM = '#080b12';
const INK_RED = '#c2120e';
const INK_GREEN = '#05662f';
const INK_BLUE = '#073880';
const INK_GOLD = '#c9932e';
const INK_OUTLINE = '#06130c';

const BACK_COLORS: Record<
  TileBackStyle,
  { main: string; deep: string; rim: string; inner: string; highlight: string }
> = {
  jade: {
    main: '#247353',
    deep: '#19543c',
    rim: '#164532',
    inner: '#34916b',
    highlight: 'rgba(204, 245, 224, 0.24)',
  },
  amber: {
    main: '#b87d28',
    deep: '#8e5d19',
    rim: '#734912',
    inner: '#d3983f',
    highlight: 'rgba(255, 236, 194, 0.24)',
  },
  azure: {
    main: '#28578a',
    deep: '#1d4169',
    rim: '#163352',
    inner: '#3c71aa',
    highlight: 'rgba(202, 228, 255, 0.24)',
  },
};

/** 绘制传统雕刻竹节（粗轮廓 + 双节高光），支持旋转拼接用于八条 M/W 结构。 */
function drawBambooStick(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
  angle = 0,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);

  ctx.fillStyle = 'rgba(40, 28, 16, 0.14)';
  ctx.beginPath();
  ctx.roundRect(-w / 2 + 1.5, -h / 2 + 2, w, h, w * 0.44);
  ctx.fill();

  const drawW = w * 1.12;
  const halfW = drawW / 2;
  const halfH = h / 2;
  const waist = halfW * 0.82;
  ctx.fillStyle = color;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.8;

  ctx.beginPath();
  ctx.moveTo(-halfW * 0.86, -halfH);
  ctx.quadraticCurveTo(0, -halfH - 2, halfW * 0.86, -halfH);
  ctx.quadraticCurveTo(halfW, -halfH * 0.45, waist, 0);
  ctx.quadraticCurveTo(halfW, halfH * 0.45, halfW * 0.86, halfH);
  ctx.quadraticCurveTo(0, halfH + 2, -halfW * 0.86, halfH);
  ctx.quadraticCurveTo(-halfW, halfH * 0.45, -waist, 0);
  ctx.quadraticCurveTo(-halfW, -halfH * 0.45, -halfW * 0.86, -halfH);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f2ead8';
  ctx.beginPath();
  ctx.roundRect(-waist * 0.72, -2.4, waist * 1.44, 4.8, 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(245, 238, 222, 0.78)';
  ctx.beginPath();
  ctx.roundRect(-drawW * 0.095, -halfH * 0.72, drawW * 0.19, halfH * 0.5, drawW * 0.08);
  ctx.roundRect(-drawW * 0.095, halfH * 0.22, drawW * 0.19, halfH * 0.5, drawW * 0.08);
  ctx.fill();

  ctx.restore();
}

/** 一条（幺鸡）：传统绿羽红冠蓝尾雀鸟，轮廓分明、缩小时一眼辨识。 */
function drawBirdOneTiao(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
  ctx.save();
  ctx.translate(cx, cy);

  ctx.strokeStyle = INK_GREEN;
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(-64, 86);
  ctx.quadraticCurveTo(0, 72, 68, 92);
  ctx.stroke();

  ctx.fillStyle = INK_RED;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(-18, 28);
  ctx.lineTo(-68, 84);
  ctx.lineTo(-24, 66);
  ctx.lineTo(-10, 108);
  ctx.lineTo(14, 68);
  ctx.lineTo(54, 96);
  ctx.lineTo(36, 30);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = INK_BLUE;
  ctx.beginPath();
  ctx.moveTo(-8, 44);
  ctx.lineTo(-34, 88);
  ctx.lineTo(0, 74);
  ctx.lineTo(28, 86);
  ctx.lineTo(18, 44);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = INK_GREEN;
  ctx.beginPath();
  ctx.ellipse(2, 8, 46, 54, -0.14, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f6f0e2';
  ctx.beginPath();
  ctx.ellipse(14, 14, 24, 34, 0.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = INK_GREEN;
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.strokeStyle = INK_GOLD;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(10, 8, 17, -0.5, 1.5);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(16, 22, 14, -0.4, 1.4);
  ctx.stroke();

  ctx.fillStyle = INK_GREEN;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.arc(-8, -58, 30, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.arc(-4, -90, 11, 0, Math.PI * 2);
  ctx.arc(12, -84, 10, 0, Math.PI * 2);
  ctx.arc(22, -72, 8.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.moveTo(-34, -64);
  ctx.lineTo(-68, -52);
  ctx.lineTo(-32, -44);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#fbf7ec';
  ctx.beginPath();
  ctx.arc(-16, -62, 9, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#12151a';
  ctx.beginPath();
  ctx.arc(-18, -62, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(-19.5, -63.5, 1.8, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.ellipse(-20, 6, 13, 24, 0.15, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

/** 传统雕刻筒子圆饼：外环深边 + 内圈花瓣齿纹 + 同心圆心。 */
function drawTongCircle(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  color: string,
  big = false,
): void {
  ctx.save();
  ctx.translate(x, y);

  ctx.fillStyle = 'rgba(40, 26, 14, 0.14)';
  ctx.beginPath();
  ctx.arc(1.5, 2, r, 0, Math.PI * 2);
  ctx.fill();

  const rr = big ? r : r * 1.06;
  ctx.fillStyle = color;
  ctx.strokeStyle = '#0c1824';
  ctx.lineWidth = big ? 3.4 : 2.6;
  ctx.beginPath();
  ctx.arc(0, 0, rr, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  ctx.strokeStyle = '#f4eddd';
  ctx.lineWidth = big ? 5.2 : Math.max(2.6, rr * 0.095);
  ctx.beginPath();
  ctx.arc(0, 0, rr * 0.72, 0, Math.PI * 2);
  ctx.stroke();

  if (big) {
    ctx.fillStyle = '#f4eddd';
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * rr * 0.85, Math.sin(a) * rr * 0.85, 4.8, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = INK_RED;
    ctx.beginPath();
    ctx.arc(0, 0, rr * 0.58, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#f4eddd';
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      ctx.save();
      ctx.rotate(a);
      ctx.beginPath();
      ctx.ellipse(rr * 0.37, 0, rr * 0.125, rr * 0.075, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.fillStyle = INK_BLUE;
    ctx.beginPath();
    ctx.arc(0, 0, rr * 0.25, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#f0c458';
    ctx.beginPath();
    ctx.arc(0, 0, rr * 0.13, 0, Math.PI * 2);
    ctx.fill();
  } else {
    const petals = 6;
    ctx.fillStyle = '#f4eddd';
    for (let i = 0; i < petals; i++) {
      const a = (i / petals) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * rr * 0.46, Math.sin(a) * rr * 0.46, Math.max(2.1, rr * 0.082), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, rr * 0.31, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f4eddd';
    ctx.beginPath();
    ctx.arc(0, 0, rr * 0.15, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function paintTileFaceLogical(ctx: CanvasRenderingContext2D, safeCode: TileCode): void {
  const bgGrad = ctx.createRadialGradient(128, 152, 24, 128, 168, 224);
  bgGrad.addColorStop(0, '#f4ede0');
  bgGrad.addColorStop(0.76, '#ece3d0');
  bgGrad.addColorStop(1, '#ddd1b9');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

  ctx.strokeStyle = 'rgba(72, 56, 38, 0.86)';
  ctx.lineWidth = 5.4;
  ctx.beginPath();
  ctx.roundRect(5.5, 5.5, LOGICAL_W - 11, LOGICAL_H - 11, 12);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(255, 250, 238, 0.55)';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.roundRect(10.5, 10.5, LOGICAL_W - 21, LOGICAL_H - 21, 9);
  ctx.stroke();

  const suit = tileSuit(safeCode);
  const rank = tileRank(safeCode);

  const indexColor = suit === 'wan' ? INK_RED : suit === 'tiao' ? INK_GREEN : INK_BLUE;
  ctx.save();
  ctx.font = '900 46px "Noto Sans SC", "Microsoft YaHei", "PingFang SC", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 5.6;
  ctx.strokeStyle = 'rgba(244, 237, 224, 0.96)';
  ctx.strokeText(String(rank), 12, 7);
  ctx.fillStyle = indexColor;
  ctx.fillText(String(rank), 12, 7);
  ctx.lineWidth = 2.0;
  ctx.strokeStyle = indexColor;
  ctx.strokeText(String(rank), 12, 7);
  ctx.restore();

  if (suit === 'wan') {
    const numChar = CN_DIGITS[rank - 1];
    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    ctx.font = '900 118px "Noto Serif SC", "Songti SC", "SimSun", "STSong", "Microsoft YaHei", serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.fillText(numChar, 130, 112);
    ctx.strokeStyle = INK_WAN_NUM;
    ctx.lineWidth = rank === 1 ? 12 : rank === 2 ? 11 : rank === 3 ? 9.5 : 5;
    ctx.strokeText(numChar, 128, 109);
    ctx.fillStyle = INK_WAN_NUM;
    ctx.fillText(numChar, 128, 109);

    ctx.font = '900 130px "Noto Serif SC", "Songti SC", "SimSun", "STSong", "Microsoft YaHei", serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.fillText('萬', 130, 244);
    ctx.strokeStyle = '#921612';
    ctx.lineWidth = 4.2;
    ctx.strokeText('萬', 128, 241);
    ctx.fillStyle = INK_RED;
    ctx.fillText('萬', 128, 241);
    ctx.restore();
  } else if (suit === 'tiao') {
    if (rank === 1) {
      drawBirdOneTiao(ctx, 132, 178);
    } else if (rank === 2) {
      drawBambooStick(ctx, 128, 104, 34, 116, INK_GREEN);
      drawBambooStick(ctx, 128, 236, 34, 116, INK_BLUE);
    } else if (rank === 3) {
      drawBambooStick(ctx, 128, 98, 32, 108, INK_BLUE);
      drawBambooStick(ctx, 76, 232, 32, 108, INK_GREEN);
      drawBambooStick(ctx, 180, 232, 32, 108, INK_GREEN);
    } else if (rank === 4) {
      drawBambooStick(ctx, 78, 104, 31, 108, INK_BLUE);
      drawBambooStick(ctx, 178, 104, 31, 108, INK_GREEN);
      drawBambooStick(ctx, 78, 234, 31, 108, INK_GREEN);
      drawBambooStick(ctx, 178, 234, 31, 108, INK_BLUE);
    } else if (rank === 5) {
      drawBambooStick(ctx, 64, 102, 28, 102, INK_GREEN);
      drawBambooStick(ctx, 192, 102, 28, 102, INK_BLUE);
      drawBambooStick(ctx, 128, 170, 30, 108, INK_RED);
      drawBambooStick(ctx, 64, 238, 28, 102, INK_BLUE);
      drawBambooStick(ctx, 192, 238, 28, 102, INK_GREEN);
    } else if (rank === 6) {
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 102, 28, 106, INK_GREEN);
        drawBambooStick(ctx, x, 236, 28, 106, INK_GREEN);
      }
    } else if (rank === 7) {
      drawBambooStick(ctx, 128, 68, 27, 82, INK_RED);
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 166, 26, 84, INK_GREEN);
        drawBambooStick(ctx, x, 264, 26, 84, INK_BLUE);
      }
    } else if (rank === 8) {
      const spanX = 44;
      const stickH = 95;
      const tilt = Math.atan2(spanX, 94);
      for (const side of [-1, 1]) {
        const baseY = 172 + side * 62;
        for (let i = 0; i < 4; i++) {
          const x = 128 + (i - 1.5) * spanX;
          const angle = side * (i % 2 === 0 ? -1 : 1) * tilt;
          drawBambooStick(ctx, x, baseY, 22, stickH, INK_GREEN, angle);
        }
      }
    } else {
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 72, 26, 78, INK_RED);
        drawBambooStick(ctx, x, 170, 26, 78, INK_BLUE);
        drawBambooStick(ctx, x, 268, 26, 78, INK_GREEN);
      }
    }
  } else {
    if (rank === 1) {
      drawTongCircle(ctx, 128, 176, 84, INK_GREEN, true);
    } else if (rank === 2) {
      drawTongCircle(ctx, 128, 106, 50, INK_GREEN);
      drawTongCircle(ctx, 128, 238, 50, INK_BLUE);
    } else if (rank === 3) {
      drawTongCircle(ctx, 72, 86, 40, INK_BLUE);
      drawTongCircle(ctx, 128, 172, 40, INK_RED);
      drawTongCircle(ctx, 184, 258, 40, INK_GREEN);
    } else if (rank === 4) {
      drawTongCircle(ctx, 76, 106, 42, INK_BLUE);
      drawTongCircle(ctx, 180, 106, 42, INK_GREEN);
      drawTongCircle(ctx, 76, 236, 42, INK_GREEN);
      drawTongCircle(ctx, 180, 236, 42, INK_BLUE);
    } else if (rank === 5) {
      drawTongCircle(ctx, 68, 90, 36, INK_BLUE);
      drawTongCircle(ctx, 188, 90, 36, INK_GREEN);
      drawTongCircle(ctx, 128, 172, 36, INK_RED);
      drawTongCircle(ctx, 68, 254, 36, INK_GREEN);
      drawTongCircle(ctx, 188, 254, 36, INK_BLUE);
    } else if (rank === 6) {
      drawTongCircle(ctx, 78, 86, 35, INK_GREEN);
      drawTongCircle(ctx, 178, 86, 35, INK_GREEN);
      drawTongCircle(ctx, 78, 192, 35, INK_RED);
      drawTongCircle(ctx, 178, 192, 35, INK_RED);
      drawTongCircle(ctx, 78, 270, 35, INK_RED);
      drawTongCircle(ctx, 178, 270, 35, INK_RED);
    } else if (rank === 7) {
      drawTongCircle(ctx, 71, 78, 28.5, INK_GREEN);
      drawTongCircle(ctx, 132, 98, 28.5, INK_GREEN);
      drawTongCircle(ctx, 194, 118, 28.5, INK_GREEN);
      drawTongCircle(ctx, 78, 196, 32.5, INK_RED);
      drawTongCircle(ctx, 178, 196, 32.5, INK_RED);
      drawTongCircle(ctx, 78, 272, 32.5, INK_RED);
      drawTongCircle(ctx, 178, 272, 32.5, INK_RED);
    } else if (rank === 8) {
      for (const y of [66, 135, 204, 273]) {
        drawTongCircle(ctx, 78, y, 31, INK_BLUE);
        drawTongCircle(ctx, 178, y, 31, INK_BLUE);
      }
    } else {
      for (const x of [62, 128, 194]) {
        drawTongCircle(ctx, x, 80, 30, INK_GREEN);
        drawTongCircle(ctx, x, 172, 30, INK_RED);
        drawTongCircle(ctx, x, 264, 30, INK_BLUE);
      }
    }
  }
}

const faceCanvasCache = new Map<TileCode, HTMLCanvasElement>();
const previewCanvasCache = new Map<TileCode, HTMLCanvasElement>();
const faceDataUrlCache = new Map<TileCode, string>();
const backCanvasCache = new Map<TileBackStyle, HTMLCanvasElement>();
const backDataUrlCache = new Map<TileBackStyle, string>();

/** 渲染 512×672 麻将牌面（供 3D 图集采样；图集建成后可调用 clearTileFaceCanvasCache 释放内存）。 */
export function renderTileFaceCanvas(code: TileCode): HTMLCanvasElement {
  const safeCode = Math.max(0, Math.min(26, Math.floor(code)));
  const cached = faceCanvasCache.get(safeCode);
  if (cached) return cached;

  const canvas = document.createElement('canvas');
  canvas.width = TILE_FACE_WIDTH;
  canvas.height = TILE_FACE_HEIGHT;
  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.scale(PIXEL_SCALE, PIXEL_SCALE);
  paintTileFaceLogical(ctx, safeCode);

  faceCanvasCache.set(safeCode, canvas);
  return canvas;
}

/** 释放 3D 图集构建期间缓存的 512×672 临时牌面画布，避免常驻数十 MB 内存。 */
export function clearTileFaceCanvasCache(): void {
  faceCanvasCache.clear();
}

/** 获取 256×336 轻量预览画布（供悬停大图与 2D DataURL 编码复用，内存仅原 1024×1344 的 1/16）。 */
export function renderTileFacePreview(code: TileCode): HTMLCanvasElement {
  const safeCode = Math.max(0, Math.min(26, Math.floor(code)));
  const cached = previewCanvasCache.get(safeCode);
  if (cached) return cached;

  const preview = document.createElement('canvas');
  preview.width = LOGICAL_W;
  preview.height = LOGICAL_H;
  const ctx = preview.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  const hiRes = faceCanvasCache.get(safeCode);
  if (hiRes) {
    ctx.drawImage(hiRes, 0, 0, LOGICAL_W, LOGICAL_H);
  } else {
    paintTileFaceLogical(ctx, safeCode);
  }
  previewCanvasCache.set(safeCode, preview);
  return preview;
}

/** 获取 2D 组件共用的牌面 DataURL（零 Three.js 依赖，自动缓存）。 */
export function getTileFaceDataUrl(code: TileCode): string {
  const safeCode = Math.max(0, Math.min(26, Math.floor(code)));
  const cached = faceDataUrlCache.get(safeCode);
  if (cached) return cached;
  const url = renderTileFacePreview(safeCode).toDataURL('image/png');
  faceDataUrlCache.set(safeCode, url);
  return url;
}

/** 与 2D 手牌共用的玉色牌背。四周留出纯色边，供倒角和侧壁采样。 */
export function renderTileBackCanvas(style: TileBackStyle): HTMLCanvasElement {
  const cached = backCanvasCache.get(style);
  if (cached) return cached;

  const c = BACK_COLORS[style];
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 336;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = c.deep;
  ctx.fillRect(0, 0, 256, 336);
  const grad = ctx.createRadialGradient(90, 90, 14, 116, 144, 202);
  grad.addColorStop(0, c.inner);
  grad.addColorStop(0.64, c.main);
  grad.addColorStop(1, c.deep);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.roundRect(9, 9, 238, 318, 20);
  ctx.fill();

  ctx.strokeStyle = c.rim;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.roundRect(10, 10, 236, 316, 18);
  ctx.stroke();
  ctx.strokeStyle = c.highlight;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(14, 15, 228, 308, 15);
  ctx.stroke();

  ctx.translate(128, 168);
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(0, 0, 65, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = c.highlight;
  ctx.beginPath();
  ctx.moveTo(0, -6);
  ctx.bezierCurveTo(20, -6, 44, 32, 25, 39);
  ctx.bezierCurveTo(16, 43, 8, 36, 0, 36);
  ctx.bezierCurveTo(-8, 36, -16, 43, -25, 39);
  ctx.bezierCurveTo(-44, 32, -20, -6, 0, -6);
  ctx.closePath();
  ctx.fill();
  for (const sign of [-1, 1]) {
    ctx.beginPath();
    ctx.ellipse(sign * 15, -29, 11, 16, sign * 0.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(sign * 39, -7, 10, 14, sign * 0.46, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(0, sign * 78);
    ctx.lineTo(8, sign * 91);
    ctx.lineTo(0, sign * 104);
    ctx.lineTo(-8, sign * 91);
    ctx.closePath();
    ctx.fill();
  }

  backCanvasCache.set(style, canvas);
  return canvas;
}

export function getTileBackDataUrl(style: TileBackStyle = 'jade'): string {
  const cached = backDataUrlCache.get(style);
  if (cached) return cached;
  const url = renderTileBackCanvas(style).toDataURL('image/png');
  backDataUrlCache.set(style, url);
  return url;
}
