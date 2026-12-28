import * as THREE from 'three/webgpu';
import { clamp, color, dot, instancedDynamicBufferAttribute, mix, normalWorld, texture, uv, vec3 } from 'three/tsl';
import type { TileBackStyle, TileCode } from '../shared/types';
import {
  clearTileFaceCanvasCache,
  getTileBackDataUrl,
  getTileFaceDataUrl,
  renderTileBackCanvas,
  renderTileFaceCanvas,
  renderTileFacePreview,
  TILE_FACE_HEIGHT,
  TILE_FACE_WIDTH,
} from './tileFace2d';

export {
  clearTileFaceCanvasCache,
  getTileBackDataUrl,
  getTileFaceDataUrl,
  renderTileBackCanvas,
  renderTileFaceCanvas,
  renderTileFacePreview,
  TILE_FACE_HEIGHT,
  TILE_FACE_WIDTH,
};

/**
 * 渲染全部 27 张麻将牌的高清总览校验图（3 行 × 9 列：万、条、筒）。
 * 供开发验收与质量检查直接导出。
 */
export function renderAllTilesPreviewSheet(): HTMLCanvasElement {
  const cols = 9;
  const rows = 3;
  const tileW = 200;
  const tileH = 262;
  const gapX = 20;
  const gapY = 38;
  const padX = 48;
  const padTop = 104;
  const padBottom = 56;
  const width = padX * 2 + cols * tileW + (cols - 1) * gapX;
  const height = padTop + padBottom + rows * tileH + (rows - 1) * gapY;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;

  // 深胡桃木茶馆陈列底板
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, '#1e130c');
  bg.addColorStop(1, '#120b07');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = 'rgba(201, 164, 92, 0.45)';
  ctx.lineWidth = 3;
  ctx.strokeRect(18, 18, width - 36, height - 36);

  ctx.fillStyle = '#f6ecd7';
  ctx.font = '900 34px "Noto Serif SC", "Songti SC", serif';
  ctx.textAlign = 'center';
  ctx.fillText('岳麓茶馆 · 全部 27 种麻将牌高清校验总览（1024×1344 源纹理）', width / 2, 62);

  const rowTitles = ['万字（0–8）', '条子（9–17 · 重点校验一条/六条/七条/八条/九条）', '筒子（18–26 · 重点校验六筒/七筒/八筒/九筒）'];
  for (let row = 0; row < rows; row++) {
    const yBase = padTop + row * (tileH + gapY);
    ctx.fillStyle = '#d7b670';
    ctx.font = 'bold 18px "Noto Sans SC", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(rowTitles[row], padX, yBase - 12);

    for (let col = 0; col < cols; col++) {
      const code = row * 9 + col;
      const x = padX + col * (tileW + gapX);
      const y = yBase;

      // 立体厚度底座
      ctx.fillStyle = '#247353';
      ctx.beginPath();
      ctx.roundRect(x - 2, y + 6, tileW + 4, tileH + 4, 14);
      ctx.fill();

      ctx.fillStyle = '#d9cfb8';
      ctx.beginPath();
      ctx.roundRect(x, y + 3, tileW, tileH + 2, 13);
      ctx.fill();

      // 牌面原图
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(x, y, tileW, tileH, 12);
      ctx.clip();
      ctx.drawImage(renderTileFaceCanvas(code), x, y, tileW, tileH);
      ctx.restore();

      ctx.strokeStyle = 'rgba(70, 48, 28, 0.35)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(x, y, tileW, tileH, 12);
      ctx.stroke();
    }
  }
  return canvas;
}

const ATLAS_W = 4096;
const ATLAS_H = 2048;
const ATLAS_COLS = 9;
const ATLAS_CELL_W = 452;
const ATLAS_CELL_H = 680;
const ATLAS_TILE_W = 420;
const ATLAS_TILE_H = 552;
const ATLAS_PAD_X = (ATLAS_CELL_W - ATLAS_TILE_W) / 2;
const ATLAS_PAD_Y = (ATLAS_CELL_H - ATLAS_TILE_H) / 2;

export type TileAtlasUvRect = readonly [number, number, number, number];

const TILE_SIZE = { w: 0.136, h: 0.184, d: 0.092 };
const FACE_OFFSET = 0.0005;

/** 用同一组圆角轮廓生成牌身和背板，接缝共边，省去两片不可见的内盖。 */
export function createTileGeometry() {
  const { w, h, d } = TILE_SIZE;
  const radius = 0.018;
  const bevel = 0.0065;
  const seamZ = -d * 0.18;
  const steps = 3;
  const ringSize = 4 * (steps + 1);

  function surface(part: 'body' | 'back' | 'face') {
    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    // 背板绕 Y 轴转半圈，保证从背面看 UV 及三角形绕序均为正向。
    const side = part === 'back' ? -1 : 1;

    function ring(z: number, inset: number, slope: number, shade = 1) {
      const start = positions.length / 3;
      const r = radius - inset;
      for (let corner = 0; corner < 4; corner++) {
        const cx = (corner === 0 || corner === 3 ? 1 : -1) * (w / 2 - radius);
        const cy = (corner < 2 ? 1 : -1) * (h / 2 - radius);
        for (let i = 0; i <= steps; i++) {
          const angle = (corner + i / steps) * Math.PI / 2;
          const dx = Math.cos(angle);
          const dy = Math.sin(angle);
          const x = cx + r * dx;
          const y = cy + r * dy;
          positions.push(side * x, y, z);
          normals.push(side * dx * Math.cos(slope), dy * Math.cos(slope), side * Math.sin(slope));
          colors.push(shade, shade, shade);
          uvs.push(0.5 + x / (w - 2 * inset), 0.5 + y / (h - 2 * inset));
        }
      }
      if (start > 0) {
        for (let i = 0; i < ringSize; i++) {
          const a = start + i;
          const b = start + (i + 1) % ringSize;
          indices.push(a - ringSize, b - ringSize, a, a, b - ringSize, b);
        }
      }
    }

    const endZ = part === 'face' ? 0 : side * d / 2;
    if (part === 'face') {
      ring(0, bevel, Math.PI / 2);
    } else {
      // 两层材料向拼缝微收，在沟底烘入一线暗色。
      ring(seamZ, 0.0018, -Math.PI / 3, 0.58);
      ring(seamZ + side * 0.0024, 0, 0, 0.94);
      // 1/4 圆倒角，使用解析法线让高光连续经过直边和圆角。
      for (let i = 0; i <= steps; i++) {
        const slope = (i / steps) * Math.PI / 2;
        ring(endZ - side * bevel * (1 - Math.sin(slope)), bevel * (1 - Math.cos(slope)), slope);
      }
    }

    const center = positions.length / 3;
    positions.push(0, 0, endZ);
    normals.push(0, 0, side);
    colors.push(1, 1, 1);
    uvs.push(0.5, 0.5);
    const last = center - ringSize;
    for (let i = 0; i < ringSize; i++) {
      indices.push(center, last + i, last + (i + 1) % ringSize);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(indices);
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
    if (part !== 'body') geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    if (part !== 'face') geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    return geometry;
  }

  return { body: surface('body'), back: surface('back'), face: surface('face') };
}

export class TileResourcePool {
  readonly tileW = TILE_SIZE.w;
  readonly tileH = TILE_SIZE.h;
  readonly tileD = TILE_SIZE.d;
  readonly faceOffsetZ = TILE_SIZE.d / 2 + FACE_OFFSET;
  /** 实测几何组合外包围盒尺寸（确保与排版步长严格吻合、零穿插） */
  readonly actualBounds: { w: number; h: number; d: number };

  readonly bodyGeometry: THREE.BufferGeometry;
  readonly backCapGeometry: THREE.BufferGeometry;
  readonly facePlateGeometry: THREE.BufferGeometry;

  readonly bodyMaterial: THREE.MeshStandardMaterial;
  readonly backMaterials: Record<TileBackStyle, THREE.MeshStandardMaterial>;
  readonly atlasTexture: THREE.CanvasTexture;
  readonly faceMaterial: THREE.MeshBasicMaterial;
  readonly disabledFaceMaterial: THREE.MeshBasicMaterial;
  readonly highlightFaceMaterial: THREE.MeshBasicMaterial;

  private aniso: number;
  private readonly uvRects: TileAtlasUvRect[] = [];
  private readonly faceGeometries: THREE.BufferGeometry[] = [];
  private textures: THREE.Texture[] = [];

  constructor(maxAnisotropy: number) {
    this.aniso = Math.min(16, Math.max(4, maxAnisotropy));

    const { body: bodyGeo, back: backGeo, face } = createTileGeometry();
    this.bodyGeometry = bodyGeo;
    this.backCapGeometry = backGeo;
    this.facePlateGeometry = face;

    // 测量组合实体精确包围盒
    bodyGeo.computeBoundingBox();
    backGeo.computeBoundingBox();
    const fullBox = new THREE.Box3();
    if (bodyGeo.boundingBox) fullBox.union(bodyGeo.boundingBox);
    if (backGeo.boundingBox) fullBox.union(backGeo.boundingBox);
    const boxSize = new THREE.Vector3();
    fullBox.getSize(boxSize);
    this.actualBounds = {
      w: Number(boxSize.x.toFixed(4)),
      h: Number(boxSize.y.toFixed(4)),
      d: Number((boxSize.z + FACE_OFFSET).toFixed(4)),
    };

    // 哑光骨质牌身（高粗糙度 + 极低环境反射，彻底消除倒角白边反光）
    this.bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0xe6ddc9,
      vertexColors: true,
      shadowSide: THREE.DoubleSide,
      roughness: 0.82,
      metalness: 0.0,
      envMapIntensity: 0.06,
    });

    const createBackMat = (style: TileBackStyle) => {
      const tex = new THREE.CanvasTexture(renderTileBackCanvas(style));
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = this.aniso;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      this.textures.push(tex);
      return new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: tex,
        vertexColors: true,
        roughness: 0.32,
        metalness: 0,
        envMapIntensity: 0.34,
      });
    };

    this.backMaterials = {
      jade: createBackMat('jade'),
      amber: createBackMat('amber'),
      azure: createBackMat('azure'),
    };

    // 全部 27 张牌面打包为单张 4096×2048 图集（9×3），留出象牙白边防止 Mipmap 渗色。
    const atlasCanvas = document.createElement('canvas');
    atlasCanvas.width = ATLAS_W;
    atlasCanvas.height = ATLAS_H;
    const actx = atlasCanvas.getContext('2d')!;
    actx.fillStyle = '#e8dfc9';
    actx.fillRect(0, 0, ATLAS_W, ATLAS_H);
    actx.imageSmoothingEnabled = true;
    actx.imageSmoothingQuality = 'high';

    for (let code = 0; code < 27; code++) {
      const col = code % ATLAS_COLS;
      const row = Math.floor(code / ATLAS_COLS);
      const px = col * ATLAS_CELL_W + ATLAS_PAD_X;
      const py = row * ATLAS_CELL_H + ATLAS_PAD_Y;
      const src = renderTileFaceCanvas(code);
      actx.drawImage(src, px, py, ATLAS_TILE_W, ATLAS_TILE_H);

      // 8px 边缘像素外扩，防止高斜角采样高阶 Mipmap 时相邻槽位渗色
      const pad = 8;
      actx.drawImage(src, 0, 0, src.width, 2, px, py - pad, ATLAS_TILE_W, pad);
      actx.drawImage(src, 0, src.height - 2, src.width, 2, px, py + ATLAS_TILE_H, ATLAS_TILE_W, pad);
      actx.drawImage(src, 0, 0, 2, src.height, px - pad, py, pad, ATLAS_TILE_H);
      actx.drawImage(src, src.width - 2, 0, 2, src.height, px + ATLAS_TILE_W, py, pad, ATLAS_TILE_H);

      const uOffset = (px + 0.5) / ATLAS_W;
      const uScale = (ATLAS_TILE_W - 1) / ATLAS_W;
      const vOffset = 1 - (py + ATLAS_TILE_H - 0.5) / ATLAS_H;
      const vScale = (ATLAS_TILE_H - 1) / ATLAS_H;
      const rect: TileAtlasUvRect = [uOffset, vOffset, uScale, vScale];
      this.uvRects.push(rect);

      // 手牌、飞牌与实例化的牌河使用相同的圆角轮廓及 UV。
      const geo = this.facePlateGeometry.clone();
      const uvAttr = geo.attributes.uv;
      for (let i = 0; i < uvAttr.count; i++) {
        const u = uvAttr.getX(i);
        const v = uvAttr.getY(i);
        uvAttr.setXY(i, uOffset + u * uScale, vOffset + v * vScale);
      }
      uvAttr.needsUpdate = true;
      this.faceGeometries.push(geo);
    }
    // 图集构建完毕后释放 27 张临时 512×672 源画布，避免常驻内存
    clearTileFaceCanvasCache();

    this.atlasTexture = new THREE.CanvasTexture(atlasCanvas);
    this.atlasTexture.colorSpace = THREE.SRGBColorSpace;
    this.atlasTexture.anisotropy = this.aniso;
    this.atlasTexture.generateMipmaps = true;
    this.atlasTexture.minFilter = THREE.LinearMipmapLinearFilter;
    this.atlasTexture.magFilter = THREE.LinearFilter;
    this.textures.push(this.atlasTexture);

    // 牌面采用零镜面反光、跳过 ACES 过曝冲白的哑光显色材质，保证手牌/牌河/副露在任意视角下墨色饱满、绝不泛白刺眼
    this.faceMaterial = new THREE.MeshBasicMaterial({
      color: 0xf7f2e8,
      map: this.atlasTexture,
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    this.disabledFaceMaterial = new THREE.MeshBasicMaterial({
      color: 0xa49b8c,
      map: this.atlasTexture,
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    this.highlightFaceMaterial = new THREE.MeshBasicMaterial({
      color: 0xffe494,
      map: this.atlasTexture,
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
  }

  setMaxAnisotropy(maxAnisotropy: number): void {
    const next = Math.min(16, Math.max(1, maxAnisotropy));
    if (next === this.aniso) return;
    this.aniso = next;
    for (const tex of this.textures) {
      tex.anisotropy = this.aniso;
      tex.needsUpdate = true;
    }
  }

  getAtlasUvRect(code: TileCode): TileAtlasUvRect {
    const safe = Math.max(0, Math.min(26, Math.floor(code)));
    return this.uvRects[safe];
  }

  getFaceGeometry(code: TileCode): THREE.BufferGeometry {
    const safe = Math.max(0, Math.min(26, Math.floor(code)));
    return this.faceGeometries[safe];
  }

  getFaceMaterial(_code?: TileCode): THREE.MeshBasicMaterial {
    return this.faceMaterial;
  }

  getDisabledFaceMaterial(_code?: TileCode): THREE.MeshBasicMaterial {
    return this.disabledFaceMaterial;
  }

  getHighlightFaceMaterial(_code?: TileCode): THREE.MeshBasicMaterial {
    return this.highlightFaceMaterial;
  }

  /**
   * 为静态牌河/副露/亮牌 InstancedMesh 构建零反光哑光 TSL 节点材质：
   * 跳过镜面高光与 ACES 过曝压白，仅保留柔和的方向立体明暗，将整桌数十张牌面合并为 1 次 Draw Call！
   */
  createInstancedFaceMaterial(
    uvRectAttr: THREE.InstancedBufferAttribute,
    highlightAttr: THREE.InstancedBufferAttribute,
  ): THREE.MeshBasicNodeMaterial {
    const uvRect = instancedDynamicBufferAttribute<'vec4'>(uvRectAttr, 'vec4');
    const highlight = instancedDynamicBufferAttribute<'float'>(highlightAttr, 'float');
    const tileUv = uv().mul(uvRect.zw).add(uvRect.xy);
    const texSample = texture(this.atlasTexture, tileUv);

    const mat = new THREE.MeshBasicNodeMaterial({
      toneMapped: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    // 仅施加 6% 柔和方向漫射微调（无任何镜面高光、绝不过曝冲白），确保桌面平放牌河与副露清晰护眼
    const softShade = clamp(dot(normalWorld, vec3(0.2, 0.92, 0.34)), 0, 1).mul(0.06).add(0.91);
    const baseTint = mix(color(0xf7f2e8).mul(softShade), color(0xffe288), highlight);
    mat.colorNode = texSample.rgb.mul(baseTint);
    return mat;
  }

  createTileMesh(code: TileCode | null, backStyle: TileBackStyle): THREE.Group {
    const group = new THREE.Group();
    const body = new THREE.Mesh(this.bodyGeometry, this.bodyMaterial);
    const back = new THREE.Mesh(this.backCapGeometry, this.backMaterials[backStyle]);
    back.name = 'tile_back';
    group.add(body, back);

    if (code !== null && code >= 0 && code < 27) {
      const face = new THREE.Mesh(this.getFaceGeometry(code), this.faceMaterial);
      face.position.z = this.tileD / 2 + FACE_OFFSET;
      face.name = 'tile_face';
      face.userData.code = code;
      group.add(face);
    }
    return group;
  }

  dispose(): void {
    this.bodyGeometry.dispose();
    this.backCapGeometry.dispose();
    this.facePlateGeometry.dispose();
    this.faceGeometries.forEach((g) => g.dispose());
    this.bodyMaterial.dispose();
    this.faceMaterial.dispose();
    this.disabledFaceMaterial.dispose();
    this.highlightFaceMaterial.dispose();
    Object.values(this.backMaterials).forEach((m) => m.dispose());
    this.textures.forEach((t) => t.dispose());
  }
}
