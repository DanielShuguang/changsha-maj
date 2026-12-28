import assert from 'node:assert/strict';
import test from 'node:test';
import { createPureOnnxRuntime, PureOnnxTensor } from './pureOnnx.ts';
import { createWorkerPureOnnxRuntime, loadOrBuildSuitTableAsync } from './nodePolicy.ts';

function varint(v: number): number[] {
  const out: number[] = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function fieldBytes(fieldNo: number, payload: Uint8Array | number[]): number[] {
  const arr = payload instanceof Uint8Array ? Array.from(payload) : payload;
  return [...varint((fieldNo << 3) | 2), ...varint(arr.length), ...arr];
}

function fieldStr(fieldNo: number, s: string): number[] {
  return fieldBytes(fieldNo, new TextEncoder().encode(s));
}

function fieldVarint(fieldNo: number, v: number): number[] {
  return [...varint((fieldNo << 3) | 0), ...varint(v)];
}

function tensorProto(name: string, dims: number[], values: Float32Array): number[] {
  const raw = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const parts: number[] = [];
  for (const d of dims) parts.push(...fieldVarint(1, d));
  parts.push(...fieldVarint(2, 1)); // FLOAT
  if (name) parts.push(...fieldStr(8, name));
  parts.push(...fieldBytes(9, raw));
  return parts;
}

function nodeProto(op: string, inputs: string[], outputs: string[], attrs: number[][] = []): number[] {
  const parts: number[] = [];
  for (const i of inputs) parts.push(...fieldStr(1, i));
  for (const o of outputs) parts.push(...fieldStr(2, o));
  parts.push(...fieldStr(4, op));
  for (const a of attrs) parts.push(...fieldBytes(5, a));
  return parts;
}

function tensorAttr(name: string, t: number[]): number[] {
  return [...fieldStr(1, name), ...fieldBytes(5, t), ...fieldVarint(20, 4)];
}

function valueInfoProto(name: string): number[] {
  return fieldStr(1, name);
}

function buildOnnxModel(opts: {
  initializers?: number[][];
  nodes: number[][];
  outputs: string[];
}): Uint8Array {
  const graph: number[] = [];
  for (const n of opts.nodes) graph.push(...fieldBytes(1, n));
  for (const init of opts.initializers ?? []) graph.push(...fieldBytes(5, init));
  for (const out of opts.outputs) graph.push(...fieldBytes(12, valueInfoProto(out)));
  return new Uint8Array(fieldBytes(7, graph));
}

function asF32(data: unknown): Float32Array {
  assert.ok(data instanceof Float32Array);
  return data;
}

test('pureOnnx 广播快路径严格保持 ONNX 升维语义（标量与后缀均不降维）', async () => {
  const bytes = buildOnnxModel({
    nodes: [
      nodeProto('Add', ['a', 'b'], ['out_add']),
      nodeProto('Mul', ['a', 'b'], ['out_mul']),
    ],
    outputs: ['out_add', 'out_mul'],
  });
  const rt = createPureOnnxRuntime();
  const sess = await rt.InferenceSession.create(bytes);
  try {
    // 1) A[3] + B[1, 1] -> 必须升维为 [1, 3]
    const r1 = await sess.run({
      a: new PureOnnxTensor('float32', new Float32Array([1, 2, 3]), [3]),
      b: new PureOnnxTensor('float32', new Float32Array([10]), [1, 1]),
    });
    assert.deepEqual(r1.out_add.dims, [1, 3]);
    assert.deepEqual(Array.from(asF32(r1.out_add.data)), [11, 12, 13]);
    assert.deepEqual(r1.out_mul.dims, [1, 3]);
    assert.deepEqual(Array.from(asF32(r1.out_mul.data)), [10, 20, 30]);

    // 2) A[2, 3] + B[1, 1, 3] -> 必须升维为 [1, 2, 3]
    const r2 = await sess.run({
      a: new PureOnnxTensor('float32', new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]),
      b: new PureOnnxTensor('float32', new Float32Array([10, 20, 30]), [1, 1, 3]),
    });
    assert.deepEqual(r2.out_add.dims, [1, 2, 3]);
    assert.deepEqual(Array.from(asF32(r2.out_add.data)), [11, 22, 33, 14, 25, 36]);
  } finally {
    await sess.release();
  }
});

test('pureOnnx 小尺寸 2D MatMul（256 <= W < 2048）不误清空权重、不输出 NaN', async () => {
  const K = 32;
  const N = 16; // 32 * 16 = 512 (>= 256 且 < 2048，会触发 gemmOp JS 分支)
  const wData = new Float32Array(K * N).fill(0.5);
  const bytes = buildOnnxModel({
    initializers: [tensorProto('W', [K, N], wData)],
    nodes: [nodeProto('MatMul', ['X', 'W'], ['Y'])],
    outputs: ['Y'],
  });
  const rt = createPureOnnxRuntime();
  const sess = await rt.InferenceSession.create(bytes);
  try {
    const x = new PureOnnxTensor('float32', new Float32Array(K).fill(2), [1, K]);
    const out = await sess.run({ X: x });
    assert.deepEqual(out.Y.dims, [1, N]);
    assert.ok(asF32(out.Y.data).every((v) => Number.isFinite(v) && Math.abs(v - 32) < 1e-4));
  } finally {
    await sess.release();
  }
});

test('pureOnnx + Worker 零拷贝传输不会拆空 Constant / Initializer 别名输出', async () => {
  const initVals = new Float32Array([7, 8, 9, 10]);
  const constVals = new Float32Array([1, 2, 3, 4]);
  const bytes = buildOnnxModel({
    initializers: [tensorProto('W', [4], initVals)],
    nodes: [
      nodeProto('Constant', [], ['C'], [tensorAttr('value', tensorProto('', [4], constVals))]),
      nodeProto('Identity', ['W'], ['out_w']),
      nodeProto('Identity', ['C'], ['out_c']),
    ],
    outputs: ['out_w', 'out_c'],
  });

  const rt = createWorkerPureOnnxRuntime(() => bytes);
  const sess = await rt.InferenceSession.create(bytes);
  try {
    const r1 = await sess.run({});
    assert.deepEqual(Array.from(asF32(r1.out_w.data)), [7, 8, 9, 10]);
    assert.deepEqual(Array.from(asF32(r1.out_c.data)), [1, 2, 3, 4]);

    // 第二次推理必须依旧读到完整常量（若底层 ArrayBuffer 被首次 transfer 拆空则此处全零/空）
    const r2 = await sess.run({});
    assert.deepEqual(Array.from(asF32(r2.out_w.data)), [7, 8, 9, 10]);
    assert.deepEqual(Array.from(asF32(r2.out_c.data)), [1, 2, 3, 4]);
  } finally {
    await sess.release();
  }
});

test('loadOrBuildSuitTableAsync 在独立 Worker 构建查表时不阻塞主线程事件循环', async () => {
  let maxGapMs = 0;
  let last = performance.now();
  const timer = setInterval(() => {
    const now = performance.now();
    maxGapMs = Math.max(maxGapMs, now - last);
    last = now;
  }, 40);
  try {
    const table = await loadOrBuildSuitTableAsync('build/nonexistent-suit-table-test.bin', true);
    assert.ok(table.costs.buffer instanceof SharedArrayBuffer);
    assert.equal(table.costs[0], 0);
    // 若在主线程同步构建会卡死 2000ms+，在 Worker 构建时主线程心跳间隔远小于 600ms
    assert.ok(maxGapMs < 600, `主线程事件循环最大停顿 ${Math.round(maxGapMs)}ms 过高`);
  } finally {
    clearInterval(timer);
  }
});
