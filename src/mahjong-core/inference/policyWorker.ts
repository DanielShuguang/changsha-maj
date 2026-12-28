import { existsSync, readFileSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { parentPort } from 'node:worker_threads';
import { buildSuitTable, TABLE_BYTES } from '../lookup/suitTable.ts';
import { createPureOnnxRuntime, PureOnnxTensor } from './pureOnnx.ts';

if (!parentPort) {
  throw new Error('policyWorker 必须在 worker_threads 上下文中运行');
}

const port = parentPort;
const runtime = createPureOnnxRuntime();
let session: Awaited<ReturnType<typeof runtime.InferenceSession.create>> | null = null;

interface InitMsg {
  type: 'init';
  id: number;
  bytes: Uint8Array;
}

interface RunMsg {
  type: 'run';
  id: number;
  feeds: Array<{ name: string; data: Float32Array; dims: number[] }>;
}

interface ReleaseMsg {
  type: 'release';
  id: number;
}

interface LoadSuitTableMsg {
  type: 'loadSuitTable';
  id: number;
  tablePath: string;
}

type WorkerRequest = InitMsg | RunMsg | ReleaseMsg | LoadSuitTableMsg;

port.on('message', async (msg: WorkerRequest) => {
  try {
    if (msg.type === 'loadSuitTable') {
      const full = resolve(msg.tablePath);
      let buffer: SharedArrayBuffer;
      if (existsSync(full) && statSync(full).size === TABLE_BYTES) {
        buffer = new SharedArrayBuffer(TABLE_BYTES);
        new Uint8Array(buffer).set(readFileSync(full));
      } else {
        const built = buildSuitTable();
        buffer = built.costs.buffer as SharedArrayBuffer;
      }
      port.postMessage({ type: 'suitTableResult', id: msg.id, buffer });
      return;
    }
    if (msg.type === 'init') {
      if (session) {
        await session.release();
        session = null;
      }
      session = await runtime.InferenceSession.create(msg.bytes);
      port.postMessage({ type: 'ok', id: msg.id });
      return;
    }
    if (msg.type === 'run') {
      if (!session) throw new Error('ONNX Worker 会话尚未初始化');
      const feeds: Record<string, PureOnnxTensor> = {};
      for (const f of msg.feeds) {
        feeds[f.name] = new PureOnnxTensor('float32', f.data, f.dims);
      }
      const rawOut = await session.run(feeds);
      const outputs: Array<{ name: string; data: Float32Array; dims: number[] }> = [];
      const seenBuffers = new Set<ArrayBufferLike>();
      const transfers: ArrayBuffer[] = [];
      for (const [name, tensor] of Object.entries(rawOut)) {
        const t = tensor as PureOnnxTensor;
        outputs.push({ name, data: t.data, dims: t.dims });
        const buf = t.data.buffer;
        if (
          buf instanceof ArrayBuffer &&
          t.data.byteOffset === 0 &&
          t.data.byteLength === buf.byteLength &&
          !seenBuffers.has(buf)
        ) {
          seenBuffers.add(buf);
          transfers.push(buf);
        }
      }
      port.postMessage({ type: 'runResult', id: msg.id, outputs }, transfers);
      return;
    }
    if (msg.type === 'release') {
      if (session) {
        await session.release();
        session = null;
      }
      port.postMessage({ type: 'ok', id: msg.id });
    }
  } catch (err) {
    port.postMessage({
      type: 'err',
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
