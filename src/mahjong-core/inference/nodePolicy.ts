import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import type { PlayerView } from '../features/encoder.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES } from '../lookup/suitTable.ts';
import { loadPolicy, type ModelInfo, type Runtime } from './onnx.ts';
import { createPureOnnxRuntime, PureOnnxTensor } from './pureOnnx.ts';

export type LoadedPolicy = Awaited<ReturnType<typeof loadPolicy>>;

export interface ExtendedModelInfo extends ModelInfo {
  manifestSHA256?: string;
  arch?: string;
  teacher?: string;
  epoch?: number;
  valid?: Record<string, unknown>;
}

export interface NodePolicyHandle {
  modelPath: string;
  infoPath: string;
  info: ExtendedModelInfo;
  table: SuitTable;
  policy: LoadedPolicy;
  predict: LoadedPolicy['predict'];
  release: LoadedPolicy['release'];
}

const DEFAULT_TABLE_PATH = 'build/nanikiru/tables/suit-v1.bin';
const cachedSuitTables = new Map<string, SuitTable>();

/** 优先从本地二进制缓存加载单色查表（按路径全局单例缓存，杜绝每次读牌雷达重复分配 88MB / 阻塞 1.6s）。 */
export function loadOrBuildSuitTable(tablePath = DEFAULT_TABLE_PATH): SuitTable {
  const full = resolve(tablePath);
  const existing = cachedSuitTables.get(full);
  if (existing) return existing;
  let table: SuitTable;
  if (existsSync(full) && statSync(full).size === TABLE_BYTES) {
    const buf = new SharedArrayBuffer(TABLE_BYTES);
    new Uint8Array(buf).set(readFileSync(full));
    table = new SuitTable(buf);
  } else {
    table = buildSuitTable();
  }
  cachedSuitTables.set(full, table);
  return table;
}

/** 解析模型目录或 .onnx 路径，定位 Gen 4.2 权重文件（支持 .part1 分片）及同目录 model.json。 */
export function resolveModelFiles(modelDirOrPath: string): { modelPath: string; infoPath: string } {
  const target = resolve(modelDirOrPath);
  if (target.endsWith('.onnx') || /\.onnx\.part1$/.test(target)) {
    return { modelPath: target, infoPath: join(dirname(target), 'model.json') };
  }
  const single = join(target, 'Model_PPO.onnx');
  if (existsSync(single)) {
    return { modelPath: single, infoPath: join(target, 'model.json') };
  }
  return { modelPath: join(target, 'Model_PPO.onnx.part1'), infoPath: join(target, 'model.json') };
}

/** 读取单文件或按 `.part1`, `.part2` ... 顺序拼接分片 ONNX 权重。 */
function readModelBytes(modelPath: string): Uint8Array {
  if (!modelPath.endsWith('.part1')) {
    return new Uint8Array(readFileSync(modelPath));
  }
  const prefix = modelPath.slice(0, -'part1'.length);
  const chunks: Buffer[] = [];
  for (let i = 1; ; i++) {
    const partPath = `${prefix}part${i}`;
    if (!existsSync(partPath)) break;
    chunks.push(readFileSync(partPath));
  }
  return new Uint8Array(Buffer.concat(chunks));
}

/**
 * 将纯 TS/Wasm ONNX 推理卸载到独立 worker_threads，确保 AI 思考（20~70ms）完全不阻塞主线程 WS/HTTP 事件循环。
 * 空闲时自动 unref 防止挂住脚本/测试进程，请求期间自动 ref。
 */
export function createWorkerPureOnnxRuntime(): Runtime<PureOnnxTensor> {
  return {
    Tensor: PureOnnxTensor,
    InferenceSession: {
      async create(bytes: Uint8Array) {
        const worker = new Worker(new URL('./policyWorker.ts', import.meta.url));
        let nextId = 1;
        let terminated = false;
        const pending = new Map<number, { resolve: (val: unknown) => void; reject: (err: Error) => void }>();

        const settleAll = (err: Error) => {
          for (const entry of pending.values()) entry.reject(err);
          pending.clear();
        };

        worker.on('message', (msg: { type: string; id: number; outputs?: Array<{ name: string; data: Float32Array; dims: number[] }>; message?: string }) => {
          const entry = pending.get(msg.id);
          if (!entry) return;
          pending.delete(msg.id);
          if (pending.size === 0 && !terminated) worker.unref();
          if (msg.type === 'err') {
            entry.reject(new Error(msg.message || 'ONNX Worker 推理异常'));
          } else if (msg.type === 'runResult') {
            const out: Record<string, PureOnnxTensor> = {};
            for (const o of msg.outputs ?? []) {
              out[o.name] = new PureOnnxTensor('float32', o.data, o.dims);
            }
            entry.resolve(out);
          } else {
            entry.resolve(undefined);
          }
        });
        worker.on('error', (err) => {
          settleAll(err instanceof Error ? err : new Error(String(err)));
        });
        worker.on('exit', (code) => {
          terminated = true;
          if (pending.size > 0) settleAll(new Error(`ONNX Worker 提前退出 (code=${code})`));
        });

        const request = <T>(payload: Record<string, unknown>): Promise<T> => {
          if (terminated) return Promise.reject(new Error('ONNX Worker 已释放'));
          const id = nextId++;
          worker.ref();
          return new Promise<T>((resolve, reject) => {
            pending.set(id, { resolve: resolve as (val: unknown) => void, reject });
            worker.postMessage({ ...payload, id });
          });
        };

        try {
          await request<void>({ type: 'init', bytes });
        } catch (err) {
          terminated = true;
          await worker.terminate().catch(() => {});
          throw err;
        }

        return {
          async run(feeds: Record<string, PureOnnxTensor>) {
            const feedList = Object.entries(feeds).map(([name, t]) => ({
              name,
              data: t.data,
              dims: t.dims,
            }));
            return request<Record<string, PureOnnxTensor>>({ type: 'run', feeds: feedList });
          },
          async release() {
            if (terminated) return;
            try {
              await request<void>({ type: 'release' });
            } catch {
              // ignore release errors if worker already shutting down
            }
            terminated = true;
            await worker.terminate().catch(() => {});
          },
        };
      },
    },
  };
}

/** 在 Node 宿主中加载已校验的 ONNX 策略模型（默认通过 worker_threads 异步推理，异常时自动回退主线程纯 TS 引擎）。 */
export async function loadNodePolicy(
  modelDirOrPath: string,
  options: { table?: SuitTable; tablePath?: string; threads?: number; worker?: boolean } = {},
): Promise<NodePolicyHandle> {
  const { modelPath, infoPath } = resolveModelFiles(modelDirOrPath);
  if (!existsSync(modelPath)) throw new Error(`找不到 ONNX 模型文件: ${modelPath}`);
  if (!existsSync(infoPath)) throw new Error(`找不到模型描述文件: ${infoPath}`);

  const bytes = readModelBytes(modelPath);
  const info = JSON.parse(readFileSync(infoPath, 'utf8')) as ExtendedModelInfo;
  const table = options.table ?? loadOrBuildSuitTable(options.tablePath);

  const useWorker = options.worker ?? process.env.PURE_ONNX_IN_PROCESS !== '1';
  let policy: LoadedPolicy;
  if (useWorker) {
    try {
      policy = await loadPolicy(createWorkerPureOnnxRuntime(), bytes, info, table);
    } catch (err) {
      console.warn('[nodePolicy] worker_threads 初始化失败，自动回退进程内纯 TS 推理:', err instanceof Error ? err.message : err);
      policy = await loadPolicy(createPureOnnxRuntime(), bytes, info, table);
    }
  } else {
    policy = await loadPolicy(createPureOnnxRuntime(), bytes, info, table);
  }
  return {
    modelPath,
    infoPath,
    info,
    table,
    policy,
    predict: (views: PlayerView[]) => policy.predict(views),
    release: () => policy.release(),
  };
}
