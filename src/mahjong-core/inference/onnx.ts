import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, decodeAction, type Action } from '../engine/RuleAdapter.ts';
import {
  CHANNELS_V6,
  FEATURE_VERSION_V6,
  encodeBatch, type PlayerView,
} from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

type Tensor = { data: unknown; dims: readonly number[] };
type Session<T> = { run(feeds: Record<string, T>): Promise<Record<string, Tensor>>; release(): Promise<void> };
export type Runtime<T extends Tensor> = {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => T;
  InferenceSession: { create(bytes: Uint8Array): Promise<Session<T>> };
};
export interface ModelInfo {
  arch?: string;
  sha256: string;
  featureVersion: number;
  actionVersion: number;
  actionIds: Record<string, number>;
  channels: number;
  tiles: number;
  actionCount: number;
  embeddingSize: number;
  smoke: boolean;
  outputs?: string[];
}

export interface PolicyPrediction {
  id: number;
  action: Action;
  value: number;
  embedding: Float32Array;
  logits: Float32Array;
  /** Gen 4.2 171 维动作期望收益估值（真实分数尺度）。 */
  actionQ?: Float32Array;
  /** Gen 4.2 27 种牌打出后放铳概率（0~1）。 */
  danger?: Float32Array;
  /** Gen 4.2 三家对手下一步出牌分布（3×27=81）。 */
  opponentDiscard?: Float32Array;
  /** Gen 4.2 副露计划分布（4×27=108）。 */
  meldPlan?: Float32Array;
  /** Gen 4.2 三家对手暗手持有概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  handEstimate?: Float32Array;
  /** Gen 4.2 三家对手听口概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  waitEstimate?: Float32Array;
  /** Gen 4.2 三家对手是否听牌概率（3，按相对座位 1/2/3 排列）。 */
  oppTenpai?: Float32Array;
  /** Gen 4.2 三家对手听牌最大番数威胁估计（3，归一化 /12）。 */
  oppThreat?: Float32Array;
}

/** 拒绝截断张量、错误批次和非有限预测，防止异常值被解释为有效决策。 */
function checked(tensor: Tensor | undefined, batch: number, width: number): Float32Array {
  if (!tensor || tensor.dims.length !== 2 || tensor.dims[0] !== batch || tensor.dims[1] !== width ||
      !(tensor.data instanceof Float32Array) || tensor.data.length !== batch * width ||
      !tensor.data.every(Number.isFinite)) throw new Error('模型输出维度或数值异常');
  return tensor.data;
}

/** 由宿主注入 ONNX Runtime，校验 Gen 4.2 (V6 / 164 通道 / 11 输出) 摘要与接口版本。 */
export async function loadPolicy<T extends Tensor>(
  runtime: Runtime<T>, bytes: Uint8Array, info: ModelInfo, table: SuitTable,
) {
  const validFeature = info.featureVersion === FEATURE_VERSION_V6 && info.channels === CHANNELS_V6;
  if (info.smoke !== false || !validFeature || info.actionVersion !== ACTION_SPACE_VERSION ||
      info.tiles !== 27 || info.actionCount !== ACTION_COUNT || info.embeddingSize !== 128 ||
      Object.entries(ACTION_ID).some(([name, id]) => info.actionIds?.[name] !== id)) {
    throw new Error('模型版本或动作协议不兼容');
  }
  const featureVersion = info.featureVersion;
  const channels = info.channels;
  const data: Uint8Array<ArrayBuffer> =
    bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? (bytes as Uint8Array<ArrayBuffer>)
      : Uint8Array.from(bytes);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  const hex = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
  if (hex !== info.sha256) throw new Error('模型摘要不一致');
  const session = await runtime.InferenceSession.create(data);

  return {
    /** 输入一次可包括多桌玩家。输出仅作建议，提交时由 RuleAdapter 再按当前座位校验。 */
    async predict(views: PlayerView[]): Promise<PolicyPrediction[]> {
      const { features, legal_action_mask, batch } = encodeBatch(views, table, featureVersion);
      const feeds: Record<string, T> = {
        features: new runtime.Tensor('float32', features, [batch, channels, 27]),
        legal_action_mask: new runtime.Tensor('float32', legal_action_mask, [batch, ACTION_COUNT]),
      };
      const outputs = await session.run(feeds);
      const logits = checked(outputs.logits, batch, ACTION_COUNT);
      const values = checked(outputs.value, batch, 1);
      const vectors = checked(outputs.embedding, batch, 128);
      const actionQ = checked(outputs.action_q, batch, ACTION_COUNT);
      const danger = checked(outputs.danger, batch, 27);
      const opponentDiscard = checked(outputs.opponent_discard, batch, 81);
      const meldPlan = checked(outputs.meld_plan, batch, 108);
      const handEstimate = checked(outputs.hand_estimate, batch, 81);
      const waitEstimate = checked(outputs.wait_estimate, batch, 81);
      const oppTenpai = checked(outputs.opp_tenpai, batch, 3);
      const oppThreat = checked(outputs.opp_threat, batch, 3);

      const results: PolicyPrediction[] = [];
      for (let i = 0; i < batch; i++) {
        const view = views[i];
        const offset = i * ACTION_COUNT;
        let id = -1;
        // 独立使用规则掩码再过滤一次，分数相同按较小编号选择。
        for (let j = 0; j < ACTION_COUNT; j++) {
          if (legal_action_mask[offset + j] && view.legal_action_mask[j] &&
              (id < 0 || logits[offset + j] > logits[offset + id])) id = j;
        }
        results.push({
          id,
          action: decodeAction(view, id),
          value: values[i],
          embedding: batch === 1 ? vectors : vectors.slice(i * 128, (i + 1) * 128),
          logits: batch === 1 ? logits : logits.slice(offset, offset + ACTION_COUNT),
          actionQ: batch === 1 ? actionQ : actionQ.slice(offset, offset + ACTION_COUNT),
          danger: batch === 1 ? danger : danger.slice(i * 27, (i + 1) * 27),
          opponentDiscard: batch === 1 ? opponentDiscard : opponentDiscard.slice(i * 81, (i + 1) * 81),
          meldPlan: batch === 1 ? meldPlan : meldPlan.slice(i * 108, (i + 1) * 108),
          handEstimate: batch === 1 ? handEstimate : handEstimate.slice(i * 81, (i + 1) * 81),
          waitEstimate: batch === 1 ? waitEstimate : waitEstimate.slice(i * 81, (i + 1) * 81),
          oppTenpai: batch === 1 ? oppTenpai : oppTenpai.slice(i * 3, (i + 1) * 3),
          oppThreat: batch === 1 ? oppThreat : oppThreat.slice(i * 3, (i + 1) * 3),
        });
      }
      return results;
    },

    /** 对局服务切换模型或退出时释放运行时资源。 */
    async release() {
      await session.release();
    },
  };
}
