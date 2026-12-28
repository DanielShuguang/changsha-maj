import {
  getDifficultyConfig,
  type AIDifficultySpec,
} from '../../shared/difficultyConfig.ts';
import type { AIDifficultyId } from '../../shared/types.ts';
import { ACTION_COUNT, ACTION_ID, decodeAction, type Action } from '../engine/RuleAdapter.ts';
import type { PlayerView } from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

export interface DifficultyPredictionInput {
  id: number;
  action: Action;
  value: number;
  logits?: Float32Array;
  actionQ?: Float32Array;
  danger?: Float32Array;
  opponentDiscard?: Float32Array;
  meldPlan?: Float32Array;
  handEstimate?: Float32Array;
  waitEstimate?: Float32Array;
  oppTenpai?: Float32Array;
  oppThreat?: Float32Array;
  worldWeights?: Float32Array;
  worldQ?: Float32Array;
  searchGain?: number;
  searchFlipProb?: number;
  thinkBudget?: number;
}

export interface DifficultyPolicyLike {
  readonly table?: SuitTable;
  predict(views: PlayerView[]): Promise<DifficultyPredictionInput[]>;
}

export interface DifficultyDecisionResult {
  id: number;
  action: Action;
  value: number;
  pred: DifficultyPredictionInput;
}

export interface DifficultyDecisionOptions {
  /** 可选复现随机源（返回 [0, 1)）。 */
  rng?: () => number;
  /** 可选随机种子（未传 rng 时自动生成可复现 Mulberry32 RNG）。 */
  seed?: number;
  /** 已有神经网推理结果时直接复用，避免重复前向传播。 */
  existingPred?: DifficultyPredictionInput;
}

/** 可复现 32 位 Mulberry32 PRNG，返回 [0, 1)。 */
export function createSeededRng(seed: number): () => number {
  let state = (seed >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 在给定合法动作子集上寻找 argmax(scores)，分数相同按较小编号选择。 */
function argmaxMasked(ids: readonly number[], scores: Float32Array | undefined, fallbackId: number): number {
  if (!scores || ids.length === 0) return ids[0] ?? fallbackId;
  let bestId = ids[0];
  let bestVal = scores[bestId];
  for (let i = 1; i < ids.length; i++) {
    const id = ids[i];
    const v = scores[id];
    if (v > bestVal) {
      bestVal = v;
      bestId = id;
    }
  }
  return bestId;
}

/**
 * 骚比版红线内战术加分（仅在 action_q >= maxQ - qGap 精英候选池上生效，绝不漏胡、绝不乱送）：
 * 1) 留绝张 / 吊绝张：外面已现 3 张、手里最后 1 张的绝张尽量留作单吊/将牌；
 * 2) 扣下家生张：下家单一花色副露或高大胡威胁时，避免喂出该门生张；
 * 3) 过水憋大胡：清一色/七对胚子或前期门清在分差极小时倾向过水装傻；
 * 4) 逆序切安全中张：孤张安全中张优先于 1/9 老头张切出，扰乱读河；
 * 5) 若模型具备 Gen 5.0 4 隐世界 Q，则在低危局按顺风世界小幅微调。
 */
function computeTrickyFlairAdjustment(
  view: PlayerView,
  pred: DifficultyPredictionInput,
  candIds: readonly number[],
): Float32Array {
  const bonus = new Float32Array(ACTION_COUNT);
  const publicVisible = new Int8Array(27);
  for (const p of view.players) {
    for (const t of p.discards) publicVisible[t]++;
    for (const t of p.gangRevealTiles) publicVisible[t]++;
    for (const meld of p.melds) {
      for (const t of meld.tiles) publicVisible[t]++;
    }
  }

  const handCounts = new Int8Array(27);
  for (const t of view.hand) handCounts[t]++;
  if (view.drawnTile !== null) handCounts[view.drawnTile]++;

  const isDeadTile = (t: number): boolean => publicVisible[t] >= 3 && handCounts[t] === 1;
  const isSneakyTerminal = (t: number): boolean => {
    const r = t % 9;
    return (r === 0 || r === 8) && publicVisible[t] >= 2 && handCounts[t] === 1 && view.wallRemaining <= 32;
  };

  let hasDeadInHand = false;
  for (let t = 0; t < 27; t++) {
    if (isDeadTile(t)) {
      hasDeadInHand = true;
      break;
    }
  }
  const hasNonDeadDiscardCand = candIds.some((a) => a < 54 && !isDeadTile(a % 27));

  // 检查下家是否呈单一花色副露或大胡高危
  const nextPlayer = view.players[(view.seatIndex + 1) % 4];
  let nextFocusSuit = -1;
  if (nextPlayer && nextPlayer.melds.length >= 1) {
    const suits = new Set<number>();
    for (const m of nextPlayer.melds) {
      for (const t of m.tiles) suits.add(Math.floor(t / 9));
    }
    if (suits.size === 1) {
      nextFocusSuit = Array.from(suits)[0];
    }
  }
  const nextThreatHigh = (pred.oppThreat?.[0] ?? 0) >= 0.3;

  // 评估本家大胡胚子（清一色倾向 / 4 对以上 / 前期门清）
  const me = view.players[view.seatIndex];
  const suitCounts = [0, 0, 0];
  let pairCount = 0;
  for (let t = 0; t < 27; t++) {
    suitCounts[Math.floor(t / 9)] += handCounts[t];
    if (handCounts[t] >= 2) pairCount++;
  }
  for (const m of me.melds) {
    for (const t of m.tiles) suitCounts[Math.floor(t / 9)]++;
  }
  const maxSuitCount = Math.max(suitCounts[0], suitCounts[1], suitCounts[2]);
  const hasBigHandSeed = maxSuitCount >= 9 || pairCount >= 4 || (me.melds.length === 0 && view.wallRemaining >= 24);
  const hasCallAndPass =
    candIds.includes(ACTION_ID.pass) &&
    candIds.some((a) => a >= ACTION_ID.chi_low && a <= ACTION_ID.peng);

  const danger = pred.danger;
  const worldQ = pred.worldQ;

  for (const a of candIds) {
    let delta = 0;
    if (a >= 0 && a < 54) {
      const t = a % 27;
      const r = t % 9;
      const suit = Math.floor(t / 9);
      const isTingDiscard = a >= 27;
      const tileDanger = danger && danger.length >= 27 ? danger[t] : 0;

      // 1) 留绝张 / 吊绝张
      if (isDeadTile(t) && hasNonDeadDiscardCand) {
        delta -= isTingDiscard ? 0.75 : 0.55;
      } else if (isSneakyTerminal(t) && hasNonDeadDiscardCand) {
        delta -= 0.22;
      } else if (isTingDiscard && hasDeadInHand) {
        // 保持绝张在手直接听牌，额外偏好
        delta += 0.25;
      }

      // 2) 扣下家同花色生张
      if ((nextFocusSuit === suit || nextThreatHigh) && publicVisible[t] === 0 && tileDanger >= 0.05) {
        delta -= nextFocusSuit === suit ? 0.45 : 0.25;
      } else if (nextFocusSuit === suit && publicVisible[t] >= 2 && tileDanger < 0.12) {
        delta += 0.15;
      }

      // 4) 逆序切安全孤立中张（留幺九/绝张迷惑读河）
      if (!isTingDiscard && r >= 2 && r <= 6 && handCounts[t] === 1 && tileDanger < 0.08) {
        const leftCnt = r > 0 ? handCounts[t - 1] : 0;
        const rightCnt = r < 8 ? handCounts[t + 1] : 0;
        if (leftCnt === 0 && rightCnt === 0) {
          delta += 0.2;
        }
      }
    } else if (a === ACTION_ID.pass && hasCallAndPass && hasBigHandSeed) {
      // 3) 过水憋大胡 / 装傻默听
      delta += 0.35;
    }

    // 5) Gen 5.0 4 隐世界浪攻微调（仅低危局生效）
    if (worldQ && worldQ.length >= ACTION_COUNT * 4) {
      const tileDanger = a < 54 && danger && danger.length >= 27 ? danger[a % 27] : 0;
      if (tileDanger < 0.25) {
        const diffW = worldQ[a] - worldQ[3 * ACTION_COUNT + a];
        if (Number.isFinite(diffW)) {
          delta += Math.max(-0.22, Math.min(0.22, 0.08 * diffW));
        }
      }
    }
    bonus[a] = delta;
  }
  return bonus;
}

/**
 * 纯同步选牌逻辑（不含 MC 异步搜索，便于确定性单测与零开销低中档评测）：
 * 1. 硬规则兜底：仅 1 个合法动作直出；可胡（167）时所有档位强制返回 167（能胡必胡）；
 * 2. 雀豪 / 确定性档位（qGap=0, temp=0, 无偏置）：直接取合法 argmax(logits)；
 * 3. 雀士 / 雀杰 / 骚比版：
 *    - 用 action_q 过滤 candMask = { a 合法 | action_q[a] >= maxLegalQ - qGap }（空则回退全合法集）；
 *    - 吃碰 162..165 施加 +callBias；出牌 0..53 施加 -defBias * danger[a % 27]；
 *    - 若启用 trickyFlair，则在 candMask 红线内叠加留绝张/扣下家/过水憋大胡/逆序切中张战术加分；
 *    - 非候选置 -1e9，在 candMask 上以 temp 做 Softmax 采样。
 */
export function selectActionByDifficultySync(
  view: PlayerView,
  pred: DifficultyPredictionInput,
  difficultyOrSpec: AIDifficultyId | AIDifficultySpec,
  rng: () => number = Math.random,
): number {
  const legalIds = view.legalActionIds;
  if (legalIds.length === 0) return pred.id;

  // 硬规则 1：仅 1 个合法动作时直接返回
  if (legalIds.length === 1) return legalIds[0];

  // 硬规则 2：能胡必胡，所有档位强制返回 167（严禁漏胡放水）
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5) {
    return ACTION_ID.hu;
  }

  const spec = typeof difficultyOrSpec === 'string'
    ? getDifficultyConfig(difficultyOrSpec)
    : difficultyOrSpec;

  const logits = pred.logits;
  if (!logits || logits.length < ACTION_COUNT) {
    return view.legal_action_mask[pred.id] > 0.5 ? pred.id : legalIds[0];
  }

  // 雀豪（裸网满血确定性最优解）：直接取合法 argmax(logits)
  if (
    spec.qGap <= 0 &&
    spec.temp <= 0 &&
    spec.callBias === 0 &&
    spec.defBias === 0 &&
    !spec.trickyFlair
  ) {
    return argmaxMasked(legalIds, logits, pred.id);
  }

  // 步骤 A：基于 action_q 的收益容错带宽过滤 candMask
  let candIds: number[] = [];
  const actionQ = pred.actionQ;
  if (spec.qGap > 0 && actionQ && actionQ.length >= ACTION_COUNT) {
    let maxLegalQ = -Infinity;
    for (const a of legalIds) {
      const q = actionQ[a];
      if (Number.isFinite(q) && q > maxLegalQ) maxLegalQ = q;
    }
    if (Number.isFinite(maxLegalQ)) {
      const floorQ = maxLegalQ - spec.qGap;
      for (const a of legalIds) {
        if (actionQ[a] >= floorQ) candIds.push(a);
      }
    }
  }
  if (candIds.length === 0) {
    candIds = legalIds.slice();
  }
  if (candIds.length === 1) {
    return candIds[0];
  }

  // 步骤 B：复制 logits 并施加吃碰偏置（162..165）、放铳防守偏置（0..53）与骚操作战术加分
  const adj = new Float32Array(ACTION_COUNT);
  adj.fill(-1e9);
  const danger = pred.danger;
  const flairBonus = spec.trickyFlair
    ? computeTrickyFlairAdjustment(view, pred, candIds)
    : null;
  let maxAdj = -Infinity;

  for (const a of candIds) {
    let score = logits[a];
    if (a >= ACTION_ID.chi_low && a <= ACTION_ID.peng) {
      score += spec.callBias;
    }
    if (a >= 0 && a < 54 && danger && danger.length >= 27) {
      score -= spec.defBias * danger[a % 27];
    }
    if (flairBonus) {
      score += flairBonus[a];
    }
    adj[a] = score;
    if (score > maxAdj) maxAdj = score;
  }

  // 若 temp <= 0，直接返回调整后分数的确定性 argmax
  if (spec.temp <= 0) {
    return argmaxMasked(candIds, adj, pred.id);
  }

  // 步骤 C：仅在 candMask 上计算温度 Softmax 分布并用可复现 RNG 采样
  const invT = 1 / Math.max(1e-4, spec.temp);
  const weights = new Float64Array(candIds.length);
  let sumW = 0;
  for (let i = 0; i < candIds.length; i++) {
    const w = Math.exp((adj[candIds[i]] - maxAdj) * invT);
    weights[i] = w;
    sumW += w;
  }
  if (!(sumW > 0) || !Number.isFinite(sumW)) {
    return argmaxMasked(candIds, adj, pred.id);
  }

  const u = Math.min(0.999999999, Math.max(0, rng()));
  let acc = 0;
  for (let i = 0; i < candIds.length; i++) {
    acc += weights[i] / sumW;
    if (u <= acc) return candIds[i];
  }
  return candIds[candIds.length - 1];
}

/**
 * 统一 5 档纯神经网 AI 决策入口（初心 / 雀士 / 雀杰 / 雀豪 / 骚比版）：
 * - 先执行单次神经网推理（或复用 existingPred）；
 * - 所有档位强制执行硬规则兜底（单动作直出、可胡必胡 167）；
 * - 零搜索开销直接按档位配置选牌。
 */
export async function decideWithDifficulty(
  policy: DifficultyPolicyLike,
  view: PlayerView,
  difficultyOrSpec: AIDifficultyId | AIDifficultySpec,
  options: DifficultyDecisionOptions = {},
): Promise<DifficultyDecisionResult> {
  const spec = typeof difficultyOrSpec === 'string'
    ? getDifficultyConfig(difficultyOrSpec)
    : difficultyOrSpec;
  const pred = options.existingPred ?? (await policy.predict([view]))[0];

  if (view.legalActionIds.length === 1) {
    const id = view.legalActionIds[0];
    return { id, action: decodeAction(view, id), value: pred.value, pred };
  }
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5) {
    return {
      id: ACTION_ID.hu,
      action: decodeAction(view, ACTION_ID.hu),
      value: pred.value,
      pred,
    };
  }

  const rng = options.rng ?? (options.seed !== undefined ? createSeededRng(options.seed) : Math.random);
  const chosenId = selectActionByDifficultySync(view, pred, spec, rng);
  return {
    id: chosenId,
    action: decodeAction(view, chosenId),
    value: pred.value,
    pred,
  };
}
