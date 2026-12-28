import type {
  PendingReaction,
  ReactionAction,
  RoomStateSnapshot,
  SelfAction,
  TileCode,
} from './types';

export type ManagedDecision =
  | { type: 'discard'; tile: TileCode }
  | { type: 'self_action'; action: SelfAction; tile?: TileCode }
  | { type: 'react'; action: ReactionAction };

/**
 * 基于当前公开视野与本人手牌，精准计算某张牌在牌池/未知区域的剩余张数（0~4）。
 * 严格零透视：只扣除自己手牌、新摸牌、各家牌河、公开副露以及桌面已亮出的起手/开骰牌。
 */
export function computePublicRemainingCount(
  room: RoomStateSnapshot,
  tileCode: TileCode,
): number {
  let seen = 0;
  const mySeat = room.viewerRole === 'player' ? room.viewerSeat : -1;

  for (const p of room.players) {
    if (p.seatIndex === mySeat) {
      if (p.hand) {
        for (const t of p.hand) {
          if (t === tileCode) seen++;
        }
      }
      if (p.drawnTile === tileCode) seen++;
    } else if (p.qishouRevealTiles?.length) {
      for (const t of p.qishouRevealTiles) {
        if (t === tileCode) seen++;
      }
    }

    for (const d of p.discards) {
      if (d === tileCode) seen++;
    }
    if (p.gangRevealTiles?.length) {
      for (const g of p.gangRevealTiles) {
        if (g === tileCode) seen++;
      }
    }
    for (const m of p.melds) {
      // 对手暗杠在快照中若隐藏则不计入（仅当 tiles 实际包含有效牌码且非隐藏时计数）
      if (m.type === 'an_gang' && p.seatIndex !== mySeat && m.tiles.length === 0) continue;
      for (const mt of m.tiles) {
        if (mt === tileCode) seen++;
      }
    }
  }

  return Math.max(0, Math.min(4, 4 - seen));
}

/**
 * 「免吃碰」开关判定：
 * 仅在当前反应弹窗只含吃/碰，且绝不包含胡牌、明杠、开骰时返回 true；
 * 任何高价值反应（胡、抢杠胡、杠上炮、杠、开骰）一律保留玩家手动决策。
 */
export function shouldAutoPassReaction(
  reaction: PendingReaction | null,
  skipChiPeng: boolean,
): boolean {
  if (!skipChiPeng || !reaction) return false;
  if (reaction.canHu || reaction.canGang || reaction.canKaiShai) return false;
  return Boolean(reaction.canPeng || reaction.chiOptions.length > 0);
}

/**
 * 「托管」开关自动决策：
 * - 遇到胡牌 / 起手胡自动胡，绝不漏胡
 * - 吃/碰/杠/海底自动过，快速推进节奏
 * - 轮到自己出牌优先摸切，若无摸入牌则打出最右侧手牌
 */
export function decideManagedAction(room: RoomStateSnapshot): ManagedDecision | null {
  if (room.phase !== 'playing' || room.viewerRole !== 'player') return null;

  if (room.turnPhase === 'qishou' && room.myQishouTypes && room.myQishouTypes.length > 0) {
    return { type: 'self_action', action: 'qishou_hu' };
  }

  if (room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat) {
    return { type: 'self_action', action: 'pass' };
  }

  if (room.myReaction) {
    return {
      type: 'react',
      action: room.myReaction.canHu ? 'hu' : 'pass',
    };
  }

  if (room.turnPhase === 'discard' && room.currentTurnSeat === room.viewerSeat) {
    if (room.mySelfActions?.canHu) {
      return { type: 'self_action', action: 'hu' };
    }
    const me = room.players[room.viewerSeat];
    if (!me) return null;
    if (me.drawnTile !== null) {
      return { type: 'discard', tile: me.drawnTile };
    }
    if (me.hand && me.hand.length > 0) {
      return { type: 'discard', tile: me.hand[me.hand.length - 1] };
    }
  }

  return null;
}

/** 指数退避断线重连延迟：1s -> 2s -> 4s -> 8s（上限 8s）。 */
export function computeReconnectDelayMs(attempt: number): number {
  const safeAttempt = Math.max(0, Math.floor(attempt));
  return Math.min(8000, 1000 * Math.pow(2, safeAttempt));
}

/** 移动端轻量触觉反馈（静默兼容不支持震动的浏览器）。 */
export function triggerHaptic(kind: 'select' | 'threshold' | 'action'): void {
  if (typeof navigator === 'undefined' || typeof navigator.vibrate !== 'function') return;
  try {
    if (kind === 'select') navigator.vibrate(8);
    else if (kind === 'threshold') navigator.vibrate(14);
    else navigator.vibrate([10, 22, 14]);
  } catch {
    // 忽略部分浏览器在未交互时的震动策略限制
  }
}

/** 剪贴板复制（优先 Clipboard API，受限环境自动降级到临时 textarea 选中复制）。 */
export async function copyTextWithFallback(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // 部分移动端或非安全上下文会拒绝 Clipboard API，走下方降级
    }
  }
  if (typeof document === 'undefined') return false;
  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', 'true');
    textarea.style.position = 'fixed';
    textarea.style.top = '-9999px';
    textarea.style.left = '-9999px';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    const ok = document.execCommand('copy');
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}
