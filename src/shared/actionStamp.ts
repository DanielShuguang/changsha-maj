import type { LastActionAnim, PendingReaction } from './types';

export type ActionStampTheme = 'jade' | 'teal' | 'gold' | 'violet' | 'crimson';

export interface ActionStampDescriptor {
  /** 中心印章主字（如「碰」「杠」「开骰」「杠上炮」「杠上开花」「胡」） */
  stamp: string;
  /** 副标补充说明（如「暗杠补张」「骰点 3+5=8」「一炮双响」） */
  subtitle?: string;
  theme: ActionStampTheme;
  /** 高能事件（开骰 / 杠上炮 / 杠上开花 / 抢杠胡 / 胡牌）采用更强冲击力视觉 */
  highImpact: boolean;
  /** 建议显示时长（毫秒） */
  durationMs: number;
}

/**
 * 将服务端动作事件解析为国风印章动效配置。
 * 纯函数实现，便于 HUD 渲染与单元测试复用。
 */
export function resolveActionStamp(anim: LastActionAnim | null | undefined): ActionStampDescriptor | null {
  if (!anim || anim.type === 'discard' || anim.type === 'draw') return null;

  const label = anim.label ?? '';

  if (anim.type === 'chi') {
    return { stamp: '吃', theme: 'jade', highImpact: false, durationMs: 1150 };
  }

  if (anim.type === 'peng') {
    return { stamp: '碰', theme: 'teal', highImpact: false, durationMs: 1150 };
  }

  if (anim.type === 'gang') {
    const kind = label.split(' · ')[0] || '杠';
    if (anim.dice) {
      const sum = anim.dice[0] + anim.dice[1];
      const count = anim.gangTiles?.length ?? 0;
      return {
        stamp: '开骰',
        subtitle: `${kind} · ${anim.dice[0]}+${anim.dice[1]}=${sum} · 亮${count}张`,
        theme: 'violet',
        highImpact: true,
        durationMs: 1850,
      };
    }
    return {
      stamp: kind === '暗杠' || kind === '明杠' || kind === '补杠' ? kind : '补张',
      subtitle: '补张摸尾牌',
      theme: 'gold',
      highImpact: true,
      durationMs: 1450,
    };
  }

  if (anim.type === 'qishou') {
    const sum = anim.dice ? `${anim.dice[0]}+${anim.dice[1]}=${anim.dice[0] + anim.dice[1]}` : undefined;
    return {
      stamp: label.includes('中途四喜') ? '中途四喜' : label.split(' · ')[0] || '起手胡',
      subtitle: sum ? `摇骰 ${sum}` : label,
      theme: 'gold',
      highImpact: true,
      durationMs: 2000,
    };
  }

  if (anim.type === 'hu') {
    if (label.includes('杠上炮')) {
      return {
        stamp: '杠上炮',
        subtitle: label,
        theme: 'crimson',
        highImpact: true,
        durationMs: 2400,
      };
    }
    if (label.includes('杠上开花')) {
      return {
        stamp: '杠上开花',
        subtitle: label,
        theme: 'crimson',
        highImpact: true,
        durationMs: 2400,
      };
    }
    if (label.includes('抢杠胡')) {
      return {
        stamp: '抢杠胡',
        subtitle: label,
        theme: 'crimson',
        highImpact: true,
        durationMs: 2200,
      };
    }
    return {
      stamp: label.includes('自摸') ? '自摸' : '胡',
      subtitle: label || undefined,
      theme: 'crimson',
      highImpact: true,
      durationMs: 2100,
    };
  }

  return null;
}

/** 判定当前响应是否为高能「杠上炮」或「抢杠胡」，返回对应提示元数据。 */
export function resolveSpecialReactionContext(reaction: PendingReaction | null | undefined): {
  kind: 'gang_pao' | 'rob' | 'normal';
  badge: string;
  huSubLabel: string;
} {
  if (!reaction) {
    return { kind: 'normal', badge: '', huSubLabel: '点炮胡' };
  }
  const fans = reaction.huFans ?? [];
  if (reaction.reactionSource === 'gang_pao' || fans.includes('杠上炮')) {
    return {
      kind: 'gang_pao',
      badge: '杠上炮',
      huSubLabel: fans.length ? fans.join('·') : '杠上炮 · 大胡',
    };
  }
  if (reaction.reactionSource === 'rob' || fans.includes('抢杠胡')) {
    return {
      kind: 'rob',
      badge: '抢杠胡',
      huSubLabel: fans.length ? fans.join('·') : '抢杠胡 · 大胡',
    };
  }
  return {
    kind: 'normal',
    badge: '',
    huSubLabel: fans.length ? fans.join('·') : '点炮胡',
  };
}
