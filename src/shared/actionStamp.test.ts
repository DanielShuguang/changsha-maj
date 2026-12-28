import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveActionStamp, resolveSpecialReactionContext } from './actionStamp';
import { collectReactions } from '../mahjong-core/engine/roundRules';
import type { LastActionAnim, PendingReaction } from './types';

function makeAnim(patch: Partial<LastActionAnim>): LastActionAnim {
  return {
    id: 1,
    type: 'gang',
    seat: 0,
    timestamp: Date.now(),
    ...patch,
  };
}

test('resolveActionStamp maps kai_shai, bu_zhang, gang_pao, and gang_flower distinctly', () => {
  const kaiShai = resolveActionStamp(
    makeAnim({
      type: 'gang',
      dice: [3, 5],
      gangTiles: [2, 11],
      label: '暗杠 · 开骰 3+5 · 倒数第8墩 · 亮2张',
    }),
  );
  assert.equal(kaiShai?.stamp, '开骰');
  assert.equal(kaiShai?.theme, 'violet');
  assert.equal(kaiShai?.highImpact, true);
  assert.ok(kaiShai?.subtitle?.includes('3+5=8'));

  const buZhang = resolveActionStamp(makeAnim({ type: 'gang', label: '明杠 · 补张' }));
  assert.equal(buZhang?.stamp, '明杠');
  assert.equal(buZhang?.theme, 'gold');

  const gangPao = resolveActionStamp(makeAnim({ type: 'hu', label: '杠上炮 · 清一色' }));
  assert.equal(gangPao?.stamp, '杠上炮');
  assert.equal(gangPao?.theme, 'crimson');

  const gangFlower = resolveActionStamp(makeAnim({ type: 'hu', label: '杠上开花' }));
  assert.equal(gangFlower?.stamp, '杠上开花');
  assert.equal(gangFlower?.theme, 'crimson');

  assert.equal(resolveActionStamp(makeAnim({ type: 'discard' })), null);
});

test('resolveSpecialReactionContext identifies gang_pao and rob-gang reactions cleanly', () => {
  const gp: PendingReaction = {
    canHu: true,
    huFans: ['杠上炮'],
    canPeng: false,
    canGang: false,
    chiOptions: [],
    discardedTile: 4,
    fromSeat: 2,
    reactionSource: 'gang_pao',
    revealedTiles: [1, 4],
  };
  assert.equal(resolveSpecialReactionContext(gp).kind, 'gang_pao');
  assert.equal(resolveSpecialReactionContext(gp).badge, '杠上炮');

  const rob: PendingReaction = {
    canHu: true,
    huFans: ['抢杠胡'],
    canPeng: false,
    canGang: false,
    chiOptions: [],
    discardedTile: 4,
    fromSeat: 1,
    reactionSource: 'rob',
  };
  assert.equal(resolveSpecialReactionContext(rob).kind, 'rob');
  assert.equal(resolveSpecialReactionContext(rob).badge, '抢杠胡');
});

test('collectReactions populates reactionSource and revealedTiles for gang_pao', () => {
  const baseSeat = (seatIndex: number, hand: number[]) => ({
    seatIndex,
    hand,
    drawnTile: null,
    melds: [],
    discards: [],
    gangRevealTiles: [],
    sixiDeclaredTiles: [],
    isKaiShaiLocked: false,
    hadFirstTurn: true,
  });
  const ctx = {
    seats: [
      baseSeat(0, [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
      baseSeat(1, [0, 1, 2, 9, 10, 11, 18, 19, 20, 13, 13, 13, 4]),
      baseSeat(2, [0, 3, 6, 9, 12, 15, 18, 21, 24, 1, 10, 19, 25]),
      baseSeat(3, [0, 3, 6, 9, 12, 15, 18, 21, 24, 1, 10, 19, 25]),
    ],
    wall: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    dealerSeat: 0,
    passedSelfHu: false,
    settings: { birdCount: 2 as const, kamoMode: true },
  };
  const map = collectReactions(ctx, 0, 'gang_pao', [25, 4]);
  const r1 = map.get(1);
  assert.ok(r1, 'seat 1 should be able to gang_pao on tile 4');
  assert.equal(r1.reactionSource, 'gang_pao');
  assert.equal(r1.discardedTile, 4);
  assert.deepEqual(r1.revealedTiles, [25, 4]);
  assert.ok(r1.huFans?.includes('杠上炮'));
});
