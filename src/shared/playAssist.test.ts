import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computePublicRemainingCount,
  computeReconnectDelayMs,
  decideManagedAction,
  shouldAutoPassReaction,
} from './playAssist';
import type { ClientPlayerView, PendingReaction, RoomStateSnapshot } from './types';

function makePlayer(seatIndex: number, patch: Partial<ClientPlayerView> = {}): ClientPlayerView {
  return {
    seatIndex,
    userId: `u_${seatIndex}`,
    username: `猫${seatIndex}`,
    isAI: seatIndex !== 0,
    isConnected: true,
    isManaged: false,
    catConfig: {
      name: `猫${seatIndex}`,
      breed: 'orange',
      pattern: 'tabby',
      blush: false,
      colors: {
        body: '#d98c44',
        belly: '#f5e1c2',
        ears: '#c67a34',
        innerEars: '#f4b6a6',
        limbs: '#d98c44',
        paws: '#fff3df',
        pads: '#e89b94',
        tail: '#c67a34',
        eyes: '#2c5a38',
        outfitPrimary: '#7d2a22',
        outfitTrim: '#e4c26b',
      },
      paintStrokes: [],
    },
    score: 100,
    paperStripCount: 0,
    handCount: 13,
    hand: seatIndex === 0 ? [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] : null,
    drawnTile: seatIndex === 0 ? 0 : null,
    hasDrawnTile: seatIndex === 0,
    discards: [],
    melds: [],
    qishouDeclared: [],
    isKaiShaiLocked: false,
    mustDiscardDrawnTile: false,
    ...patch,
  };
}

function makeRoom(patch: Partial<RoomStateSnapshot> = {}): RoomStateSnapshot {
  return {
    roomCode: 'YL1234',
    phase: 'playing',
    isSinglePlayer: true,
    isWatchAIOnly: false,
    hostUserId: 'u_0',
    settings: {
      totalRounds: 4,
      birdCount: 2,
      kamoMode: false,
      spectatorCanPeek: false,
      aiProfile: 'quejie',
      seatAIProfiles: ['quejie', 'quejie', 'quejie', 'quejie'],
    },
    roundNumber: 1,
    dealerSeat: 0,
    dice: [3, 4],
    totalWall: 108,
    currentTurnSeat: 0,
    turnPhase: 'discard',
    turnId: 10,
    turnDeadline: Date.now() + 15000,
    turnDurationSec: 20,
    wallRemaining: 50,
    wallSlots: [],
    players: [makePlayer(0), makePlayer(1), makePlayer(2), makePlayer(3)],
    spectators: [],
    viewerRole: 'player',
    viewerSeat: 0,
    lastDiscard: null,
    lastAnim: null,
    myReaction: null,
    mySelfActions: null,
    settlement: null,
    ...patch,
  };
}

test('computePublicRemainingCount deducts only own hand + public discards/melds cleanly', () => {
  const room = makeRoom({
    players: [
      makePlayer(0, { hand: [0, 0, 5], drawnTile: 0, discards: [] }),
      makePlayer(1, { discards: [0, 5], melds: [{ type: 'peng', tiles: [5, 5, 5], fromSeat: 2 }] }),
      makePlayer(2, { discards: [9] }),
      makePlayer(3, { discards: [] }),
    ],
  });
  // 牌 0（一万）：自己手里2张 + 摸到1张 + 1号牌河1张 => 余 0 张
  assert.equal(computePublicRemainingCount(room, 0), 0);
  // 牌 5（六万）：自己手里1张 + 1号牌河1张 + 1号碰3张 => 钳制到 0 张
  assert.equal(computePublicRemainingCount(room, 5), 0);
  // 牌 9（一条）：2号牌河1张 => 余 3 张
  assert.equal(computePublicRemainingCount(room, 9), 3);
  // 牌 20（三条）：无人出现 => 余 4 张
  assert.equal(computePublicRemainingCount(room, 20), 4);
});

test('shouldAutoPassReaction skips chi/peng only and never skips hu or gang', () => {
  const base: PendingReaction = {
    discardedTile: 4,
    fromSeat: 3,
    canHu: false,
    canPeng: true,
    canGang: false,
    canKaiShai: false,
    chiOptions: [[2, 3]],
  };
  assert.equal(shouldAutoPassReaction(base, false), false);
  assert.equal(shouldAutoPassReaction(base, true), true);
  // 可胡绝不跳过
  assert.equal(shouldAutoPassReaction({ ...base, canHu: true }, true), false);
  // 可明杠/开骰绝不跳过
  assert.equal(shouldAutoPassReaction({ ...base, canGang: true }, true), false);
  assert.equal(shouldAutoPassReaction({ ...base, canKaiShai: true }, true), false);
});

test('decideManagedAction prioritizes hu, passes ordinary calls, and discards drawn tile first', () => {
  const selfHuRoom = makeRoom({
    mySelfActions: {
      canHu: true,
      anGangTiles: [],
      buGangTiles: [],
      kaiShaiTiles: [],
      canMidwaySiXi: false,
    },
  });
  assert.deepEqual(decideManagedAction(selfHuRoom), { type: 'self_action', action: 'hu' });

  const discardDrawnRoom = makeRoom({
    players: [
      makePlayer(0, { hand: [1, 2, 3], drawnTile: 18 }),
      makePlayer(1),
      makePlayer(2),
      makePlayer(3),
    ],
  });
  assert.deepEqual(decideManagedAction(discardDrawnRoom), { type: 'discard', tile: 18 });

  const reactionHuRoom = makeRoom({
    turnPhase: 'react',
    myReaction: {
      discardedTile: 8,
      fromSeat: 1,
      canHu: true,
      canPeng: true,
      canGang: false,
      canKaiShai: false,
      chiOptions: [],
    },
  });
  assert.deepEqual(decideManagedAction(reactionHuRoom), { type: 'react', action: 'hu' });

  const reactionPengRoom = makeRoom({
    turnPhase: 'react',
    myReaction: {
      discardedTile: 8,
      fromSeat: 1,
      canHu: false,
      canPeng: true,
      canGang: false,
      canKaiShai: false,
      chiOptions: [],
    },
  });
  assert.deepEqual(decideManagedAction(reactionPengRoom), { type: 'react', action: 'pass' });

  const qishouRoom = makeRoom({
    turnPhase: 'qishou',
    myQishouTypes: ['板板胡'],
  });
  assert.deepEqual(decideManagedAction(qishouRoom), { type: 'self_action', action: 'qishou_hu' });
});

test('computeReconnectDelayMs uses exponential backoff capped at 8s', () => {
  assert.equal(computeReconnectDelayMs(0), 1000);
  assert.equal(computeReconnectDelayMs(1), 2000);
  assert.equal(computeReconnectDelayMs(2), 4000);
  assert.equal(computeReconnectDelayMs(3), 8000);
  assert.equal(computeReconnectDelayMs(9), 8000);
});
