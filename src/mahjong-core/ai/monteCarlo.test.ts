import assert from 'node:assert/strict';
import test from 'node:test';
import { RuleAdapter } from '../engine/RuleAdapter.ts';
import { auditState } from '../engine/state.ts';
import { loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { chooseGen0 } from './gen0.ts';
import { buildTileReadingRadar, determinizeFromView } from './monteCarlo.ts';

test('determinizeFromView 仅用公开视角生成守恒世界，交换对手真实暗牌结果不变且尊重亮牌与暗杠', () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  // 种子 387 起手有大四喜，申报亮牌并推进几步
  engine.step({ seat: 0, type: 'qishou_hu' });
  for (let i = 0; i < 8 && !engine.isTerminal(); i++) {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, (387 + s) % 5), s);
  }
  const seat = engine.getDecisionSeat();
  const view1 = engine.getPublicState(seat);

  // 偷换对手真实暗牌与牌墙，验证公开视角及采样器完全不依赖暗手真相（零透视）
  const swapped = engine.getOracleState();
  const oppSeat = (seat + 1) % 4;
  const swapIdx = swapped.wall.findIndex((t) => t !== swapped.seats[oppSeat].hand[0]);
  if (swapIdx >= 0) {
    [swapped.seats[oppSeat].hand[0], swapped.wall[swapIdx]] = [
      swapped.wall[swapIdx],
      swapped.seats[oppSeat].hand[0],
    ];
  }
  const view2 = new RuleAdapter(swapped, {}, table).getPublicState(seat);

  const det1 = determinizeFromView(view1, table, 42);
  const det2 = determinizeFromView(view2, table, 42);
  assert.ok(det1 && det2, '应成功构建合规采样沙盘');
  const st1 = det1.getOracleState();
  const st2 = det2.getOracleState();
  auditState(st1);
  assert.deepEqual(st1, st2, '交换对手真实暗手后同种子采样结果必须逐字节一致');
  assert.deepEqual(st1.seats[seat].hand, view1.hand);
  assert.equal(st1.seats[seat].drawnTile, view1.drawnTile);
  assert.equal(st1.wall.length, view1.wallRemaining);

  // 验证暗杠对手在公开视图 tiles=[] 时也能正确采样出 4 张暗杠牌并通过守恒审计
  const agEngine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  agEngine.step({ seat: 0, type: 'pass' });
  agEngine.step({ seat: 0, type: 'an_gang', tile: 21 });
  // 推进到 1 号位决策，此时 1 号位看不到 0 号位的暗杠牌码
  for (let i = 0; i < 6 && !agEngine.isTerminal(); i++) {
    const s = agEngine.getDecisionSeat();
    if (s === 1) break;
    const v = agEngine.getPublicState(s);
    agEngine.stepById(chooseGen0(v, table, 0), s);
  }
  if (!agEngine.isTerminal() && agEngine.getDecisionSeat() === 1) {
    const viewOpp = agEngine.getPublicState(1);
    assert.equal(viewOpp.players[0].melds[0].tiles.length, 0);
    const detOpp = determinizeFromView(viewOpp, table, 99);
    assert.ok(detOpp, '含他家隐藏暗杠的局面应能合法采样');
    const stOpp = detOpp.getOracleState();
    auditState(stOpp);
    assert.equal(stOpp.seats[0].melds[0].tiles.length, 4);
  }
});

test('buildTileReadingRadar 零透视且能正常汇总三家风格与手牌危险度', () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  engine.step({ seat: 0, type: 'pass' });
  for (let i = 0; i < 10 && !engine.isTerminal(); i++) {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, 0), s);
  }
  const seat = engine.getDecisionSeat();
  const view1 = engine.getPublicState(seat);

  const swapped = engine.getOracleState();
  const oppSeat = (seat + 1) % 4;
  const swapIdx = swapped.wall.findIndex((t) => t !== swapped.seats[oppSeat].hand[0]);
  if (swapIdx >= 0) {
    [swapped.seats[oppSeat].hand[0], swapped.wall[swapIdx]] = [
      swapped.wall[swapIdx],
      swapped.seats[oppSeat].hand[0],
    ];
  }
  const view2 = new RuleAdapter(swapped, {}, table).getPublicState(seat);

  const r1 = buildTileReadingRadar(view1, table, { worlds: 12, seed: 2026, turnId: 9 });
  const r2 = buildTileReadingRadar(view2, table, { worlds: 12, seed: 2026, turnId: 9 });
  assert.ok(r1 && r2);
  assert.deepEqual(
    { opponents: r1.opponents, dangerHandTiles: r1.dangerHandTiles, worlds: r1.worlds },
    { opponents: r2.opponents, dangerHandTiles: r2.dangerHandTiles, worlds: r2.worlds },
    '交换对手真实暗手后读牌雷达输出必须完全一致（零透视）',
  );
  assert.equal(r1.opponents.length, 3);
  assert.deepEqual(
    r1.opponents.map((o) => o.relLabel),
    ['下家', '对家', '上家'],
  );
});
