import assert from 'node:assert/strict'
import test from 'node:test'

import {
  anchorNote,
  anchorPlacement,
  normalizeAt,
  normalizeBlocks,
  normalizeSeed,
  parseFractions,
  parseProfile,
} from '../src/input-state.js'

const HEALTH = { lr_size: 16, overlap: 4 }

test('seed is always a nonnegative integer', () => {
  assert.equal(normalizeSeed(-4), 0)
  assert.equal(normalizeSeed(7.9), 7)
  assert.equal(normalizeSeed('12'), 12)
  assert.equal(normalizeSeed('invalid'), 0)
})

test('three block counts are clamped to the server limit', () => {
  assert.deepEqual(normalizeBlocks([0, 3.8, 99], 4), [1, 3, 4])
  assert.deepEqual(normalizeBlocks(undefined, 4), [1, 1, 1])
})

test('the anchor index stays inside the LR volume along the plane normal', () => {
  // Two blocks of 16 sharing 8 voxels make 24 along y.
  assert.equal(normalizeAt(99, 'xz', [1, 2, 1], HEALTH), 23)
  assert.equal(normalizeAt(99, 'xy', [1, 2, 1], HEALTH), 15)
  assert.equal(normalizeAt(-3, 'yz', [1, 1, 1], HEALTH), 0)
})

test('side anchors start at the top row and are centered across', () => {
  assert.equal(anchorPlacement('xy', [2, 2, 2], HEALTH), null)
  assert.deepEqual(anchorPlacement('xz', [2, 1, 3], HEALTH), [0, 8])
  assert.deepEqual(anchorPlacement('yz', [1, 2, 1], HEALTH), [0, 4])
})

test('the anchor note appears only for more than one block', () => {
  assert.equal(anchorNote('xy', [1, 1, 1]), null)
  assert.match(anchorNote('xy', [1, 2, 1]), /center of its XY/)
  assert.match(anchorNote('yz', [2, 1, 1]), /top center of its YZ/)
})

test('target fractions must have one entry per phase and sum to one', () => {
  assert.deepEqual(parseFractions(['0.25', 0.75], 2), [0.25, 0.75])
  assert.throws(() => parseFractions([0.5, 0.4], 2), /sum to 1/)
  assert.throws(() => parseFractions([1], 2), /2 phase values/)
})

test('a depth profile reads one increasing point per line', () => {
  assert.deepEqual(parseProfile('0 0.4 0.6\n\n1, 0.2, 0.8', 2), [[0, [0.4, 0.6]], [1, [0.2, 0.8]]])
  assert.throws(() => parseProfile('0.5 0.4 0.6\n0.5 0.2 0.8', 2), /increase/)
  assert.throws(() => parseProfile('2 0.4 0.6', 2), /line 1: depth/)
  assert.throws(() => parseProfile('', 2), /at least one/)
})
