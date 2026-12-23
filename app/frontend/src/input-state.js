export const MIN_BLOCKS = 1
export const PLANES = ['xy', 'xz', 'yz']
export const AXIS_NAMES = ['Z', 'Y', 'X']
// Axis numbers: each plane's normal, and the columns of the side planes.
export const NORMAL = { xy: 0, xz: 1, yz: 2 }
const COLUMN = { xz: 2, yz: 1 }
const SUM_TOLERANCE = 1e-6

function readInteger(value, min, max) {
  const integer = Math.trunc(Number(value))
  return Number.isFinite(integer) ? Math.max(min, Math.min(integer, max)) : min
}

export function normalizeSeed(value) {
  return readInteger(value, 0, Number.MAX_SAFE_INTEGER)
}

export function normalizeBlock(value, maximum) {
  return readInteger(value, MIN_BLOCKS, maximum)
}

export function normalizeBlocks(values, maximum) {
  return [0, 1, 2].map(axis => normalizeBlock(values?.[axis], maximum))
}

// LR voxels along one axis of `count` blocks that share 2 * overlap voxels.
function lrExtent(count, { lr_size: size, overlap }) {
  return size + (count - 1) * (size - 2 * overlap)
}

export function lastSection(plane, blocks, health) {
  return lrExtent(blocks[NORMAL[plane]], health) - 1
}

export function normalizeAt(value, plane, blocks, health) {
  return readInteger(value, 0, lastSection(plane, blocks, health))
}

// XY anchors are centered. Side anchors start at the top output row, so the
// crop's own source rows give the depth of the volume.
export function anchorPlacement(plane, blocks, health) {
  if (plane === 'xy') return null
  const width = lrExtent(blocks[COLUMN[plane]], health)
  return [0, Math.floor((width - health.lr_size) / 2)]
}

export function anchorNote(plane, blocks) {
  if (!blocks?.some(count => count > 1)) return null
  return plane === 'xy'
    ? 'Anchor covers the center of its XY section'
    : `Anchor covers the top center of its ${plane.toUpperCase()} section`
}

function checkFractions(values, count, name) {
  if (values.length !== count) throw new Error(`${name} need ${count} phase values.`)
  if (values.some(value => !Number.isFinite(value) || value < 0 || value > 1)) {
    throw new Error(`${name} must lie in [0, 1].`)
  }
  const sum = values.reduce((total, value) => total + value, 0)
  if (Math.abs(sum - 1) > SUM_TOLERANCE) throw new Error(`${name} must sum to 1 (got ${sum.toFixed(4)}).`)
  return values
}

export function parseFractions(values, count) {
  return checkFractions(values.map(Number), count, 'Target fractions')
}

// One point per line: depth (0 surface .. 1 substrate) then one fraction per phase.
export function parseProfile(text, count) {
  const points = String(text ?? '').split('\n').map(line => line.trim()).filter(Boolean).map((line, index) => {
    const [depth, ...values] = line.split(/[\s,]+/).map(Number)
    if (!(depth >= 0 && depth <= 1)) throw new Error(`Profile line ${index + 1}: depth must lie in [0, 1].`)
    return [depth, checkFractions(values, count, `Profile line ${index + 1} fractions`)]
  })
  if (!points.length) throw new Error('Enter at least one profile line: depth then one fraction per phase.')
  if (points.some(([depth], index) => index && depth <= points[index - 1][0])) {
    throw new Error('Profile depths must increase.')
  }
  return points
}
