import assert from 'node:assert/strict'
import test from 'node:test'
import { createRenderer, nextTick, ref } from 'vue'
import { useGeneration } from '../src/use-generation.js'

const renderer = createRenderer({
  createComment: () => ({}), insert() {}, remove() {},
  parentNode: () => null, nextSibling: () => null,
})
const HEALTH = {
  crop_size: 1, lr_size: 16, overlap: 4, guidance: 1, num_phases: 2, depth_extent: 768,
  max_axis_blocks: 4, pore_phase: 0,
}
const settle = () => new Promise(resolve => setImmediate(resolve))

async function mount(t, respond, health = {}) {
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    if (path === '/api/health') return Response.json({ ...HEALTH, ...health })
    if (path === '/api/prepare') {
      assert.deepEqual(JSON.parse(options.body).image, [[1]])
      return Response.json({ image: [[[0]], [[1]]] })
    }
    return respond(options)
  })
  let state
  const app = renderer.createApp({
    setup() {
      state = useGeneration(ref({ getAnchorImage: () => ({ image: [[1]], cropOrigin: [23, 4], sourceShape: [512, 100] }) }))
      return () => null
    },
  })
  app.mount({})
  t.after(() => app.unmount())
  await settle()
  state.selectFile({ name: 'section.png' })
  state.cropReady.value = true
  return { app, state }
}

function volume() {
  return new Response(new Uint8Array([1]), { headers: { 'X-Volume-Shape': '1,1,1' } })
}

test('publish one complete volume result and clear busy state', async t => {
  const { state } = await mount(t, async () => volume())
  await state.generate()
  assert.deepEqual(state.result.value.shape, [1, 1, 1])
  assert.deepEqual(state.result.value.values, new Uint8Array([1]))
  assert.deepEqual(state.result.value.fractions, [0, 1])
  assert.equal(state.busy.value, false)
  assert.equal(state.error.value, '')
})

test('input changes discard a pending generation without leaving busy set', async t => {
  let finish
  const { state } = await mount(t, () => new Promise(resolve => { finish = resolve }))
  const pending = state.generate()
  await settle()
  state.seed.value += 1
  await nextTick()
  finish(volume())
  await pending
  assert.equal(state.result.value, null)
  assert.equal(state.busy.value, false)
})

test('unmount cancels pending network work and prevents publication', async t => {
  let signal
  const { state, app } = await mount(t, options => new Promise((resolve, reject) => {
    signal = options.signal
    signal.addEventListener('abort', () => reject(signal.reason), { once: true })
  }))
  const pending = state.generate()
  await settle()
  app.unmount()
  await pending
  assert.equal(signal.aborted, true)
  assert.equal(state.result.value, null)
  assert.equal(state.error.value, '')
})

test('side sections set the depth from the crop; XY uses the depth inputs', async t => {
  let body
  const { state } = await mount(t, async options => {
    body = JSON.parse(options.body)
    return volume()
  })
  assert.equal(state.depthExtent.value, 768)
  state.plane.value = 'xz'
  state.at.value = 5
  state.blocks.value = [1, 1, 2]
  await nextTick()
  await state.generate()
  assert.deepEqual(body.anchors[0].position, [0, 4])
  assert.equal(body.anchors[0].at, 5)
  assert.equal(body.depth_origin, 23)
  assert.equal(body.depth_extent, 512)
  state.plane.value = 'xy'
  state.depthOrigin.value = 10
  await nextTick()
  await state.generate()
  assert.equal(body.anchors[0].position, null)
  assert.equal(body.depth_origin, 10)
  assert.equal(body.depth_extent, 768)
})

test('targets are validated before generation and sent with guidance', async t => {
  let body
  const { state } = await mount(t, async options => {
    body = JSON.parse(options.body)
    return volume()
  })
  assert.deepEqual(state.fractions.value, [0.5, 0.5])
  state.target.value = 'profile'
  state.profileText.value = '0 0.5 0.4'
  await nextTick()
  await state.generate()
  assert.match(state.error.value, /sum to 1/)
  assert.equal(body, undefined)
  state.profileText.value = '0 0.5 0.5\n1 0.2 0.8'
  state.guidance.value = 0
  await nextTick()
  await state.generate()
  assert.deepEqual(body.profile, { interpolation: 'linear', points: [[0, [0.5, 0.5]], [1, [0.2, 0.8]]] })
  assert.equal(body.guidance, 0)
})

test('XY sections require a depth extent when the model has none', async t => {
  const { state } = await mount(t, () => { throw new Error('must not generate') }, { depth_extent: null })
  await state.generate()
  assert.match(state.error.value, /depth extent/)
})

test('health checks retry until the server answers and report the outage', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let attempts = 0
  t.mock.method(globalThis, 'fetch', async path => {
    assert.equal(path, '/api/health')
    attempts += 1
    if (attempts < 3) throw new TypeError('connection refused')
    return Response.json(HEALTH)
  })
  let state
  const app = renderer.createApp({
    setup() {
      state = useGeneration(ref(null))
      return () => null
    },
  })
  app.mount({})
  t.after(() => app.unmount())
  await settle()
  assert.equal(state.health.value, null)
  assert.match(state.healthError.value, /unreachable/)
  state.selectFile({ name: 'section.png' })
  assert.match(state.healthError.value, /unreachable/)
  t.mock.timers.tick(500)
  await settle()
  t.mock.timers.tick(1000)
  await settle()
  assert.equal(attempts, 3)
  assert.equal(state.health.value.crop_size, 1)
  assert.equal(state.healthError.value, '')
})

test('health shows a server error instead of an outage', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json(
    { detail: 'overlap must satisfy 0 <= 2 * overlap < tile_size.' }, { status: 500 },
  ))
  let state
  const app = renderer.createApp({
    setup() {
      state = useGeneration(ref(null))
      return () => null
    },
  })
  app.mount({})
  t.after(() => app.unmount())
  await settle()
  assert.equal(state.health.value, null)
  assert.equal(
    state.healthError.value,
    'Inference server error: overlap must satisfy 0 <= 2 * overlap < tile_size. · retrying',
  )
})

test('unchecking tortuosity skips the server metric', async t => {
  let body
  const { state } = await mount(t, async options => {
    body = JSON.parse(options.body)
    return volume()
  })
  state.measureTortuosity.value = false
  await state.generate()
  assert.equal(body.tortuosity, false)
})
