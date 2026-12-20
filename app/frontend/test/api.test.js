import assert from 'node:assert/strict'
import test from 'node:test'
import { generateVolume, prepareImage } from '../src/api.js'

const OPTIONS = {
  image: [[0]], plane: 'xy', at: 0, position: null, seed: 0, blocks: [1, 1, 1],
  depthOrigin: 0, depthExtent: 64, guidance: 1, tortuosity: true,
}

test('generation sends the anchor, depth and targets and decodes volume metadata', async t => {
  const image = [[[0.25]], [[0.75]]]
  const profile = { interpolation: 'linear', points: [[0, [0.4, 0.6]], [1, [0.2, 0.8]]] }
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/generate')
    assert.deepEqual(JSON.parse(options.body), {
      anchors: [{ image, plane: 'xz', at: 3, position: [0, 4] }],
      seed: 7,
      guidance: 0.5,
      depth_origin: 23,
      depth_extent: 512,
      tortuosity: true,
      blocks: [2, 1, 1],
      profile,
    })
    return new Response(new Uint8Array([0, 1]), { headers: {
      'X-Volume-Shape': '2,1,1', 'X-Tortuosity': '1.5,inf,unavailable',
    } })
  })
  const result = await generateVolume({
    ...OPTIONS, image, plane: 'xz', at: 3, position: [0, 4], seed: 7, blocks: [2, 1, 1],
    depthOrigin: 23, depthExtent: 512, guidance: 0.5, profile,
  })
  assert.deepEqual(result, { shape: [2, 1, 1], values: new Uint8Array([0, 1]), tortuosity: [1.5, Infinity, null] })
})

test('whole-volume fractions are sent and a skipped tortuosity is reported', async t => {
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    const body = JSON.parse(options.body)
    assert.deepEqual(body.fractions, [0.3, 0.7])
    assert.equal('blocks' in body || 'profile' in body, false)
    return new Response(new Uint8Array([0]), { headers: { 'X-Volume-Shape': '1,1,1', 'X-Tortuosity': 'skipped' } })
  })
  assert.equal((await generateVolume({ ...OPTIONS, fractions: [0.3, 0.7] })).tortuosity, 'skipped')
})

test('without the tortuosity header there is no metric', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array([0]), {
    headers: { 'X-Volume-Shape': '1,1,1' },
  }))
  assert.equal((await generateVolume({ ...OPTIONS, tortuosity: false })).tortuosity, null)
})

for (const shape of ['-1,-1,1', '0,1,1', '0.5,2,1', 'NaN,1,1', '1,1', '']) {
  test(`reject invalid volume dimensions: ${shape}`, async t => {
    t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array([0]), {
      headers: { 'X-Volume-Shape': shape },
    }))
    await assert.rejects(generateVolume(OPTIONS), /invalid volume shape/)
  })
}

test('reject truncated volume data', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(new Uint8Array([0]), {
    headers: { 'X-Volume-Shape': '2,2,2' },
  }))
  await assert.rejects(generateVolume(OPTIONS), /does not match/)
})

test('preparation preserves fractional channels and forwards cancellation', async t => {
  const image = [[[0.25]], [[0.75]]]
  const controller = new AbortController()
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/prepare')
    assert.equal(options.signal, controller.signal)
    assert.deepEqual(JSON.parse(options.body), { image: [[0]] })
    return Response.json({ image })
  })
  assert.deepEqual(await prepareImage([[0]], controller.signal), image)
})

test('structured validation failures produce readable errors', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json(
    { detail: [{ msg: 'value too large' }, { msg: 'missing field' }] }, { status: 422 },
  ))
  await assert.rejects(prepareImage([[0]]), /value too large; missing field/)
})

test('plain-text server errors keep their status text', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response('Internal Server Error', {
    status: 500, statusText: 'Internal Server Error',
  }))
  await assert.rejects(prepareImage([[0]]), /HTTP 500 Internal Server Error/)
})
