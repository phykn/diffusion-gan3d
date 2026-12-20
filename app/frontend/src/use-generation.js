import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { generateVolume, getHealth, prepareImage } from './api.js'
import {
  anchorPlacement, normalizeAt, normalizeBlocks, normalizeSeed, parseFractions, parseProfile,
} from './input-state.js'

function retryAfter(delay, signal) {
  if (signal.aborted) return Promise.resolve()
  return new Promise(resolve => {
    const finish = () => {
      clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    const timer = setTimeout(finish, delay)
    signal.addEventListener('abort', finish, { once: true })
  })
}

export function phaseFractions(values, numPhases) {
  const counts = new Array(numPhases).fill(0)
  for (const label of values) if (label < numPhases) counts[label]++
  return counts.map(count => count / values.length)
}

export function useGeneration(cropEditor) {
  const file = ref(null)
  const cropReady = ref(false)
  const health = ref(null)
  const healthError = ref('')
  const seed = ref(0)
  const blocks = ref([1, 1, 1])
  const plane = ref('xy')
  const at = ref(0)
  const depthOrigin = ref(0)
  const depthExtent = ref(null)
  // 'none', 'volume' (fractions of the whole volume) or 'profile' (over depth).
  const target = ref('none')
  const fractions = ref([])
  const profileText = ref('')
  const interpolation = ref('linear')
  const guidance = ref(1)
  const measureTortuosity = ref(true)
  const busy = ref(false)
  const result = ref(null)
  const error = ref('')
  const ready = computed(() => !!(file.value && cropReady.value && health.value && !busy.value))
  const lifetime = new AbortController()
  let revision = 0

  async function connect() {
    const { signal } = lifetime
    for (let delay = 500; !signal.aborted; delay = Math.min(delay * 2, 5000)) {
      try {
        const model = await getHealth(signal)
        if (signal.aborted) return
        health.value = model
        depthExtent.value = model.depth_extent ?? null
        guidance.value = model.guidance
        fractions.value = Array.from({ length: model.num_phases }, () => 1 / model.num_phases)
        healthError.value = ''
        return
      } catch (reason) {
        if (signal.aborted) return
        healthError.value = reason instanceof TypeError
          ? 'Inference server unreachable · retrying'
          : `Inference server error: ${reason.message} · retrying`
        await retryAfter(delay, signal)
      }
    }
  }

  function invalidateResult() {
    revision += 1
    result.value = null
    error.value = ''
  }

  function selectFile(selected) {
    invalidateResult()
    cropReady.value = false
    file.value = selected
  }

  function targetsFor(model) {
    if (target.value === 'volume') return { fractions: parseFractions(fractions.value, model.num_phases) }
    if (target.value === 'profile') {
      return { profile: { interpolation: interpolation.value, points: parseProfile(profileText.value, model.num_phases) } }
    }
    return {}
  }

  function optionsFor(crop) {
    const model = health.value
    const blockCounts = normalizeBlocks(blocks.value, model.max_axis_blocks)
    // A side crop sits at its own source rows, so it sets the depth itself.
    const [origin, extent] = plane.value === 'xy'
      ? [depthOrigin.value, depthExtent.value]
      : [crop.cropOrigin[0], crop.sourceShape[0]]
    if (!Number.isFinite(origin) || !(Number.isFinite(extent) && extent > 0)) {
      throw new Error('Enter a depth origin and a positive coating depth extent in source pixels.')
    }
    if (!(Number.isFinite(guidance.value) && guidance.value >= 0)) {
      throw new Error('Guidance must be a non-negative number.')
    }
    return {
      plane: plane.value,
      at: normalizeAt(at.value, plane.value, blockCounts, model),
      position: anchorPlacement(plane.value, blockCounts, model),
      seed: normalizeSeed(seed.value),
      blocks: blockCounts,
      depthOrigin: origin,
      depthExtent: extent,
      guidance: guidance.value,
      tortuosity: measureTortuosity.value,
      ...targetsFor(model),
    }
  }

  async function generate() {
    if (!ready.value) return
    const { signal } = lifetime
    const inputRevision = revision
    const current = () => !signal.aborted && revision === inputRevision
    busy.value = true
    error.value = ''
    try {
      const crop = cropEditor.value?.getAnchorImage()
      if (!crop) {
        throw new Error(`Choose a valid ${health.value.crop_size} × ${health.value.crop_size} crop first.`)
      }
      const options = optionsFor(crop)
      const image = await prepareImage(crop.image, signal)
      if (!current()) return
      const volume = await generateVolume({ ...options, image }, signal)
      if (!current()) return
      result.value = { ...volume, fractions: phaseFractions(volume.values, health.value.num_phases) }
    } catch (reason) {
      if (current()) error.value = reason instanceof Error ? reason.message : String(reason)
    } finally {
      busy.value = false
    }
  }

  const inputs = [seed, plane, at, depthOrigin, depthExtent, blocks, target, fractions, profileText, interpolation, guidance]
  watch(inputs, invalidateResult, {
    deep: true,
    flush: 'sync',
  })
  onMounted(connect)
  onBeforeUnmount(() => lifetime.abort())

  return {
    file, cropReady, health, healthError, seed, blocks, plane, at, depthOrigin, depthExtent,
    target, fractions, profileText, interpolation, guidance, measureTortuosity, busy, result, error, ready, selectFile, invalidateResult, generate,
  }
}
