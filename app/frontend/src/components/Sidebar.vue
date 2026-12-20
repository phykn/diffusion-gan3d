<script setup>
import { computed, ref } from 'vue'
import { MIN_BLOCKS, PLANES, anchorNote, lrExtent, normalizeBlock, normalizeSeed } from '../input-state.js'

const props = defineProps({
  file: File,
  health: Object,
  healthError: String,
  busy: Boolean,
  ready: Boolean,
  error: String,
  fractionsResult: Array,
  tortuosity: [Array, String],
})
const seed = defineModel('seed', { type: Number })
const blocks = defineModel('blocks', { type: Array })
const plane = defineModel('plane', { type: String })
const at = defineModel('at', { type: Number })
const depthOrigin = defineModel('depthOrigin', { type: Number })
const depthExtent = defineModel('depthExtent', { type: Number })
const target = defineModel('target', { type: String })
const fractions = defineModel('fractions', { type: Array })
const profileText = defineModel('profileText', { type: String })
const interpolation = defineModel('interpolation', { type: String })
const guidance = defineModel('guidance', { type: Number })
const measureTortuosity = defineModel('measureTortuosity', { type: Boolean })
const emit = defineEmits(['select-file', 'generate'])
const dragging = ref(false)
const blockLimit = computed(() => props.health?.max_axis_blocks ?? MIN_BLOCKS)
const blockNote = computed(() => anchorNote(plane.value, blocks.value))
const normal = computed(() => ({ xy: 'Z', xz: 'Y', yz: 'X' })[plane.value])
const atLimit = computed(() => {
  const model = props.health
  if (!model) return 0
  const count = blocks.value[{ xy: 0, xz: 1, yz: 2 }[plane.value]]
  return lrExtent(count, model.lr_size, model.overlap) - 1
})
const phaseNames = computed(() => Array.from({ length: props.health?.num_phases ?? 0 }, (_, phase) =>
  phase === props.health.pore_phase ? `Pore (${phase})` : `Phase ${phase}`))
const realized = computed(() => phaseNames.value.map((name, phase) => [
  name, Number.isFinite(props.fractionsResult?.[phase]) ? `${(props.fractionsResult[phase] * 100).toFixed(2)}%` : '—',
]))
const tortuosityNote = computed(() => props.tortuosity === 'skipped'
  ? `Pore tortuosity skipped: volumes over ${props.health?.tortuosity_max_voxels?.toLocaleString()} voxels are too slow to solve.`
  : null)
const tortuosityValues = computed(() => ['Z', 'Y', 'X'].map((name, axis) => {
  const value = Array.isArray(props.tortuosity) ? props.tortuosity[axis] : undefined
  return [`τ pore ${name}`, value === Infinity ? '∞' : Number.isFinite(value) ? value.toFixed(3) : '—']
}))

function updateFraction(phase, input) {
  fractions.value = fractions.value.map((previous, index) => index === phase ? Number(input.value) : previous)
}

function select(files) {
  dragging.value = false
  if (!props.busy && files?.length) emit('select-file', files[0])
}

function upload(event) {
  select(event.target.files)
  event.target.value = ''
}

function updateSeed(input) {
  seed.value = normalizeSeed(input.value)
  input.value = String(seed.value)
}

function updateBlock(axis, input) {
  const value = normalizeBlock(input.value, blockLimit.value)
  blocks.value = blocks.value.map((previous, index) => index === axis ? value : previous)
  input.value = String(value)
}
</script>

<template>
  <aside class="sidebar">
    <div class="sidebar-section">
      <label
        class="upload-button"
        :class="{ 'upload-button--dragging': dragging, 'upload-button--disabled': busy }"
        @dragenter.prevent="!busy && (dragging = true)"
        @dragover.prevent
        @dragleave.prevent="dragging = false"
        @drop.prevent="select($event.dataTransfer.files)"
      >
        <input
          class="visually-hidden"
          type="file"
          accept="image/png"
          :disabled="busy"
          @change="upload"
        >
        <strong>{{ file?.name || 'Upload image' }}</strong>
      </label>
    </div>
    <label class="number-control">
      <span>Anchor plane</span>
      <select v-model="plane" :disabled="busy">
        <option v-for="name in PLANES" :key="name" :value="name">{{ name.toUpperCase() }}</option>
      </select>
    </label>
    <label class="number-control" :title="`LR voxel index along ${normal}`">
      <span>At {{ normal }} (0–{{ atLimit }})</span>
      <input v-model.number="at" type="number" min="0" :max="atLimit" step="1" :disabled="busy">
    </label>
    <template v-if="plane === 'xy'">
      <label class="number-control" title="Source pixels of the top output row below the coating surface">
        <span>Depth origin (px)</span>
        <input v-model.number="depthOrigin" type="number" :disabled="busy">
      </label>
      <label class="number-control" title="Coating thickness in source pixels">
        <span>Depth extent (px)</span>
        <input v-model.number="depthExtent" type="number" min="1" :disabled="busy">
      </label>
    </template>
    <p v-else class="status">Depth follows the crop rows; the extent is the uploaded image height.</p>
    <div class="blocks-control">
      <span>Blocks</span>
      <label v-for="(name, index) in ['Z', 'Y', 'X']" :key="name">
        <small>{{ name }}</small>
        <input
          :value="blocks[index]"
          type="number"
          :min="MIN_BLOCKS"
          :max="blockLimit"
          step="1"
          :disabled="busy"
          @change="updateBlock(index, $event.target)"
        >
      </label>
    </div>
    <p v-if="blockNote" class="status">{{ blockNote }}</p>
    <label class="number-control">
      <span>Seed</span>
      <input :value="seed" type="number" min="0" step="1" :disabled="busy" @change="updateSeed($event.target)">
    </label>
    <label class="number-control">
      <span>Target fractions</span>
      <select v-model="target" :disabled="busy">
        <option value="none">None</option>
        <option value="volume">Whole volume</option>
        <option value="profile">Depth profile</option>
      </select>
    </label>
    <template v-if="target === 'volume'">
      <label v-for="(name, phase) in phaseNames" :key="name" class="number-control">
        <span>{{ name }}</span>
        <input :value="fractions[phase]" type="number" min="0" max="1" step="0.01" :disabled="busy"
          @change="updateFraction(phase, $event.target)">
      </label>
    </template>
    <template v-if="target === 'profile'">
      <label class="number-control">
        <span>Interpolation</span>
        <select v-model="interpolation" :disabled="busy">
          <option value="linear">Linear</option>
          <option value="constant">Constant</option>
        </select>
      </label>
      <textarea v-model="profileText" class="profile-input" rows="4" :disabled="busy"
        :placeholder="`depth ${phaseNames.map((_, phase) => `f${phase}`).join(' ')}\n0 …\n1 …`" />
      <p class="status">One line per point: depth (0 surface, 1 substrate) then {{ phaseNames.length }} fractions summing to 1.</p>
    </template>
    <label class="number-control" title="DPS strength toward the anchor and target fractions; 0 turns it off">
      <span>Guidance</span>
      <input v-model.number="guidance" type="number" min="0" step="0.1" :disabled="busy">
    </label>
    <label class="number-control" title="Pore tortuosity along each axis, solved on the server before the volume is sent; slow for large volumes.">
      <span>Tortuosity</span>
      <input v-model="measureTortuosity" class="toggle" type="checkbox" :disabled="busy">
    </label>
    <button class="primary-button" type="button" :disabled="!ready" @click="emit('generate')">
      {{ busy ? 'RUNNING…' : 'RUN' }}
    </button>
    <p v-if="error" class="status status--error">{{ error }}</p>
    <dl class="metrics">
      <div v-for="[label, value] in [...realized, ...tortuosityValues]" :key="label">
        <dt>{{ label }}</dt>
        <dd>{{ value }}</dd>
      </div>
    </dl>
    <p v-if="tortuosityNote" class="status">{{ tortuosityNote }}</p>
    <div class="server-state" :class="{ ready: health }">
      <span></span>{{ health ? `Inference ready · ${health.device}` : healthError || 'Connecting to inference…' }}
    </div>
  </aside>
</template>
