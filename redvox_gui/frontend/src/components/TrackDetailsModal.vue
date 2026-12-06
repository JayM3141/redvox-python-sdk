<template>
  <div v-if="track" class="modal-backdrop" @click.self="$emit('close')">
    <div class="glass-panel modal-card">
      <div class="modal-header">
        <div class="mh-title-wrap">
          <span class="badge-tag" :class="track.api_version === 'API 1000' ? 'badge-crimson' : 'badge-emerald'">
            {{ track.api_version }}
          </span>
          <h3 class="modal-title">{{ track.filename }}</h3>
        </div>
        <button @click="$emit('close')" class="btn-close-modal">&times;</button>
      </div>

      <div class="modal-body">
        <!-- Waveform Preview Card -->
        <div class="waveform-box">
          <div class="wf-header">
            <span class="wf-label">Normalized Acoustic Waveform Envelope</span>
            <span class="wf-points font-mono">{{ waveformPoints.length }} Envelope Points</span>
          </div>
          <div class="wf-canvas-wrap">
            <svg class="wf-svg" viewBox="0 0 400 80" preserveAspectRatio="none">
              <!-- Center Line -->
              <line x1="0" y1="40" x2="400" y2="40" stroke="rgba(255,255,255,0.1)" stroke-width="1" />
              <!-- Upper Envelope -->
              <path :d="upperEnvelopePath" fill="none" stroke="#00f2fe" stroke-width="2" />
              <!-- Lower Envelope (Mirrored) -->
              <path :d="lowerEnvelopePath" fill="none" stroke="rgba(0, 242, 254, 0.4)" stroke-width="1.5" />
            </svg>
          </div>
        </div>

        <!-- Metadata Grid -->
        <div class="meta-grid">
          <div class="meta-card">
            <span class="mc-label">Station Identifier</span>
            <span class="mc-val font-mono">{{ track.station_id }}</span>
          </div>
          <div class="meta-card">
            <span class="mc-label">Station UUID</span>
            <span class="mc-val font-mono" :title="track.station_uuid">{{ track.station_uuid || 'N/A' }}</span>
          </div>
          <div class="meta-card">
            <span class="mc-label">Sample Rate</span>
            <span class="mc-val font-mono">{{ track.sample_rate_hz }} Hz</span>
          </div>
          <div class="meta-card">
            <span class="mc-label">Duration</span>
            <span class="mc-val font-mono">{{ track.duration_formatted }} ({{ track.duration_s }}s)</span>
          </div>
          <div class="meta-card">
            <span class="mc-label">Audio Samples</span>
            <span class="mc-val font-mono">{{ track.num_samples?.toLocaleString() }}</span>
          </div>
          <div class="meta-card">
            <span class="mc-label">File Size</span>
            <span class="mc-val font-mono">{{ track.file_size_formatted }}</span>
          </div>
          <div class="meta-card full-width">
            <span class="mc-label">First Sample Epoch Timestamp</span>
            <span class="mc-val font-mono">{{ track.epoch_us }} &micro;s &bull; {{ track.display_datetime }}</span>
          </div>
          <div class="meta-card full-width">
            <span class="mc-label">Sensor Description</span>
            <span class="mc-val">{{ track.sensor_description || 'Acoustic / Infrasonic Sensor' }}</span>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <a :href="track.stream_url" download class="btn-rv btn-rv-secondary">
          <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="7 10 12 15 17 10"></polyline>
            <line x1="12" y1="15" x2="12" y2="3"></line>
          </svg>
          Download WAV
        </a>
        <button @click="$emit('play', track)" class="btn-rv btn-rv-primary">
          <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
            <polygon points="5 3 19 12 5 21 5 3"></polygon>
          </svg>
          Play Acoustic Stream
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, watch } from 'vue'

const props = defineProps({
  track: { type: Object, default: null }
})

defineEmits(['close', 'play'])

const waveformPoints = ref([])

async function fetchTrackMetadata() {
  if (!props.track) return
  try {
    const res = await fetch(`/api/audio/metadata/${props.track.id}/`)
    if (res.ok) {
      const data = await res.json()
      waveformPoints.value = data.waveform_peaks || []
    }
  } catch (err) {
    console.error('Failed to load waveform metadata:', err)
  }
}

watch(() => props.track, () => {
  waveformPoints.value = []
  fetchTrackMetadata()
})

onMounted(() => {
  fetchTrackMetadata()
})

const upperEnvelopePath = computed(() => {
  const pts = waveformPoints.value
  if (!pts || pts.length === 0) return 'M 0 40 L 400 40'
  const step = 400 / pts.length
  let path = `M 0 ${40 - (pts[0] || 0) * 35}`
  for (let i = 1; i < pts.length; i++) {
    const x = i * step
    const y = 40 - (pts[i] || 0) * 35
    path += ` L ${x.toFixed(1)} ${y.toFixed(1)}`
  }
  return path
})

const lowerEnvelopePath = computed(() => {
  const pts = waveformPoints.value
  if (!pts || pts.length === 0) return 'M 0 40 L 400 40'
  const step = 400 / pts.length
  let path = `M 0 ${40 + (pts[0] || 0) * 35}`
  for (let i = 1; i < pts.length; i++) {
    const x = i * step
    const y = 40 + (pts[i] || 0) * 35
    path += ` L ${x.toFixed(1)} ${y.toFixed(1)}`
  }
  return path
})
</script>

<style scoped>
.modal-backdrop {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.75);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  z-index: 2000;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
}

.modal-card {
  width: 100%;
  max-width: 640px;
  background: #0f172a;
  border: 1px solid rgba(255, 255, 255, 0.15);
  box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.75);
  overflow: hidden;
  animation: modalEnter 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}

@keyframes modalEnter {
  from { opacity: 0; transform: scale(0.95); }
  to { opacity: 1; transform: scale(1); }
}

.modal-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 18px 24px;
  border-bottom: 1px solid var(--border-color);
}
.mh-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
}
.modal-title {
  font-size: 1.05rem;
  font-weight: 700;
  color: #fff;
}
.btn-close-modal {
  background: transparent;
  border: none;
  color: var(--text-muted);
  font-size: 1.5rem;
  cursor: pointer;
  line-height: 1;
}
.btn-close-modal:hover {
  color: #fff;
}

.modal-body {
  padding: 20px 24px;
  max-height: 70vh;
  overflow-y: auto;
}

.waveform-box {
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  padding: 14px 16px;
  margin-bottom: 20px;
}
.wf-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 8px;
  font-size: 0.75rem;
  color: var(--text-secondary);
}
.wf-canvas-wrap {
  height: 80px;
  width: 100%;
}
.wf-svg {
  width: 100%;
  height: 100%;
}

.meta-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 12px;
}
.meta-card {
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-sm);
  padding: 10px 14px;
}
.meta-card.full-width {
  grid-column: span 2;
}
.mc-label {
  font-size: 0.7rem;
  text-transform: uppercase;
  color: var(--text-muted);
  font-weight: 600;
  display: block;
  margin-bottom: 3px;
}
.mc-val {
  font-size: 0.85rem;
  color: #fff;
  word-break: break-all;
}

.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: 12px;
  padding: 16px 24px;
  border-top: 1px solid var(--border-color);
  background: rgba(0, 0, 0, 0.2);
}
</style>
