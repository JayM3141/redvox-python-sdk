<template>
  <div class="md-studio">
    <div class="glass-panel md-card">
      <div class="md-head">
        <div>
          <h3>Dual &amp; Multi-Device Sensor Array Sync Studio</h3>
          <p class="md-sub">Align 2+ RedVox devices side-by-side on a shared UTC clock, stream simultaneously with per-channel muting/solo/pan, and export overlapping timestamps as a single merged holistic audio file.</p>
        </div>
        <div class="md-actions">
          <button @click="loadDemo(2026)" :disabled="demoLoading" class="btn-rv btn-rv-secondary">
            {{ demoLoading ? 'Generating...' : 'Load 4-Corner 2026 Demo Array' }}
          </button>
          <button @click="loadOverlaps" class="btn-rv btn-rv-secondary">Scan Overlaps</button>
        </div>
      </div>

      <div class="station-picker">
        <label v-for="st in stationDetails" :key="st.station_id" class="st-chip" :class="{ selected: selectedStations.includes(st.station_id) }">
          <input type="checkbox" :value="st.station_id" v-model="selectedStations" />
          <span class="font-mono"><strong>{{ st.station_id }}</strong> ({{ st.device }})</span>
        </label>
      </div>
      <div class="md-actions" style="margin-top: 10px;">
        <button @click="alignSelected(false)" :disabled="!selectedStations.length" class="btn-rv btn-rv-primary">Align Selected ({{ selectedStations.length }})</button>
        <button @click="alignSelected(true)" :disabled="selectedStations.length < 2" class="btn-rv btn-rv-secondary">Snap to Exact Overlap</button>
      </div>

      <div v-if="overlaps.length" class="overlap-list">
        <div v-for="w in overlaps" :key="w.window_id" class="overlap-item" @click="openWindow(w)">
          <div>
            <span class="badge-tag badge-emerald">{{ w.device_count }} DEVICES</span>
            <strong class="font-mono" style="margin-left: 8px;">{{ w.duration_formatted }}</strong>
            <div class="font-mono md-sub">{{ w.display_start }} &rarr; {{ w.display_end }} ({{ w.station_ids.join(', ') }})</div>
          </div>
          <button class="btn-rv btn-rv-secondary">Open &rarr;</button>
        </div>
      </div>
    </div>

    <div v-if="aligned" class="glass-panel md-card">
      <div class="md-head">
        <div>
          <h4>Simultaneous Multi-Stream Mixer ({{ aligned.station_count }} Channels @ {{ aligned.sample_rate_hz }} Hz)</h4>
          <p class="md-sub font-mono">
            {{ aligned.display_start }} &rarr; {{ aligned.display_end }}
            <span v-if="aligned.strict_overlap"> | Overlap: {{ aligned.strict_overlap.duration_formatted }}</span>
          </p>
        </div>
        <div class="md-actions">
          <button @click="seekRel(-5)" class="btn-rv btn-rv-secondary">-5s</button>
          <button @click="togglePlay" :disabled="!streamsReady" class="btn-rv btn-rv-primary">
            {{ isPlaying ? 'Pause All' : (streamsReady ? 'Play All Simultaneously' : 'Decoding...') }}
          </button>
          <button @click="stopAll" class="btn-rv btn-rv-secondary">Stop</button>
          <button @click="seekRel(5)" class="btn-rv btn-rv-secondary">+5s</button>
          <select v-model.number="speed" @change="applySpeed" class="md-select font-mono">
            <option v-for="s in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]" :key="s" :value="s">{{ s }}x</option>
          </select>
        </div>
      </div>

      <div class="master-bar" @click="seekBar($event)">
        <div v-if="aligned.strict_overlap && aligned.duration_s" class="overlap-band" :style="{
          left: (aligned.strict_overlap.start_rel_s / aligned.duration_s * 100) + '%',
          width: (aligned.strict_overlap.duration_s / aligned.duration_s * 100) + '%'
        }"></div>
        <div class="playhead" :style="{ left: progressPct + '%' }"></div>
        <span class="font-mono bar-label">{{ currentTime.toFixed(1) }}s / {{ aligned.duration_s }}s</span>
      </div>

      <div class="channels-grid">
        <div v-for="(ch, idx) in aligned.channels" :key="ch.station_id" class="ch-card" :class="{ muted: !isAudible(ch.station_id) }">
          <div class="ch-top">
            <input v-model="chState[ch.station_id].label" class="ch-label-input" />
            <div class="ch-btns">
              <button @click="toggleMute(ch.station_id)" :class="{ active: chState[ch.station_id].muted }" class="ms-btn">M</button>
              <button @click="toggleSolo(ch.station_id)" :class="{ solo: soloSet.has(ch.station_id) }" class="ms-btn">S</button>
            </div>
          </div>
          <div class="ch-meta font-mono">St {{ ch.station_id }} &bull; {{ ch.device }} &bull; {{ ch.rms_db }} dB &bull; Lag {{ ch.lag_vs_ref_ms || 0 }}ms</div>
          <div class="ch-wave" @click="seekBar($event)">
            <svg viewBox="0 0 240 60" preserveAspectRatio="none">
              <rect v-for="(pk, bi) in ch.waveform_peaks" :key="bi" :x="bi * (240 / ch.waveform_peaks.length)" :y="30 - Math.max(1, pk * 27)" :width="0.9" :height="Math.max(2, pk * 54)" :fill="isAudible(ch.station_id) ? palette[idx % palette.length] : '#475569'" />
            </svg>
            <div class="playhead" :style="{ left: progressPct + '%' }"></div>
          </div>
          <div class="ch-sliders">
            <label>Gain {{ Math.round(chState[ch.station_id].gain * 100) }}%
              <input type="range" min="0" max="2" step="0.05" v-model.number="chState[ch.station_id].gain" @input="updateGains" />
            </label>
            <label>Pan {{ chState[ch.station_id].pan }}
              <input type="range" min="-1" max="1" step="0.05" v-model.number="chState[ch.station_id].pan" @input="updateGains" />
            </label>
          </div>
        </div>
      </div>

      <div class="export-bar">
        <select v-model="mergeOpts.mix_mode" class="md-select">
          <option value="mono_mix">Holistic Mono Mix (1 ch WAV)</option>
          <option value="stereo_mix">Spatial Stereo Mix (2 ch WAV)</option>
          <option value="multichannel">Multi-Channel Synced WAV (N ch)</option>
        </select>
        <select v-model="mergeOpts.norm" class="md-select">
          <option value="peak">Peak Normalized</option>
          <option value="rms_match">RMS-Matched Array</option>
          <option value="none">Raw Levels</option>
        </select>
        <label class="chk"><input type="checkbox" v-model="mergeOpts.overlap_only" /> Overlap Only</label>
        <label class="chk"><input type="checkbox" v-model="mergeOpts.align_delay" /> Align Delays</label>
        <label class="chk"><input type="checkbox" v-model="mergeOpts.bundle_zip" /> ZIP + JSON</label>
        <button @click="exportMerged" :disabled="exporting" class="btn-rv btn-rv-primary">
          {{ exporting ? 'Merging...' : 'Export Single Merged Overlapping Audio' }}
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted, onUnmounted } from 'vue'

const props = defineProps({ stationDetails: { type: Array, default: () => [] } })
const emit = defineEmits(['refresh-catalog'])

const palette = ['#00f2fe', '#ff3b53', '#10b981', '#f59e0b', '#a855f7']
const overlaps = ref([])
const selectedStations = ref([])
const aligned = ref(null)
const chState = reactive({})
const soloSet = ref(new Set())
const demoLoading = ref(false)
const streamsReady = ref(false)
const isPlaying = ref(false)
const currentTime = ref(0)
const speed = ref(1.0)
const exporting = ref(false)
const mergeOpts = reactive({ mix_mode: 'mono_mix', norm: 'peak', overlap_only: true, align_delay: false, bundle_zip: false })

let ctx = null, masterGain = null, buffers = {}, sources = {}, gains = {}, pans = {}, startCtx = 0, startOff = 0, raf = null

const progressPct = computed(() => (!aligned.value?.duration_s ? 0 : Math.min(100, (currentTime.value / aligned.value.duration_s) * 100)))

function isAudible(sid) {
  const s = chState[sid]
  if (!s || s.muted || s.gain <= 0) return false
  return soloSet.value.size ? soloSet.value.has(sid) : true
}

async function loadOverlaps() {
  const r = await fetch('/api/audio/multidevice/overlaps/')
  if (r.ok) overlaps.value = (await r.json()).windows || []
}

async function loadDemo(year = 2026) {
  demoLoading.value = true
  try {
    const r = await fetch('/api/audio/multidevice/demo_array/', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ year }) })
    const d = await r.json()
    emit('refresh-catalog')
    await loadOverlaps()
    if (d.overlap_windows?.length) await openWindow(d.overlap_windows[0])
  } finally { demoLoading.value = false }
}

async function openWindow(w) {
  selectedStations.value = [...w.station_ids]
  await fetchAligned(w.station_ids, w.union_start_epoch_s, w.union_end_epoch_s, false)
}

async function alignSelected(strictOnly) {
  await fetchAligned(selectedStations.value, null, null, strictOnly)
}

async function fetchAligned(stations, start, end, strictOnly) {
  stopAll()
  streamsReady.value = false
  const p = new URLSearchParams({ stations: stations.join(',') })
  if (start != null) p.set('start', String(start))
  if (end != null) p.set('end', String(end))
  if (strictOnly) p.set('strict_only', '1')
  const r = await fetch(`/api/audio/multidevice/aligned/?${p.toString()}`)
  const d = await r.json()
  if (!r.ok || !d.success) { alert(d.error || 'Could not align stations'); return }
  aligned.value = d
  currentTime.value = 0
  soloSet.value = new Set()
  for (const ch of d.channels) {
    chState[ch.station_id] = { label: ch.default_label, muted: false, gain: 1.0, pan: ch.default_pan ?? 0.0 }
  }
  const AC = window.AudioContext || window.webkitAudioContext
  if (!ctx) { ctx = new AC(); masterGain = ctx.createGain(); masterGain.connect(ctx.destination) }
  buffers = {}
  await Promise.all(d.channels.map(async ch => {
    const ab = await (await fetch(ch.stream_url)).arrayBuffer()
    buffers[ch.station_id] = await ctx.decodeAudioData(ab)
  }))
  streamsReady.value = true
}

function clearSources() {
  for (const k of Object.keys(sources)) { try { sources[k].onended = null; sources[k].stop() } catch {} }
  sources = {}; gains = {}; pans = {}
  if (raf) { cancelAnimationFrame(raf); raf = null }
}

function startFrom(off) {
  if (!aligned.value || !streamsReady.value) return
  if (ctx.state === 'suspended') ctx.resume()
  clearSources()
  const t0 = ctx.currentTime + 0.04
  startCtx = t0; startOff = Math.max(0, Math.min(aligned.value.duration_s - 0.01, off))
  let first = null
  for (const ch of aligned.value.channels) {
    const sid = ch.station_id
    if (!buffers[sid]) continue
    const s = ctx.createBufferSource(); s.buffer = buffers[sid]; s.playbackRate.value = speed.value
    const g = ctx.createGain()
    const p = ctx.createStereoPanner ? ctx.createStereoPanner() : null
    s.connect(g)
    if (p) { g.connect(p); p.connect(masterGain); pans[sid] = p } else g.connect(masterGain)
    sources[sid] = s; gains[sid] = g
    if (!first) first = s
    s.start(t0, startOff)
  }
  updateGains()
  isPlaying.value = true
  if (first) first.onended = () => { isPlaying.value = false; clearSources() }
  const tick = () => {
    if (!isPlaying.value) return
    currentTime.value = Math.min(aligned.value.duration_s, startOff + Math.max(0, (ctx.currentTime - startCtx) * speed.value))
    raf = requestAnimationFrame(tick)
  }
  raf = requestAnimationFrame(tick)
}

function togglePlay() { isPlaying.value ? (isPlaying.value = false, clearSources()) : startFrom(currentTime.value) }
function stopAll() { isPlaying.value = false; clearSources(); currentTime.value = 0 }
function seekRel(d) { const t = Math.max(0, Math.min(aligned.value?.duration_s || 0, currentTime.value + d)); currentTime.value = t; if (isPlaying.value) startFrom(t) }
function seekBar(e) {
  if (!aligned.value) return
  const r = e.currentTarget.getBoundingClientRect()
  const t = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * aligned.value.duration_s
  currentTime.value = t
  if (isPlaying.value) startFrom(t)
}
function applySpeed() { if (isPlaying.value) startFrom(currentTime.value) }
function updateGains() {
  if (!ctx) return
  for (const sid of Object.keys(gains)) {
    gains[sid].gain.setTargetAtTime(isAudible(sid) ? chState[sid].gain : 0, ctx.currentTime, 0.015)
    if (pans[sid]) pans[sid].pan.setTargetAtTime(chState[sid].pan, ctx.currentTime, 0.015)
  }
}
function toggleMute(sid) { chState[sid].muted = !chState[sid].muted; updateGains() }
function toggleSolo(sid) { const n = new Set(soloSet.value); n.has(sid) ? n.delete(sid) : n.add(sid); soloSet.value = n; updateGains() }

async function exportMerged() {
  if (!aligned.value) return
  exporting.value = true
  try {
    const stations = aligned.value.channels.map(c => c.station_id)
    const gMap = {}, pMap = {}, lMap = {}, muted = []
    for (const sid of stations) {
      gMap[sid] = chState[sid].gain; pMap[sid] = chState[sid].pan; lMap[sid] = chState[sid].label
      if (!isAudible(sid)) muted.push(sid)
    }
    const r = await fetch('/api/audio/multidevice/export_merged/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stations, start: aligned.value.start_epoch_s, end: aligned.value.end_epoch_s,
        ...mergeOpts, gains: gMap, pans: pMap, muted, channel_labels: lMap
      })
    })
    if (!r.ok) { alert((await r.json().catch(() => ({}))).error || 'Merge export failed'); return }
    const blob = await r.blob()
    const u = URL.createObjectURL(blob)
    const a = document.createElement('a'); a.href = u; a.download = mergeOpts.bundle_zip ? 'redvox_merged_profile.zip' : 'redvox_merged_overlap.wav'
    a.click(); URL.revokeObjectURL(u)
  } finally { exporting.value = false }
}

onMounted(() => loadOverlaps())
onUnmounted(() => { stopAll(); if (ctx) ctx.close().catch(() => {}) })
</script>

<style scoped>
.md-studio { display: flex; flex-direction: column; gap: 18px; margin-bottom: 40px; }
.md-card { padding: 20px; }
.md-head { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
.md-sub { font-size: 0.78rem; color: var(--text-muted); margin: 4px 0 0; }
.md-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.station-picker { display: flex; flex-wrap: wrap; gap: 8px; }
.st-chip { display: flex; gap: 6px; align-items: center; padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border-color); font-size: 0.78rem; cursor: pointer; background: rgba(0,0,0,0.25); }
.st-chip.selected { border-color: var(--rv-crimson); background: rgba(255,59,83,0.14); }
.overlap-list { margin-top: 14px; display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 10px; }
.overlap-item { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border-color); background: rgba(0,0,0,0.3); cursor: pointer; }
.master-bar { position: relative; height: 28px; background: #070a12; border-radius: 6px; border: 1px solid var(--border-color); cursor: pointer; margin-bottom: 14px; overflow: hidden; display: flex; align-items: center; padding: 0 10px; }
.overlap-band { position: absolute; top: 0; height: 100%; background: rgba(16,185,129,0.22); border-left: 1px solid #10b981; border-right: 1px solid #10b981; }
.playhead { position: absolute; top: 0; height: 100%; width: 2px; background: #ff3b53; pointer-events: none; }
.bar-label { position: relative; font-size: 0.74rem; color: #e2e8f0; pointer-events: none; }
.channels-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; margin-bottom: 16px; }
.ch-card { background: rgba(0,0,0,0.3); border: 1px solid rgba(0,242,254,0.3); border-radius: 10px; padding: 12px; }
.ch-card.muted { opacity: 0.6; border-color: var(--border-color); }
.ch-top { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.ch-label-input { flex: 1; background: rgba(0,0,0,0.45); color: #fff; border: 1px solid var(--border-color); border-radius: 6px; padding: 4px 8px; font-size: 0.8rem; }
.ch-btns { display: flex; gap: 4px; }
.ms-btn { width: 28px; height: 28px; border-radius: 6px; border: 1px solid var(--border-color); background: transparent; color: #fff; font-weight: 700; cursor: pointer; }
.ms-btn.active { background: #ff3b53; border-color: #ff3b53; }
.ms-btn.solo { background: #f59e0b; border-color: #f59e0b; color: #000; }
.ch-meta { font-size: 0.7rem; color: var(--text-muted); margin-bottom: 8px; }
.ch-wave { position: relative; height: 64px; background: #070a12; border-radius: 6px; overflow: hidden; cursor: pointer; margin-bottom: 8px; }
.ch-wave svg { width: 100%; height: 100%; display: block; }
.ch-sliders { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 0.72rem; color: var(--text-muted); }
.ch-sliders input { width: 100%; }
.export-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding-top: 14px; border-top: 1px solid var(--border-color); }
.md-select { background: rgba(0,0,0,0.45); color: #fff; border: 1px solid var(--border-color); border-radius: 6px; padding: 6px 10px; font-size: 0.78rem; }
.chk { font-size: 0.78rem; color: #e2e8f0; display: flex; gap: 5px; align-items: center; }
</style>
