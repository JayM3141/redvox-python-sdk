<template>
  <div class="app-root">
    <!-- Top Navigation Header -->
    <header class="app-header glass-panel">
      <div class="header-left">
        <a href="/" class="header-logo">
          <div class="logo-mark">
            <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <path d="M11 5L6 9H2v6h4l5 4V5z"></path>
              <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
            </svg>
          </div>
          <div class="logo-text">
            <span class="logo-title">Red<span class="text-crimson">Vox</span> Next-Gen</span>
            <span class="logo-subtitle">Continuous Audio &amp; Infrasound Suite</span>
          </div>
        </a>
        <span class="badge-tag badge-cyan">v3.13 Next-Gen</span>
      </div>

      <div class="header-right">
        <button @click="showCloudModal = true" class="btn-rv btn-rv-secondary">
          <svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"></path>
          </svg>
          Cloud API Sync
        </button>
        <button @click="triggerBulkExtract" :disabled="bulkExtracting" class="btn-rv btn-rv-secondary">
          <svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
          </svg>
          <span v-if="bulkExtracting">Extracting...</span>
          <span v-else>Pre-Cache Audio</span>
        </button>
        <a href="/" class="btn-rv btn-rv-secondary">
          &larr; Classic RedVox GUI
        </a>
      </div>
    </header>

    <!-- Main Content Container -->
    <main class="main-content">
      <!-- KPI Stats Banner -->
      <KpiBanner 
        :total-files="catalog.total_files"
        :total-duration="catalog.total_duration_formatted"
        :total-duration-seconds="catalog.total_duration_seconds"
        :total-stations="catalog.total_stations"
        :stations-list="catalog.stations"
        :is-playing="isPlaying"
        @refresh="loadCatalog(true)"
        @toggle-cloud="showCloudModal = true"
      />

      <!-- Mode Switcher -->
      <div class="tab-bar">
        <button @click="activeTab = 'chronological'" :class="{ active: activeTab === 'chronological' }" class="tab-btn">
          Chronological Library &amp; Bulk Extraction
        </button>
        <button @click="activeTab = 'multidevice'" :class="{ active: activeTab === 'multidevice' }" class="tab-btn">
          Multi-Device Array &amp; Simultaneous Sync Studio ({{ catalog.overlap_windows_count || 0 }} Overlaps)
        </button>
      </div>

      <template v-if="activeTab === 'chronological'">
        <!-- Real-Time Audio Visualizer & Spectrum -->
        <AudioVisualizer 
          :audio-element="audioRef"
          :is-playing="isPlaying"
          :current-track="currentTrack"
        />

        <!-- Chronological Archive & Timeline Navigator -->
        <ChronologicalNavigator 
          :hierarchy="catalog.hierarchy"
          :tracks="catalog.tracks"
          :stations="catalog.stations"
          :selectable-years="catalog.selectable_years"
          :current-track="currentTrack"
          :is-playing="isPlaying"
          @select-track="playTrack"
          @inspect-track="inspectTrack"
          @play-continuous="playContinuousTracks"
          @bulk-download="handleBulkDownload"
          @open-cloud="openCloudForYear"
          @load-demo="loadDemoAndSwitch"
        />
      </template>

      <MultiDeviceStudio
        v-else
        :station-details="catalog.station_details || []"
        @refresh-catalog="loadCatalog(true)"
      />
    </main>

    <!-- Master Continuous Audio Player Bar -->
    <AudioPlayerBar 
      :current-track="currentTrack"
      :is-playing="isPlaying"
      :current-time="currentTime"
      :duration="duration"
      :buffered="buffered"
      :playback-speed="playbackSpeed"
      :is-continuous-play="isContinuousPlay"
      :repeat-mode="repeatMode"
      :volume="volume"
      :is-muted="isMuted"
      @toggle-play="togglePlay"
      @seek="seekAudio"
      @skip="skipAudio"
      @rewind="rewindAudio"
      @next-track="playNextTrack"
      @prev-track="playPrevTrack"
      @update:speed="setSpeed"
      @update:continuous="val => isContinuousPlay = val"
      @update:repeat="val => repeatMode = val"
      @update:volume="setVolume"
      @toggle-mute="toggleMute"
    />

    <!-- Hidden Native Audio Element -->
    <audio 
      ref="audioRef" 
      crossorigin="anonymous"
      @timeupdate="onTimeUpdate" 
      @durationchange="onDurationChange" 
      @progress="onProgress"
      @ended="onTrackEnded"
      @play="isPlaying = true"
      @pause="isPlaying = false"
    ></audio>

    <!-- Modal Dialogs -->
    <TrackDetailsModal 
      v-if="inspectedTrack" 
      :track="inspectedTrack" 
      @close="inspectedTrack = null"
      @play="playTrackFromModal"
    />

    <CloudApiConnector 
      v-if="showCloudModal" 
      :selectable-years="catalog.selectable_years || [2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026,2027]"
      :initial-year="cloudInitialYear"
      @close="showCloudModal = false"
      @synced="loadCatalog(true)"
    />
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import KpiBanner from './components/KpiBanner.vue'
import AudioVisualizer from './components/AudioVisualizer.vue'
import ChronologicalNavigator from './components/ChronologicalNavigator.vue'
import AudioPlayerBar from './components/AudioPlayerBar.vue'
import TrackDetailsModal from './components/TrackDetailsModal.vue'
import CloudApiConnector from './components/CloudApiConnector.vue'
import MultiDeviceStudio from './components/MultiDeviceStudio.vue'

const activeTab = ref('chronological')
const cloudInitialYear = ref('2026')

const catalog = ref({
  total_files: 0,
  total_duration_seconds: 0,
  total_duration_formatted: '00:00',
  total_stations: 0,
  stations: [],
  station_details: [],
  selectable_years: [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027],
  overlap_windows_count: 0,
  hierarchy: [],
  tracks: []
})

const audioRef = ref(null)
const currentTrack = ref(null)
const isPlaying = ref(false)
const currentTime = ref(0)
const duration = ref(0)
const buffered = ref(0)
const playbackSpeed = ref(1.0)
const isContinuousPlay = ref(true)
const repeatMode = ref('all') // 'off', 'one', 'all'
const volume = ref(1.0)
const isMuted = ref(false)

const inspectedTrack = ref(null)
const showCloudModal = ref(false)
const bulkExtracting = ref(false)

async function loadCatalog(force = false) {
  try {
    const res = await fetch(`/api/audio/catalog/?refresh=${force ? '1' : '0'}`)
    if (res.ok) {
      catalog.value = await res.json()
      // If no track is selected yet and we have tracks, default to the first chronological file
      if (!currentTrack.value && catalog.value.tracks && catalog.value.tracks.length > 0) {
        currentTrack.value = catalog.value.tracks[0]
      }
    }
  } catch (err) {
    console.error('Failed to load audio catalog:', err)
  }
}

function playTrack(track) {
  if (!audioRef.value) return

  if (currentTrack.value && currentTrack.value.id === track.id) {
    togglePlay()
    return
  }

  currentTrack.value = track
  audioRef.value.src = track.stream_url
  audioRef.value.playbackRate = playbackSpeed.value
  audioRef.value.load()
  audioRef.value.play().then(() => {
    isPlaying.value = true
  }).catch(err => {
    console.warn('Playback initiation error:', err.message)
  })
}

function playTrackFromModal(track) {
  inspectedTrack.value = null
  playTrack(track)
}

function togglePlay() {
  if (!audioRef.value) return
  if (!audioRef.value.src && currentTrack.value) {
    playTrack(currentTrack.value)
    return
  }

  if (audioRef.value.paused) {
    audioRef.value.play()
  } else {
    audioRef.value.pause()
  }
}

function seekAudio(targetSeconds) {
  if (!audioRef.value) return
  audioRef.value.currentTime = targetSeconds
}

function skipAudio(seconds = 10) {
  if (!audioRef.value) return
  audioRef.value.currentTime = Math.min(audioRef.value.duration || Infinity, audioRef.value.currentTime + seconds)
}

function rewindAudio(seconds = 10) {
  if (!audioRef.value) return
  audioRef.value.currentTime = Math.max(0, audioRef.value.currentTime - seconds)
}

function playNextTrack() {
  if (!catalog.value.tracks.length) return
  const currentIdx = catalog.value.tracks.findIndex(t => t.id === currentTrack.value?.id)
  
  if (currentIdx >= 0 && currentIdx < catalog.value.tracks.length - 1) {
    playTrack(catalog.value.tracks[currentIdx + 1])
  } else if (repeatMode.value === 'all') {
    // Loop back to first file
    playTrack(catalog.value.tracks[0])
  }
}

function playPrevTrack() {
  if (!catalog.value.tracks.length) return
  const currentIdx = catalog.value.tracks.findIndex(t => t.id === currentTrack.value?.id)
  
  // If we've played >3s, restart current track first (standard media player behavior)
  if (currentTime.value > 3) {
    seekAudio(0)
    return
  }

  if (currentIdx > 0) {
    playTrack(catalog.value.tracks[currentIdx - 1])
  } else if (repeatMode.value === 'all') {
    // Wrap to last file
    playTrack(catalog.value.tracks[catalog.value.tracks.length - 1])
  }
}

// CONTINUOUS PLAYBACK HANDLER
function onTrackEnded() {
  if (repeatMode.value === 'one') {
    audioRef.value.currentTime = 0
    audioRef.value.play()
    return
  }

  if (isContinuousPlay.value) {
    playNextTrack()
  } else {
    isPlaying.value = false
  }
}

function onTimeUpdate() {
  if (!audioRef.value) return
  currentTime.value = audioRef.value.currentTime
}

function onDurationChange() {
  if (!audioRef.value) return
  duration.value = audioRef.value.duration || (currentTrack.value ? currentTrack.value.duration_s : 0)
}

function onProgress() {
  if (!audioRef.value || !audioRef.value.buffered.length) return
  buffered.value = audioRef.value.buffered.end(audioRef.value.buffered.length - 1)
}

function setSpeed(speed) {
  playbackSpeed.value = speed
  if (audioRef.value) {
    audioRef.value.playbackRate = speed
  }
}

function setVolume(val) {
  volume.value = val
  isMuted.value = val === 0
  if (audioRef.value) {
    audioRef.value.volume = val
  }
}

function toggleMute() {
  isMuted.value = !isMuted.value
  if (audioRef.value) {
    audioRef.value.muted = isMuted.value
  }
}

function inspectTrack(track) {
  inspectedTrack.value = track
}

function playContinuousTracks(tracks) {
  if (!audioRef.value || !tracks.length) return
  const ids = tracks.map(t => t.id).join(',')
  audioRef.value.src = `/api/audio/continuous/?track_ids=${encodeURIComponent(ids)}&gap_mode=skip`
  audioRef.value.playbackRate = playbackSpeed.value
  audioRef.value.load()
  audioRef.value.play().then(() => { isPlaying.value = true }).catch(() => {})
}

function handleBulkDownload({ mode, tracks, year }) {
  const p = new URLSearchParams({ mode })
  if (tracks && tracks.length) p.set('track_ids', tracks.map(t => t.id).join(','))
  else if (year && year !== 'ALL') p.set('year', year)
  window.location.href = `/api/audio/bulk_download/?${p.toString()}`
}

function openCloudForYear(yr) {
  cloudInitialYear.value = yr && yr !== 'ALL' ? String(yr) : '2026'
  showCloudModal.value = true
}

async function loadDemoAndSwitch(year = 2026) {
  await fetch('/api/audio/multidevice/demo_array/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ year })
  })
  await loadCatalog(true)
  activeTab.value = 'multidevice'
}

async function triggerBulkExtract() {
  bulkExtracting.value = true
  try {
    const res = await fetch('/api/audio/bulk_extract/', { method: 'POST' })
    const data = await res.json()
    alert(data.message || 'Bulk extraction complete!')
    loadCatalog(true)
  } catch (err) {
    alert('Extraction request error: ' + err.message)
  } finally {
    bulkExtracting.value = false
  }
}

// Keyboard shortcuts
function handleKeydown(e) {
  // Avoid capturing space when typing in an input
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return

  if (e.code === 'Space') {
    e.preventDefault()
    togglePlay()
  } else if (e.code === 'ArrowRight') {
    e.preventDefault()
    skipAudio(10)
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault()
    rewindAudio(10)
  } else if (e.code === 'KeyN') {
    e.preventDefault()
    playNextTrack()
  } else if (e.code === 'KeyP') {
    e.preventDefault()
    playPrevTrack()
  }
}

onMounted(() => {
  loadCatalog()
  window.addEventListener('keydown', handleKeydown)
})

onUnmounted(() => {
  window.removeEventListener('keydown', handleKeydown)
})
</script>

<style scoped>
.app-root {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.app-header {
  height: 64px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 32px;
  border-radius: 0;
  border-top: none;
  border-left: none;
  border-right: none;
  background: rgba(10, 15, 29, 0.85);
  backdrop-filter: blur(20px);
  position: sticky;
  top: 0;
  z-index: 500;
}

.header-left {
  display: flex;
  align-items: center;
  gap: 16px;
}

.header-logo {
  display: flex;
  align-items: center;
  gap: 12px;
  text-decoration: none;
  color: #fff;
}

.logo-mark {
  width: 38px;
  height: 38px;
  border-radius: var(--radius-md);
  background: linear-gradient(135deg, #ff3b53, #e11d48);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  box-shadow: 0 0 15px var(--rv-crimson-glow);
}

.logo-text {
  display: flex;
  flex-direction: column;
}

.logo-title {
  font-size: 1.05rem;
  font-weight: 800;
  letter-spacing: 0.5px;
}
.text-crimson {
  color: var(--rv-crimson);
}

.logo-subtitle {
  font-size: 0.68rem;
  color: var(--text-muted);
  letter-spacing: 0.3px;
}

.header-right {
  display: flex;
  align-items: center;
  gap: 12px;
}

.main-content {
  flex-grow: 1;
  max-width: 1440px;
  width: 100%;
  margin: 0 auto;
  padding: 24px 32px 100px;
}
.tab-bar {
  display: flex;
  gap: 10px;
  margin-bottom: 18px;
  flex-wrap: wrap;
}
.tab-btn {
  padding: 10px 18px;
  border-radius: 10px;
  border: 1px solid var(--border-color);
  background: rgba(15, 23, 42, 0.7);
  color: #cbd5e1;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn.active {
  background: var(--rv-crimson);
  border-color: var(--rv-crimson);
  color: #fff;
}
</style>
