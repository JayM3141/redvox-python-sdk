<template>
  <div class="player-bar-fixed glass-panel">
    <!-- Scrubber Progress Bar at top edge of player -->
    <div 
      class="scrubber-track" 
      @click="seekFromScrubber" 
      @mousemove="handleScrubberHover" 
      @mouseleave="hoverTime = null"
      ref="scrubberRef"
    >
      <div class="scrubber-buffered" :style="{ width: bufferedPercent + '%' }"></div>
      <div class="scrubber-progress" :style="{ width: progressPercent + '%' }">
        <div class="scrubber-thumb"></div>
      </div>
      <div 
        v-if="hoverTime !== null" 
        class="scrubber-tooltip font-mono" 
        :style="{ left: hoverX + 'px' }"
      >
        {{ hoverTimeFormatted }}
      </div>
    </div>

    <div class="player-inner">
      <!-- Left: Active Track Meta -->
      <div class="player-left">
        <div v-if="currentTrack" class="now-playing-info">
          <div class="np-title-row">
            <span class="badge-tag" :class="currentTrack.api_version === 'API 1000' ? 'badge-crimson' : 'badge-emerald'">
              {{ currentTrack.api_version }}
            </span>
            <span class="np-filename" :title="currentTrack.filename">{{ currentTrack.filename }}</span>
          </div>
          <div class="np-sub-row font-mono">
            <span class="np-station">St: {{ currentTrack.station_id }}</span>
            <span class="np-date">{{ currentTrack.formatted_date }}</span>
            <span class="np-rate">{{ currentTrack.sample_rate_hz }} Hz</span>
          </div>
        </div>
        <div v-else class="now-playing-idle">
          <span class="text-muted">No track selected &bull; Select a track to play</span>
        </div>
      </div>

      <!-- Center: Main Playback Controls -->
      <div class="player-center">
        <div class="controls-row">
          <!-- Continuous Play Toggle -->
          <button 
            @click="toggleContinuousPlay" 
            :class="{ active: isContinuousPlay }" 
            class="btn-icon btn-mode-toggle"
            :title="'Continuous Play: ' + (isContinuousPlay ? 'ON (Auto-advances to next file)' : 'OFF')"
          >
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M5 12h14"></path>
              <path d="m12 5 7 7-7 7"></path>
            </svg>
            <span class="btn-tiny-label">AUTO</span>
          </button>

          <!-- Repeat Mode -->
          <button 
            @click="cycleRepeatMode" 
            :class="{ active: repeatMode !== 'off' }" 
            class="btn-icon btn-mode-toggle"
            :title="'Repeat Mode: ' + repeatMode.toUpperCase()"
          >
            <svg v-if="repeatMode === 'one'" xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="17 1 21 5 17 9"></polyline>
              <path d="M3 11V9a4 4 0 0 1 4-4h14"></path>
              <polyline points="7 23 3 19 7 15"></polyline>
              <path d="M21 13v2a4 4 0 0 1-4 4H3"></path>
              <text x="10" y="15" font-size="8" font-family="sans-serif" font-weight="bold" fill="currentColor">1</text>
            </svg>
            <svg v-else xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="17 1 21 5 17 9"></polyline>
              <path d="M3 11V9a4 4 0 0 1 4-4h14"></path>
              <polyline points="7 23 3 19 7 15"></polyline>
              <path d="M21 13v2a4 4 0 0 1-4 4H3"></path>
            </svg>
            <span class="btn-tiny-label">{{ repeatMode === 'one' ? '1' : (repeatMode === 'all' ? 'ALL' : 'OFF') }}</span>
          </button>

          <!-- Last Track / Previous File -->
          <button @click="$emit('prev-track')" class="btn-icon" title="Last Track / File">
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="19 20 9 12 19 4 19 20"></polygon>
              <line x1="5" y1="19" x2="5" y2="5"></line>
            </svg>
          </button>

          <!-- Rewind 10 Seconds -->
          <button @click="$emit('rewind', 10)" class="btn-icon" title="Rewind 10s">
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path>
              <path d="M3 3v5h5"></path>
              <text x="9" y="15" font-size="7" font-weight="bold" fill="currentColor">10</text>
            </svg>
          </button>

          <!-- Main Play / Pause Button -->
          <button 
            @click="$emit('toggle-play')" 
            class="btn-icon btn-main-play" 
            :title="isPlaying ? 'Pause (Spacebar)' : 'Play (Spacebar)'"
          >
            <svg v-if="isPlaying" xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
              <rect x="6" y="4" width="4" height="16"></rect>
              <rect x="14" y="4" width="4" height="16"></rect>
            </svg>
            <svg v-else xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
              <polygon points="5 3 19 12 5 21 5 3"></polygon>
            </svg>
          </button>

          <!-- Skip Forward 10 Seconds -->
          <button @click="$emit('skip', 10)" class="btn-icon" title="Skip 10s">
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 12a9 9 0 1 1-9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path>
              <path d="M21 3v5h-5"></path>
              <text x="9" y="15" font-size="7" font-weight="bold" fill="currentColor">10</text>
            </svg>
          </button>

          <!-- Next Track / Next File -->
          <button @click="$emit('next-track')" class="btn-icon" title="Next Track / File">
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="5 4 15 12 5 20 5 4"></polygon>
              <line x1="19" y1="5" x2="19" y2="19"></line>
            </svg>
          </button>

          <!-- Speed Adjustment Dropdown -->
          <div class="speed-selector-wrap">
            <button @click="isSpeedMenuOpen = !isSpeedMenuOpen" class="btn-speed font-mono">
              {{ playbackSpeed }}x
            </button>
            <div v-if="isSpeedMenuOpen" class="speed-dropdown glass-panel">
              <button 
                v-for="s in speeds" 
                :key="s" 
                @click="selectSpeed(s)" 
                :class="{ active: playbackSpeed === s }"
                class="speed-option font-mono"
              >
                {{ s }}x
              </button>
            </div>
          </div>
        </div>

        <!-- Time Display -->
        <div class="time-display-row font-mono">
          <span class="curr-time">{{ formatTime(currentTime) }}</span>
          <span class="time-sep">/</span>
          <span class="total-time">{{ formatTime(duration) }}</span>
        </div>
      </div>

      <!-- Right: Volume & Status -->
      <div class="player-right">
        <div class="volume-control">
          <button @click="toggleMute" class="btn-icon btn-vol" :title="isMuted ? 'Unmute' : 'Mute'">
            <svg v-if="isMuted || volume === 0" xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <line x1="1" y1="1" x2="23" y2="23"></line>
              <path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6"></path>
              <path d="M17 16.95A7 7 0 0 1 5 12v-2m14 0a7 7 0 0 1-.11 1.23"></path>
              <line x1="12" y1="19" x2="12" y2="23"></line>
              <line x1="8" y1="23" x2="16" y2="23"></line>
            </svg>
            <svg v-else xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path>
            </svg>
          </button>
          <input 
            type="range" 
            min="0" 
            max="1" 
            step="0.01" 
            v-model="volumeModel" 
            class="vol-slider" 
            title="Volume"
          />
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'

const props = defineProps({
  currentTrack: { type: Object, default: null },
  isPlaying: { type: Boolean, default: false },
  currentTime: { type: Number, default: 0 },
  duration: { type: Number, default: 0 },
  buffered: { type: Number, default: 0 },
  playbackSpeed: { type: Number, default: 1.0 },
  isContinuousPlay: { type: Boolean, default: true },
  repeatMode: { type: String, default: 'off' }, // 'off', 'one', 'all'
  volume: { type: Number, default: 1.0 },
  isMuted: { type: Boolean, default: false }
})

const emit = defineEmits([
  'toggle-play',
  'seek',
  'skip',
  'rewind',
  'next-track',
  'prev-track',
  'update:speed',
  'update:continuous',
  'update:repeat',
  'update:volume',
  'toggle-mute'
])

const scrubberRef = ref(null)
const isSpeedMenuOpen = ref(false)
const hoverTime = ref(null)
const hoverX = ref(0)
const speeds = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

const progressPercent = computed(() => {
  if (!props.duration || props.duration === 0) return 0
  return Math.min(100, Math.max(0, (props.currentTime / props.duration) * 100))
})

const bufferedPercent = computed(() => {
  if (!props.duration || props.duration === 0) return 0
  return Math.min(100, Math.max(0, (props.buffered / props.duration) * 100))
})

const volumeModel = computed({
  get: () => (props.isMuted ? 0 : props.volume),
  set: (val) => emit('update:volume', parseFloat(val))
})

function formatTime(seconds) {
  if (isNaN(seconds) || seconds < 0) return '00:00'
  const s = Math.floor(seconds)
  const m = Math.floor(s / 60)
  const rem = s % 60
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
}

const hoverTimeFormatted = computed(() => {
  return formatTime(hoverTime.value)
})

function handleScrubberHover(e) {
  const rect = scrubberRef.value.getBoundingClientRect()
  const pos = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
  hoverTime.value = pos * (props.duration || 0)
  hoverX.value = e.clientX - rect.left
}

function seekFromScrubber(e) {
  const rect = scrubberRef.value.getBoundingClientRect()
  const pos = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
  const target = pos * (props.duration || 0)
  emit('seek', target)
}

function selectSpeed(s) {
  emit('update:speed', s)
  isSpeedMenuOpen.value = false
}

function toggleContinuousPlay() {
  emit('update:continuous', !props.isContinuousPlay)
}

function cycleRepeatMode() {
  const modes = ['off', 'one', 'all']
  const nextIdx = (modes.indexOf(props.repeatMode) + 1) % modes.length
  emit('update:repeat', modes[nextIdx])
}

function toggleMute() {
  emit('toggle-mute')
}
</script>

<style scoped>
.player-bar-fixed {
  position: fixed;
  bottom: 0;
  left: 0;
  right: 0;
  height: 82px;
  z-index: 1000;
  border-radius: 0;
  border-left: none;
  border-right: none;
  border-bottom: none;
  background: rgba(10, 15, 29, 0.92);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  box-shadow: 0 -4px 30px rgba(0, 0, 0, 0.6);
}

/* Scrubber */
.scrubber-track {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 6px;
  background: rgba(255, 255, 255, 0.1);
  cursor: pointer;
  transition: height 0.15s ease;
}
.scrubber-track:hover {
  height: 9px;
}

.scrubber-buffered {
  position: absolute;
  top: 0;
  left: 0;
  bottom: 0;
  background: rgba(255, 255, 255, 0.2);
  pointer-events: none;
}

.scrubber-progress {
  position: absolute;
  top: 0;
  left: 0;
  bottom: 0;
  background: linear-gradient(90deg, #ff3b53, #00f2fe);
  box-shadow: 0 0 10px rgba(0, 242, 254, 0.5);
  pointer-events: none;
}

.scrubber-thumb {
  position: absolute;
  right: -5px;
  top: 50%;
  transform: translateY(-50%);
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: #fff;
  box-shadow: 0 0 6px rgba(0, 0, 0, 0.8);
  opacity: 0;
  transition: opacity 0.15s;
}
.scrubber-track:hover .scrubber-thumb {
  opacity: 1;
}

.scrubber-tooltip {
  position: absolute;
  bottom: 12px;
  transform: translateX(-50%);
  background: #0f172a;
  border: 1px solid var(--border-color);
  color: #fff;
  padding: 2px 6px;
  border-radius: var(--radius-sm);
  font-size: 0.72rem;
  pointer-events: none;
  white-space: nowrap;
}

/* Player Inner Layout */
.player-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 100%;
  padding: 8px 24px 0;
}

/* Left: Now Playing */
.player-left {
  width: 280px;
  min-width: 200px;
}
.now-playing-info {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.np-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.np-filename {
  font-size: 0.85rem;
  font-weight: 600;
  color: #fff;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 190px;
}
.np-sub-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  color: var(--text-muted);
}
.np-station {
  color: var(--rv-cyan);
}

/* Center Controls */
.player-center {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
}

.controls-row {
  display: flex;
  align-items: center;
  gap: 12px;
}

.btn-main-play {
  width: 44px;
  height: 44px;
  background: linear-gradient(135deg, #ff3b53, #e11d48);
  border-color: #ff3b53;
  color: #fff;
  box-shadow: 0 0 15px var(--rv-crimson-glow);
}
.btn-main-play:hover {
  transform: scale(1.08);
  box-shadow: 0 0 20px rgba(255, 59, 83, 0.7);
}

.btn-mode-toggle {
  position: relative;
  flex-direction: column;
  font-size: 0.6rem;
}
.btn-tiny-label {
  font-size: 0.58rem;
  font-weight: 700;
  margin-top: -2px;
}

.btn-speed {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid var(--border-color);
  color: var(--text-secondary);
  border-radius: var(--radius-sm);
  padding: 4px 8px;
  font-size: 0.75rem;
  font-weight: 600;
  cursor: pointer;
  transition: var(--transition);
}
.btn-speed:hover {
  background: rgba(255, 255, 255, 0.16);
  color: #fff;
}

.speed-selector-wrap {
  position: relative;
}
.speed-dropdown {
  position: absolute;
  bottom: calc(100% + 10px);
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 4px;
  width: 70px;
  z-index: 1100;
}
.speed-option {
  background: transparent;
  border: none;
  color: var(--text-secondary);
  font-size: 0.75rem;
  padding: 4px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  transition: var(--transition);
}
.speed-option:hover, .speed-option.active {
  background: var(--rv-crimson);
  color: #fff;
}

.time-display-row {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.75rem;
}
.curr-time {
  color: #fff;
  font-weight: 600;
}
.time-sep {
  color: var(--text-muted);
}
.total-time {
  color: var(--text-muted);
}

/* Right Controls */
.player-right {
  width: 280px;
  min-width: 200px;
  display: flex;
  justify-content: flex-end;
}
.volume-control {
  display: flex;
  align-items: center;
  gap: 10px;
}
.btn-vol {
  width: 32px;
  height: 32px;
}
.vol-slider {
  width: 90px;
  accent-color: var(--rv-cyan);
  cursor: pointer;
}
</style>
