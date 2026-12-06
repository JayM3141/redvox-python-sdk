<template>
  <div class="glass-panel visualizer-container">
    <div class="visualizer-header">
      <div class="vis-title-wrap">
        <span class="live-dot" :class="{ 'live-pulse': isPlaying }"></span>
        <h3 class="vis-title">Real-Time Infrasonic &amp; Acoustic Spectrum</h3>
      </div>
      <div class="vis-controls">
        <button 
          @click="mode = 'bars'" 
          :class="{ active: mode === 'bars' }" 
          class="btn-vis-mode"
          title="Frequency Spectrum Bars"
        >
          Spectrum
        </button>
        <button 
          @click="mode = 'wave'" 
          :class="{ active: mode === 'wave' }" 
          class="btn-vis-mode"
          title="Oscilloscope Waveform"
        >
          Oscilloscope
        </button>
        <button 
          @click="mode = 'split'" 
          :class="{ active: mode === 'split' }" 
          class="btn-vis-mode"
          title="Dual Mode"
        >
          Dual Display
        </button>
      </div>
    </div>

    <!-- Canvas -->
    <div class="canvas-wrapper">
      <canvas ref="canvasRef" class="visualizer-canvas"></canvas>
      <div v-if="!currentTrack" class="canvas-overlay">
        <span>Select an acoustic track to begin real-time spectral visualization</span>
      </div>
      <div v-else-if="!isPlaying" class="canvas-overlay paused-overlay">
        <span>Acoustic stream paused &bull; Ready to play</span>
      </div>
    </div>

    <!-- Active Track Meta Banner -->
    <div v-if="currentTrack" class="track-meta-bar">
      <div class="tmb-left">
        <span class="badge-tag badge-crimson">{{ currentTrack.api_version }}</span>
        <span class="tmb-name">{{ currentTrack.filename }}</span>
        <span class="tmb-station font-mono">Station: {{ currentTrack.station_id }}</span>
      </div>
      <div class="tmb-right font-mono">
        <span>Sample Rate: <strong>{{ currentTrack.sample_rate_hz }} Hz</strong></span>
        <span>Duration: <strong>{{ currentTrack.duration_formatted }}</strong></span>
        <span>Samples: <strong>{{ currentTrack.num_samples.toLocaleString() }}</strong></span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, watch } from 'vue'

const props = defineProps({
  audioElement: { type: Object, default: null },
  isPlaying: { type: Boolean, default: false },
  currentTrack: { type: Object, default: null }
})

const canvasRef = ref(null)
const mode = ref('split') // 'bars', 'wave', 'split'

let audioCtx = null
let analyser = null
let sourceNode = null
let animationId = null
let isAudioConnected = false

function initAudioContext() {
  if (!props.audioElement || isAudioConnected) return

  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext
    if (!AudioContext) return

    audioCtx = new AudioContext()
    analyser = audioCtx.createAnalyser()
    analyser.fftSize = 256
    analyser.smoothingTimeConstant = 0.8

    sourceNode = audioCtx.createMediaElementSource(props.audioElement)
    sourceNode.connect(analyser)
    analyser.connect(audioCtx.destination)
    isAudioConnected = true
  } catch (err) {
    // MediaElementSource might throw if already connected or restricted
    console.debug('WebAudio API fallback enabled:', err.message)
  }
}

function startRenderLoop() {
  if (animationId) cancelAnimationFrame(animationId)

  const canvas = canvasRef.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect()
    if (canvas.width !== rect.width * window.devicePixelRatio || canvas.height !== rect.height * window.devicePixelRatio) {
      canvas.width = rect.width * window.devicePixelRatio
      canvas.height = rect.height * window.devicePixelRatio
    }
  }

  let phase = 0

  function draw() {
    animationId = requestAnimationFrame(draw)
    resizeCanvas()
    const width = canvas.width
    const height = canvas.height

    ctx.clearRect(0, 0, width, height)

    // Background gradient grid
    ctx.fillStyle = 'rgba(7, 10, 18, 0.95)'
    ctx.fillRect(0, 0, width, height)

    // Draw grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)'
    ctx.lineWidth = 1
    const gridRows = 4
    for (let r = 1; r < gridRows; r++) {
      const y = (height / gridRows) * r
      ctx.beginPath()
      ctx.moveTo(0, y)
      ctx.lineTo(width, y)
      ctx.stroke()
    }

    let bufferLength = 64
    let dataArray = new Uint8Array(bufferLength)

    if (analyser && props.isPlaying) {
      analyser.getByteFrequencyData(dataArray)
    } else if (props.isPlaying) {
      // Synthetic reactive spectrum fallback
      phase += 0.05
      for (let i = 0; i < bufferLength; i++) {
        const v = Math.sin(phase + i * 0.2) * 40 + Math.cos(phase * 1.5 + i * 0.4) * 35 + 80
        dataArray[i] = Math.max(10, Math.min(250, v))
      }
    } else {
      // Idle wave
      phase += 0.02
      for (let i = 0; i < bufferLength; i++) {
        dataArray[i] = Math.sin(phase + i * 0.15) * 12 + 18
      }
    }

    // DRAW BARS
    if (mode.value === 'bars' || mode.value === 'split') {
      const barHeightFactor = mode.value === 'split' ? 0.65 : 0.85
      const barWidth = (width / bufferLength) * 0.85
      const gap = (width / bufferLength) * 0.15

      for (let i = 0; i < bufferLength; i++) {
        const barHeight = (dataArray[i] / 255) * height * barHeightFactor
        const x = i * (barWidth + gap)
        const y = height - barHeight

        // Gradient from Neon Cyan at bottom to Crimson/Amber at peak
        const barGrad = ctx.createLinearGradient(0, height, 0, y)
        barGrad.addColorStop(0, '#00f2fe')
        barGrad.addColorStop(0.5, '#6366f1')
        barGrad.addColorStop(1, '#ff3b53')

        ctx.fillStyle = barGrad
        ctx.shadowColor = '#00f2fe'
        ctx.shadowBlur = props.isPlaying ? 8 : 2
        ctx.fillRect(x, y, barWidth, barHeight)
        ctx.shadowBlur = 0
      }
    }

    // DRAW WAVEFORM (Oscilloscope)
    if (mode.value === 'wave' || mode.value === 'split') {
      ctx.beginPath()
      ctx.lineWidth = 2.5
      ctx.strokeStyle = '#00f2fe'
      ctx.shadowColor = 'rgba(0, 242, 254, 0.8)'
      ctx.shadowBlur = 10

      const sliceWidth = width / bufferLength
      let x = 0

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 255.0
        const centerY = mode.value === 'split' ? height * 0.35 : height * 0.5
        const y = centerY + (v - 0.5) * (height * 0.4)

        if (i === 0) {
          ctx.moveTo(x, y)
        } else {
          ctx.lineTo(x, y)
        }
        x += sliceWidth
      }

      ctx.stroke()
      ctx.shadowBlur = 0
    }
  }

  draw()
}

watch(() => props.isPlaying, (playing) => {
  if (playing && audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume()
  }
  if (playing && !isAudioConnected) {
    initAudioContext()
  }
})

watch(() => props.audioElement, (el) => {
  if (el) initAudioContext()
})

onMounted(() => {
  startRenderLoop()
  if (props.audioElement) initAudioContext()
})

onUnmounted(() => {
  if (animationId) cancelAnimationFrame(animationId)
  if (audioCtx) {
    audioCtx.close().catch(() => {})
  }
})
</script>

<style scoped>
.visualizer-container {
  padding: 18px 24px;
  margin-bottom: 24px;
}

.visualizer-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 14px;
}

.vis-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
}

.live-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--text-muted);
}
.live-pulse {
  background: var(--rv-crimson);
  box-shadow: 0 0 12px var(--rv-crimson);
  animation: pulseGlow 1.5s infinite;
}

.vis-title {
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--text-primary);
  letter-spacing: 0.4px;
}

.vis-controls {
  display: flex;
  gap: 6px;
  background: rgba(0, 0, 0, 0.3);
  padding: 3px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-color);
}

.btn-vis-mode {
  background: transparent;
  border: none;
  color: var(--text-secondary);
  font-size: 0.75rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  transition: var(--transition);
}
.btn-vis-mode.active {
  background: var(--rv-crimson);
  color: #fff;
  box-shadow: 0 2px 8px var(--rv-crimson-glow);
}

.canvas-wrapper {
  position: relative;
  width: 100%;
  height: 170px;
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.05);
}

.visualizer-canvas {
  width: 100%;
  height: 100%;
  display: block;
}

.canvas-overlay {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(7, 10, 18, 0.65);
  backdrop-filter: blur(2px);
  color: var(--text-muted);
  font-size: 0.85rem;
  font-weight: 500;
}

.paused-overlay {
  background: rgba(7, 10, 18, 0.45);
  color: var(--text-secondary);
}

.track-meta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border-color);
  font-size: 0.8rem;
}

.tmb-left {
  display: flex;
  align-items: center;
  gap: 10px;
}

.tmb-name {
  font-weight: 600;
  color: #fff;
}

.tmb-station {
  color: var(--rv-cyan);
}

.tmb-right {
  display: flex;
  align-items: center;
  gap: 16px;
  color: var(--text-secondary);
  font-size: 0.76rem;
}
.tmb-right strong {
  color: var(--text-primary);
}
</style>
