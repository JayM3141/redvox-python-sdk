<template>
  <div class="kpi-banner-grid">
    <!-- Total Files Accessible -->
    <div class="glass-panel kpi-card">
      <div class="kpi-icon-wrap kpi-crimson">
        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
          <polyline points="14 2 14 8 20 8"></polyline>
          <line x1="16" y1="13" x2="8" y2="13"></line>
          <line x1="16" y1="17" x2="8" y2="17"></line>
          <polyline points="10 9 9 9 8 9"></polyline>
        </svg>
      </div>
      <div class="kpi-content">
        <span class="kpi-label">API Accessible Files</span>
        <div class="kpi-val-row">
          <span class="kpi-value">{{ totalFiles }}</span>
          <span class="badge-tag badge-crimson">API 900 &amp; 1000</span>
        </div>
        <span class="kpi-subtext">Indexed &amp; streaming ready</span>
      </div>
    </div>

    <!-- Total Time / Duration -->
    <div class="glass-panel kpi-card">
      <div class="kpi-icon-wrap kpi-cyan">
        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"></circle>
          <polyline points="12 6 12 12 16 14"></polyline>
        </svg>
      </div>
      <div class="kpi-content">
        <span class="kpi-label">Total Audio Duration</span>
        <div class="kpi-val-row">
          <span class="kpi-value font-mono text-cyan">{{ totalDuration }}</span>
          <span class="badge-tag badge-cyan">{{ totalDurationSeconds }}s Total</span>
        </div>
        <span class="kpi-subtext">Cumulative recorded playtime</span>
      </div>
    </div>

    <!-- Active Stations Monitored -->
    <div class="glass-panel kpi-card">
      <div class="kpi-icon-wrap kpi-indigo">
        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"></path>
          <path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"></path>
          <circle cx="12" cy="12" r="2"></circle>
          <path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"></path>
          <path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"></path>
        </svg>
      </div>
      <div class="kpi-content">
        <span class="kpi-label">RedVox Stations</span>
        <div class="kpi-val-row">
          <span class="kpi-value">{{ totalStations }}</span>
          <span class="badge-tag badge-emerald">Active Sensors</span>
        </div>
        <span class="kpi-subtext">{{ stationsList.join(', ') || 'Discovering stations...' }}</span>
      </div>
    </div>

    <!-- Playback Stream Engine -->
    <div class="glass-panel kpi-card">
      <div class="kpi-icon-wrap kpi-emerald">
        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
          <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path>
        </svg>
      </div>
      <div class="kpi-content">
        <span class="kpi-label">Streaming Engine</span>
        <div class="kpi-val-row">
          <span class="status-indicator" :class="{ 'status-active': isPlaying }"></span>
          <span class="kpi-status-text">{{ isPlaying ? 'STREAMING AUDIO' : 'IDLE / READY' }}</span>
        </div>
        <div class="kpi-actions">
          <button @click="$emit('refresh')" class="btn-refresh" title="Re-scan and refresh catalog">
            <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="23 4 23 10 17 10"></polyline>
              <polyline points="1 20 1 14 7 14"></polyline>
              <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path>
            </svg>
            Sync
          </button>
          <button @click="$emit('toggle-cloud')" class="btn-cloud-toggle">
            Cloud API
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
defineProps({
  totalFiles: { type: Number, default: 0 },
  totalDuration: { type: String, default: '00:00' },
  totalDurationSeconds: { type: Number, default: 0 },
  totalStations: { type: Number, default: 0 },
  stationsList: { type: Array, default: () => [] },
  isPlaying: { type: Boolean, default: false }
})

defineEmits(['refresh', 'toggle-cloud'])
</script>

<style scoped>
.kpi-banner-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}

.kpi-card {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 16px 20px;
}

.kpi-icon-wrap {
  width: 48px;
  height: 48px;
  border-radius: var(--radius-md);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.kpi-crimson { background: rgba(255, 59, 83, 0.15); color: #ff3b53; border: 1px solid rgba(255, 59, 83, 0.3); }
.kpi-cyan { background: rgba(0, 242, 254, 0.15); color: #00f2fe; border: 1px solid rgba(0, 242, 254, 0.3); }
.kpi-indigo { background: rgba(99, 102, 241, 0.15); color: #818cf8; border: 1px solid rgba(99, 102, 241, 0.3); }
.kpi-emerald { background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }

.kpi-content {
  flex-grow: 1;
  min-width: 0;
}

.kpi-label {
  font-size: 0.76rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  font-weight: 600;
  display: block;
}

.kpi-val-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 4px 0;
}

.kpi-value {
  font-size: 1.45rem;
  font-weight: 700;
  color: #fff;
  line-height: 1.1;
}

.text-cyan {
  color: var(--rv-cyan);
}

.kpi-subtext {
  font-size: 0.75rem;
  color: var(--text-secondary);
  display: block;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.status-indicator {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--text-muted);
  display: inline-block;
  transition: var(--transition);
}
.status-indicator.status-active {
  background: var(--rv-cyan);
  box-shadow: 0 0 10px var(--rv-cyan-glow);
  animation: pulseGlow 1.5s infinite;
}

.kpi-status-text {
  font-size: 0.85rem;
  font-weight: 700;
  letter-spacing: 0.5px;
  color: var(--text-primary);
}

.kpi-actions {
  display: flex;
  gap: 8px;
  margin-top: 6px;
}

.btn-refresh, .btn-cloud-toggle {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid var(--border-color);
  color: var(--text-secondary);
  border-radius: var(--radius-sm);
  padding: 3px 8px;
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  transition: var(--transition);
}
.btn-refresh:hover, .btn-cloud-toggle:hover {
  background: rgba(255, 255, 255, 0.16);
  color: #fff;
}
</style>
