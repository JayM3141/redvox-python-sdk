<template>
  <div class="modal-backdrop" @click.self="$emit('close')">
    <div class="glass-panel modal-card">
      <div class="modal-header">
        <div class="mh-title-wrap">
          <h3 class="modal-title">RedVox Cloud Server Audio Sync (2015–2026+)</h3>
        </div>
        <button @click="$emit('close')" class="btn-close-modal">&times;</button>
      </div>

      <div class="modal-body">
        <div v-if="cloudStatus.status" class="status-box" :class="cloudStatus.status === 'connected' || cloudStatus.status === 'synced' ? 'status-ok' : 'status-warn'">
          <div class="sb-indicator"></div>
          <div class="sb-text">
            <strong>Status: {{ cloudStatus.status.toUpperCase() }}</strong>
            <p>{{ cloudStatus.message || 'Connected to RedVox Cloud API.' }}</p>
          </div>
        </div>

        <div class="form-section">
          <h4 class="form-title">Server Credentials &amp; Multi-Station Sync Range</h4>
          <div class="form-grid">
            <div class="form-group">
              <label>Email / Username</label>
              <input v-model="form.username" type="text" class="input-text" placeholder="you@email.com" />
            </div>
            <div class="form-group">
              <label>Password</label>
              <input v-model="form.password" type="password" class="input-text" placeholder="Password" />
            </div>
            <div class="form-group">
              <label>Host</label>
              <input v-model="form.host" type="text" class="input-text" placeholder="redvox.io" />
            </div>
            <div class="form-group">
              <label>Port</label>
              <input v-model="form.port" type="number" class="input-text" placeholder="8080" />
            </div>
            <div class="form-group full-width">
              <label>Auth Token / Bearer Key (Optional)</label>
              <input v-model="form.auth_token" type="password" class="input-text font-mono" placeholder="Paste RedVox Auth Token..." />
            </div>
            <div class="form-group">
              <label>Station IDs (comma-separated, 1 or multiple phones)</label>
              <input v-model="form.station_ids" type="text" class="input-text font-mono" placeholder="e.g. 1637681016, 1637681017" />
            </div>
            <div class="form-group">
              <label>Year (All Years incl. 2026+)</label>
              <select v-model="form.year" class="input-text font-mono">
                <option value="">Custom Start / End</option>
                <option v-for="yr in yearsDesc" :key="yr" :value="String(yr)">{{ yr }}</option>
              </select>
            </div>
            <div class="form-group">
              <label>Start UTC (optional)</label>
              <input v-model="form.start" type="datetime-local" class="input-text" />
            </div>
            <div class="form-group">
              <label>End UTC (optional)</label>
              <input v-model="form.end" type="datetime-local" class="input-text" />
            </div>
          </div>

          <div class="btn-row">
            <button @click="testConnection" :disabled="loading" class="btn-rv btn-rv-secondary">
              {{ loading ? 'Querying...' : 'Query Remote Sessions' }}
            </button>
            <button @click="syncAudio" :disabled="syncing" class="btn-rv btn-rv-primary">
              {{ syncing ? 'Downloading...' : 'Sync & Download to Player' }}
            </button>
          </div>
        </div>

        <div v-if="cloudStatus.sessions && cloudStatus.sessions.length" class="remote-sessions-box">
          <div class="rsb-header">
            <h4>Remote Recording Sessions ({{ cloudStatus.sessions.length }})</h4>
            <span class="badge-tag badge-cyan">{{ cloudStatus.total_remote_packets }} Packets</span>
          </div>
          <div class="rsb-list">
            <div v-for="s in cloudStatus.sessions" :key="s.session_key || s.id" class="rsb-item">
              <div class="rsb-top">
                <span class="rsb-id font-mono">Station {{ s.id }} ({{ s.device }})</span>
                <span class="badge-tag badge-muted">{{ s.n_pkts }} packets</span>
              </div>
              <div class="rsb-bottom font-mono">
                <span>{{ s.start_dt || 'N/A' }} &rarr; {{ s.end_dt || 'N/A' }}</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <button @click="$emit('close')" class="btn-rv btn-rv-secondary">Close</button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'

const props = defineProps({
  selectableYears: { type: Array, default: () => [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027] },
  initialYear: { type: String, default: '2026' }
})

const emit = defineEmits(['close', 'synced'])

const loading = ref(false)
const syncing = ref(false)
const cloudStatus = ref({})
const form = ref({
  host: 'redvox.io',
  port: 8080,
  protocol: 'https',
  username: '',
  password: '',
  auth_token: '',
  station_ids: '',
  year: props.initialYear && props.initialYear !== 'ALL' ? props.initialYear : '2026',
  start: '',
  end: ''
})

const yearsDesc = computed(() => [...props.selectableYears].sort((a, b) => b - a))

async function testConnection() {
  loading.value = true
  try {
    const res = await fetch('/api/audio/cloud/catalog/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form.value)
    })
    cloudStatus.value = await res.json()
  } catch (err) {
    cloudStatus.value = { status: 'error', message: 'Network error: ' + err.message }
  } finally {
    loading.value = false
  }
}

async function syncAudio() {
  syncing.value = true
  try {
    const res = await fetch('/api/audio/cloud/sync/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form.value)
    })
    const data = await res.json()
    if (data.success) {
      cloudStatus.value = {
        status: 'synced',
        message: `Synced ${data.downloaded_files} new + ${data.skipped_existing} cached packets across [${data.station_ids.join(', ')}].`
      }
      emit('synced')
    } else {
      cloudStatus.value = { status: 'error', message: data.error || 'Sync failed' }
    }
  } catch (err) {
    cloudStatus.value = { status: 'error', message: err.message }
  } finally {
    syncing.value = false
  }
}
</script>

<style scoped>
.modal-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.75); backdrop-filter: blur(8px); z-index: 2000; display: flex; align-items: center; justify-content: center; padding: 20px; }
.modal-card { width: 100%; max-width: 680px; background: #0f172a; border: 1px solid rgba(255,255,255,0.15); border-radius: 12px; overflow: hidden; }
.modal-header { display: flex; align-items: center; justify-content: space-between; padding: 16px 22px; border-bottom: 1px solid var(--border-color); }
.modal-title { font-size: 1rem; font-weight: 700; color: #fff; margin: 0; }
.btn-close-modal { background: transparent; border: none; color: var(--text-muted); font-size: 1.5rem; cursor: pointer; }
.modal-body { padding: 18px 22px; max-height: 75vh; overflow-y: auto; }
.status-box { display: flex; gap: 12px; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; }
.status-ok { background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.3); color: #34d399; }
.status-warn { background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.3); color: #fbbf24; }
.sb-indicator { width: 10px; height: 10px; border-radius: 50%; background: currentColor; margin-top: 4px; }
.sb-text strong { font-size: 0.8rem; display: block; }
.sb-text p { font-size: 0.74rem; margin: 2px 0 0; }
.form-section { background: rgba(255,255,255,0.02); border: 1px solid var(--border-color); border-radius: 8px; padding: 14px; margin-bottom: 16px; }
.form-title { font-size: 0.85rem; color: #fff; margin: 0 0 12px; }
.form-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 12px; }
.full-width { grid-column: span 2; }
.form-group label { font-size: 0.72rem; color: var(--text-muted); display: block; margin-bottom: 4px; font-weight: 600; }
.input-text { width: 100%; padding: 7px 10px; background: rgba(0,0,0,0.45); border: 1px solid var(--border-color); border-radius: 6px; color: #fff; font-size: 0.8rem; }
.btn-row { display: flex; justify-content: flex-end; gap: 10px; }
.remote-sessions-box { border-top: 1px solid var(--border-color); padding-top: 12px; }
.rsb-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.rsb-list { display: flex; flex-direction: column; gap: 8px; max-height: 180px; overflow-y: auto; }
.rsb-item { background: rgba(255,255,255,0.03); border: 1px solid var(--border-color); border-radius: 6px; padding: 8px 10px; }
.rsb-top { display: flex; justify-content: space-between; margin-bottom: 4px; }
.rsb-id { font-weight: 600; color: var(--rv-cyan); font-size: 0.78rem; }
.rsb-bottom { font-size: 0.7rem; color: var(--text-muted); }
.modal-footer { display: flex; justify-content: flex-end; padding: 14px 22px; border-top: 1px solid var(--border-color); background: rgba(0,0,0,0.2); }
</style>
