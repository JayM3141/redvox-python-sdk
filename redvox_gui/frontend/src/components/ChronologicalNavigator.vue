<template>
  <div class="glass-panel nav-panel">
    <!-- Header with View Mode Switcher -->
    <div class="nav-header">
      <div class="nav-title-group">
        <h3 class="nav-title">Chronological Archive &amp; Explorer</h3>
        <span class="badge-tag badge-muted">{{ filteredTracks.length }} Files Found</span>
      </div>

      <div class="view-switch">
        <button 
          @click="viewMode = 'tree'" 
          :class="{ active: viewMode === 'tree' }"
          class="btn-switch"
          title="Hierarchical Year/Month/Day Tree"
        >
          <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="8" y1="6" x2="21" y2="6"></line>
            <line x1="8" y1="12" x2="21" y2="12"></line>
            <line x1="8" y1="18" x2="21" y2="18"></line>
            <line x1="3" y1="6" x2="3.01" y2="6"></line>
            <line x1="3" y1="12" x2="3.01" y2="12"></line>
            <line x1="3" y1="18" x2="3.01" y2="18"></line>
          </svg>
          Timeline Tree
        </button>
        <button 
          @click="viewMode = 'playlist'" 
          :class="{ active: viewMode === 'playlist' }"
          class="btn-switch"
          title="Continuous Flat Playlist Queue"
        >
          <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="5 3 19 12 5 21 5 3"></polygon>
          </svg>
          Playlist Queue
        </button>
      </div>
    </div>

    <!-- All-Years Selector (2015 .. 2026+) & Bulk Actions -->
    <div class="year-strip">
      <div class="year-strip-head">
        <span class="year-strip-label font-mono">SELECT YEAR (ALL YEARS INCL. 2026+)</span>
        <div class="bulk-actions">
          <button @click="$emit('play-continuous', filteredTracks)" :disabled="!filteredTracks.length" class="pill-btn active">
            &#9654; Play Stitched Continuous
          </button>
          <button @click="$emit('bulk-download', { mode: 'zip_wav', tracks: filteredTracks, year: selectedYear })" :disabled="!filteredTracks.length" class="pill-btn">
            &#128230; Bulk ZIP (WAVs)
          </button>
          <button @click="$emit('bulk-download', { mode: 'concat_wav', tracks: filteredTracks, year: selectedYear })" :disabled="!filteredTracks.length" class="pill-btn">
            &#127925; Continuous WAV
          </button>
        </div>
      </div>
      <div class="year-pills">
        <button @click="selectedYear = 'ALL'" :class="{ active: selectedYear === 'ALL' }" class="pill-btn font-mono">
          ALL ({{ tracks.length }})
        </button>
        <button
          v-for="yr in selectableYearsDesc"
          :key="yr"
          @click="selectedYear = String(yr)"
          :class="{ active: selectedYear === String(yr), 'has-files': yearFileCount(yr) > 0 }"
          class="pill-btn font-mono"
        >
          {{ yr }}<span v-if="yearFileCount(yr) > 0"> ({{ yearFileCount(yr) }})</span>
        </button>
      </div>
    </div>

    <!-- Search & Filter Controls -->
    <div class="filter-bar">
      <div class="search-input-wrap">
        <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="search-icon">
          <circle cx="11" cy="11" r="8"></circle>
          <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
        </svg>
        <input 
          v-model="searchQuery" 
          type="text" 
          placeholder="Filter by filename, station ID, device, timestamp..." 
          class="search-input"
        />
        <button v-if="searchQuery" @click="searchQuery = ''" class="btn-clear-search">&times;</button>
      </div>

      <div class="filter-pills">
        <select v-model="stationFilter" class="station-select font-mono">
          <option value="ALL">All Stations</option>
          <option v-for="st in stations" :key="st" :value="st">Station {{ st }}</option>
        </select>
        <button 
          @click="apiFilter = 'ALL'" 
          :class="{ active: apiFilter === 'ALL' }" 
          class="pill-btn"
        >
          All APIs
        </button>
        <button 
          @click="apiFilter = 'API 1000'" 
          :class="{ active: apiFilter === 'API 1000' }" 
          class="pill-btn"
        >
          API 1000 (.rdvxm)
        </button>
        <button 
          @click="apiFilter = 'API 900'" 
          :class="{ active: apiFilter === 'API 900' }" 
          class="pill-btn"
        >
          API 900 (.rdvxz)
        </button>
      </div>
    </div>

    <!-- Empty state when selected year has no local files yet -->
    <div v-if="!filteredTracks.length" class="empty-year-box">
      <p>No local files cached for {{ selectedYear !== 'ALL' ? 'Year ' + selectedYear : 'current filters' }}.</p>
      <div class="empty-actions">
        <button @click="$emit('open-cloud', selectedYear)" class="pill-btn active">Sync from RedVox Server</button>
        <button @click="$emit('load-demo', selectedYear !== 'ALL' ? Number(selectedYear) : 2026)" class="pill-btn">Load 4-Corner 2026 Demo Array</button>
      </div>
    </div>

    <!-- VIEW MODE 1: CHRONOLOGICAL TREE (Year -> Month -> Day -> Files) -->
    <div v-else-if="viewMode === 'tree'" class="tree-container">
      <div v-for="yNode in filteredHierarchy" :key="yNode.year" class="year-block">
        <!-- Year Header -->
        <div @click="toggleExpand('y_' + yNode.year)" class="tree-header year-header">
          <div class="th-left">
            <span class="chevron" :class="{ 'chevron-open': isExpanded('y_' + yNode.year) }">&#9656;</span>
            <span class="year-title font-mono">{{ yNode.year }}</span>
            <span class="badge-tag badge-muted">{{ yNode.count }} Files</span>
          </div>
          <span class="th-dur font-mono">{{ yNode.duration_formatted }}</span>
        </div>

        <!-- Months in Year -->
        <div v-show="isExpanded('y_' + yNode.year)" class="months-wrap">
          <div v-for="mNode in yNode.months" :key="mNode.month" class="month-block">
            <!-- Month Header -->
            <div @click="toggleExpand('m_' + yNode.year + '_' + mNode.month)" class="tree-header month-header">
              <div class="th-left">
                <span class="chevron" :class="{ 'chevron-open': isExpanded('m_' + yNode.year + '_' + mNode.month) }">&#9656;</span>
                <span class="month-title">{{ mNode.month_name }}</span>
                <span class="badge-tag badge-muted">{{ mNode.count }} Files</span>
              </div>
              <span class="th-dur font-mono">{{ mNode.duration_formatted }}</span>
            </div>

            <!-- Days in Month -->
            <div v-show="isExpanded('m_' + yNode.year + '_' + mNode.month)" class="days-wrap">
              <div v-for="dNode in mNode.days" :key="dNode.day" class="day-block">
                <!-- Day Header -->
                <div @click="toggleExpand('d_' + yNode.year + '_' + mNode.month + '_' + dNode.day)" class="tree-header day-header">
                  <div class="th-left">
                    <span class="chevron" :class="{ 'chevron-open': isExpanded('d_' + yNode.year + '_' + mNode.month + '_' + dNode.day) }">&#9656;</span>
                    <span class="day-title">{{ dNode.display_date }}</span>
                    <span class="badge-tag badge-cyan">{{ dNode.count }} Files</span>
                  </div>
                  <span class="th-dur font-mono">{{ dNode.duration_formatted }}</span>
                </div>

                <!-- Files in Day -->
                <div v-show="isExpanded('d_' + yNode.year + '_' + mNode.month + '_' + dNode.day)" class="files-wrap">
                  <div 
                    v-for="track in filterDayTracks(dNode.tracks)" 
                    :key="track.id" 
                    @click="$emit('select-track', track)"
                    class="track-item"
                    :class="{ 'track-active': currentTrack && currentTrack.id === track.id }"
                  >
                    <div class="ti-play-btn">
                      <svg v-if="currentTrack && currentTrack.id === track.id && isPlaying" xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                        <rect x="6" y="4" width="4" height="16"></rect>
                        <rect x="14" y="4" width="4" height="16"></rect>
                      </svg>
                      <svg v-else xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                        <polygon points="5 3 19 12 5 21 5 3"></polygon>
                      </svg>
                    </div>

                    <div class="ti-info">
                      <div class="ti-line1">
                        <span class="ti-time font-mono">{{ track.formatted_time }}</span>
                        <span class="ti-station font-mono">Station: {{ track.station_id }}</span>
                        <span class="badge-tag" :class="track.api_version === 'API 1000' ? 'badge-crimson' : 'badge-emerald'">
                          {{ track.api_version }}
                        </span>
                      </div>
                      <div class="ti-line2">
                        <span class="ti-filename">{{ track.filename }}</span>
                        <span class="ti-spec font-mono">{{ track.sample_rate_hz }} Hz &bull; {{ track.num_samples }} pts</span>
                      </div>
                    </div>

                    <div class="ti-right">
                      <span class="ti-duration font-mono">{{ track.duration_formatted }}</span>
                      <button @click.stop="$emit('inspect-track', track)" class="btn-inspect-track" title="Inspect Signal Analysis">
                        Inspect
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- VIEW MODE 2: FLAT CHRONOLOGICAL PLAYLIST -->
    <div v-else class="playlist-container">
      <div 
        v-for="(track, idx) in filteredTracks" 
        :key="track.id"
        @click="$emit('select-track', track)"
        class="track-item"
        :class="{ 'track-active': currentTrack && currentTrack.id === track.id }"
      >
        <span class="playlist-idx font-mono">{{ idx + 1 }}</span>
        
        <div class="ti-play-btn">
          <svg v-if="currentTrack && currentTrack.id === track.id && isPlaying" xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
            <rect x="6" y="4" width="4" height="16"></rect>
            <rect x="14" y="4" width="4" height="16"></rect>
          </svg>
          <svg v-else xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
            <polygon points="5 3 19 12 5 21 5 3"></polygon>
          </svg>
        </div>

        <div class="ti-info">
          <div class="ti-line1">
            <span class="ti-date">{{ track.display_datetime }}</span>
            <span class="ti-station font-mono">Station: {{ track.station_id }}</span>
            <span class="badge-tag" :class="track.api_version === 'API 1000' ? 'badge-crimson' : 'badge-emerald'">
              {{ track.api_version }}
            </span>
          </div>
          <div class="ti-line2">
            <span class="ti-filename">{{ track.filename }}</span>
            <span class="ti-spec font-mono">{{ track.sample_rate_hz }} Hz &bull; {{ track.file_size_formatted }}</span>
          </div>
        </div>

        <div class="ti-right">
          <span class="ti-duration font-mono">{{ track.duration_formatted }}</span>
          <button @click.stop="$emit('inspect-track', track)" class="btn-inspect-track" title="Inspect Track Metadata">
            Inspect
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch } from 'vue'

const props = defineProps({
  hierarchy: { type: Array, default: () => [] },
  tracks: { type: Array, default: () => [] },
  stations: { type: Array, default: () => [] },
  selectableYears: { type: Array, default: () => [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027] },
  currentTrack: { type: Object, default: null },
  isPlaying: { type: Boolean, default: false }
})

defineEmits(['select-track', 'inspect-track', 'play-continuous', 'bulk-download', 'open-cloud', 'load-demo'])

const viewMode = ref('tree')
const searchQuery = ref('')
const apiFilter = ref('ALL')
const selectedYear = ref('ALL')
const stationFilter = ref('ALL')

const expandedNodes = ref(new Set())

watch(() => props.hierarchy, (h) => {
  for (const y of (h || [])) {
    expandedNodes.value.add('y_' + y.year)
    for (const m of y.months) {
      expandedNodes.value.add(`m_${y.year}_${m.month}`)
      for (const d of m.days.slice(0, 3)) {
        expandedNodes.value.add(`d_${y.year}_${m.month}_${d.day}`)
      }
    }
  }
}, { immediate: true })

const selectableYearsDesc = computed(() => [...(props.selectableYears || [])].sort((a, b) => b - a))

function yearFileCount(yr) {
  return props.tracks.filter(t => t.year === yr).length
}

function toggleExpand(nodeKey) {
  if (expandedNodes.value.has(nodeKey)) expandedNodes.value.delete(nodeKey)
  else expandedNodes.value.add(nodeKey)
}

function isExpanded(nodeKey) {
  return expandedNodes.value.has(nodeKey)
}

const filteredTracks = computed(() => {
  return props.tracks.filter(t => {
    if (selectedYear.value !== 'ALL' && String(t.year) !== selectedYear.value) return false
    if (stationFilter.value !== 'ALL' && t.station_id !== stationFilter.value) return false
    if (apiFilter.value !== 'ALL' && t.api_version !== apiFilter.value) return false
    if (searchQuery.value) {
      const q = searchQuery.value.toLowerCase()
      return t.filename.toLowerCase().includes(q)
        || t.station_id.toLowerCase().includes(q)
        || (t.device || '').toLowerCase().includes(q)
        || t.formatted_date.toLowerCase().includes(q)
    }
    return true
  })
})

const filteredHierarchy = computed(() => {
  const ids = new Set(filteredTracks.value.map(t => t.id))
  const out = []
  for (const y of (props.hierarchy || [])) {
    const months = []
    for (const m of y.months) {
      const days = []
      for (const d of m.days) {
        const tracks = d.tracks.filter(t => ids.has(t.id))
        if (tracks.length) days.push({ ...d, tracks })
      }
      if (days.length) months.push({ ...m, count: days.reduce((a, d) => a + d.tracks.length, 0), days })
    }
    if (months.length) out.push({ ...y, count: months.reduce((a, m) => a + m.count, 0), months })
  }
  return out
})

function filterDayTracks(dayTracks) {
  return dayTracks
}
</script>

<style scoped>
.nav-panel {
  padding: 20px 24px;
  margin-bottom: 90px; /* Space for bottom continuous audio player */
}
.year-strip {
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 14px;
}
.year-strip-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.year-strip-label {
  font-size: 0.72rem;
  color: var(--rv-cyan, #00f2fe);
  font-weight: 700;
}
.bulk-actions, .year-pills, .empty-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.station-select {
  background: rgba(0, 0, 0, 0.45);
  color: #fff;
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 0.76rem;
}
.pill-btn.has-files {
  border-color: rgba(0, 242, 254, 0.45);
  color: #00f2fe;
}
.empty-year-box {
  text-align: center;
  padding: 36px 20px;
  background: rgba(0, 0, 0, 0.28);
  border: 1px dashed rgba(255, 255, 255, 0.16);
  border-radius: 10px;
  color: #94a3b8;
}
.empty-year-box .empty-actions {
  justify-content: center;
  margin-top: 12px;
}

.nav-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 16px;
}

.nav-title-group {
  display: flex;
  align-items: center;
  gap: 12px;
}

.nav-title {
  font-size: 1.1rem;
  font-weight: 700;
  color: #fff;
}

.view-switch {
  display: flex;
  gap: 4px;
  background: rgba(0, 0, 0, 0.35);
  padding: 3px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-color);
}

.btn-switch {
  display: flex;
  align-items: center;
  gap: 6px;
  background: transparent;
  border: none;
  color: var(--text-secondary);
  font-size: 0.78rem;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  transition: var(--transition);
}
.btn-switch.active {
  background: var(--rv-crimson);
  color: #fff;
  box-shadow: 0 2px 8px var(--rv-crimson-glow);
}

.filter-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 18px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border-color);
}

.search-input-wrap {
  position: relative;
  flex-grow: 1;
  max-width: 420px;
}
.search-icon {
  position: absolute;
  left: 12px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--text-muted);
}
.search-input {
  width: 100%;
  padding: 8px 32px 8px 34px;
  background: rgba(0, 0, 0, 0.4);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  color: #fff;
  font-size: 0.82rem;
  font-family: var(--font-sans);
  outline: none;
  transition: var(--transition);
}
.search-input:focus {
  border-color: var(--rv-cyan);
  box-shadow: 0 0 10px var(--rv-cyan-glow);
}
.btn-clear-search {
  position: absolute;
  right: 10px;
  top: 50%;
  transform: translateY(-50%);
  background: transparent;
  border: none;
  color: var(--text-muted);
  cursor: pointer;
  font-size: 1rem;
}

.filter-pills {
  display: flex;
  gap: 6px;
}
.pill-btn {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid var(--border-color);
  color: var(--text-secondary);
  border-radius: var(--radius-full);
  padding: 4px 12px;
  font-size: 0.74rem;
  font-weight: 600;
  cursor: pointer;
  transition: var(--transition);
}
.pill-btn.active {
  background: rgba(0, 242, 254, 0.15);
  border-color: var(--rv-cyan);
  color: var(--rv-cyan);
}

/* Tree Structure */
.tree-container {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.year-block {
  background: rgba(0, 0, 0, 0.2);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  overflow: hidden;
}

.tree-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 16px;
  cursor: pointer;
  user-select: none;
  transition: var(--transition);
}
.tree-header:hover {
  background: rgba(255, 255, 255, 0.04);
}

.year-header {
  background: rgba(15, 23, 42, 0.6);
  border-bottom: 1px solid var(--border-color);
}
.month-header {
  background: rgba(15, 23, 42, 0.35);
  padding-left: 28px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}
.day-header {
  background: rgba(15, 23, 42, 0.2);
  padding-left: 42px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.03);
}

.th-left {
  display: flex;
  align-items: center;
  gap: 10px;
}
.chevron {
  font-size: 0.75rem;
  color: var(--text-muted);
  transition: transform 0.2s;
  display: inline-block;
}
.chevron-open {
  transform: rotate(90deg);
  color: var(--rv-cyan);
}

.year-title {
  font-size: 1rem;
  font-weight: 700;
  color: #fff;
}
.month-title {
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--text-primary);
}
.day-title {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--rv-cyan);
}

.th-dur {
  font-size: 0.8rem;
  color: var(--text-secondary);
}

.files-wrap {
  padding: 8px 16px 12px 50px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

/* Track item row */
.track-item {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 8px 14px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--border-color);
  border-radius: var(--radius-md);
  cursor: pointer;
  transition: var(--transition);
}
.track-item:hover {
  background: rgba(255, 255, 255, 0.07);
  border-color: rgba(255, 255, 255, 0.18);
  transform: translateX(2px);
}
.track-item.track-active {
  background: rgba(255, 59, 83, 0.12);
  border-color: var(--rv-crimson);
  box-shadow: 0 0 14px rgba(255, 59, 83, 0.25);
}

.playlist-idx {
  font-size: 0.8rem;
  color: var(--text-muted);
  width: 20px;
}

.ti-play-btn {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.08);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: var(--transition);
}
.track-active .ti-play-btn {
  background: var(--rv-crimson);
  color: #fff;
  box-shadow: 0 0 10px var(--rv-crimson-glow);
}

.ti-info {
  flex-grow: 1;
  min-width: 0;
}
.ti-line1 {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 2px;
}
.ti-time {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--rv-cyan);
}
.ti-date {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--rv-cyan);
}
.ti-station {
  font-size: 0.76rem;
  color: var(--text-secondary);
}
.ti-line2 {
  display: flex;
  align-items: center;
  gap: 12px;
}
.ti-filename {
  font-size: 0.82rem;
  color: #fff;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.ti-spec {
  font-size: 0.72rem;
  color: var(--text-muted);
}

.ti-right {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}
.ti-duration {
  font-size: 0.82rem;
  font-weight: 600;
  color: #fff;
}

.btn-inspect-track {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid var(--border-color);
  color: var(--text-secondary);
  border-radius: var(--radius-sm);
  padding: 4px 9px;
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  transition: var(--transition);
}
.btn-inspect-track:hover {
  background: var(--rv-cyan);
  border-color: var(--rv-cyan);
  color: #090d16;
}

.playlist-container {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
</style>
