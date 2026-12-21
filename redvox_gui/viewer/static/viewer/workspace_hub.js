/*
 * RedVox Unified Workspace Hub & Global File/Group Explorer
 *
 * Provides:
 *   1. Cross-tab shared active selection (localStorage + BroadcastChannel).
 *   2. Lightweight live ingest revision polling (/api/workspace/state/?light=1)
 *      that dispatches `redvox-data-updated` whenever new recordings are extracted
 *      from USB/iOS devices, imported from disk, or synced from RedVox Cloud API.
 *   3. A global Unified File & Group Explorer modal (Visualisations + Audio +
 *      auto-rendered Plotly Waveform/FFT/Spectrogram, Tabular Metadata & Sensors,
 *      Diarized Transcript & Sound Labels, One-Click Exports, and deep-link handoff
 *      to every specialized tab).
 *   4. A Quick Library Browser (triggered from the navbar "Files" pill) for
 *      browsing recent files, devices, and dates from anywhere in the app.
 *   5. A floating bottom Batch Action Bar when multi-selecting files in any list.
 */
(function () {
    if (window.RedVoxWorkspace) return;

    const SEL_STORAGE_KEY = 'rv_workspace_selection_v1';
    const REV_STORAGE_KEY = 'rv_workspace_revision_v1';
    const CHANNEL_NAME = 'redvox-workspace';
    const PLOTLY_CDN = 'https://cdn.plot.ly/plotly-2.35.2.min.js';
    const TRACE_PALETTE = ['#38bdf8', '#f43f5e', '#4ade80', '#fbbf24', '#c084fc', '#fb923c'];

    let channel = null;
    try {
        if (typeof BroadcastChannel !== 'undefined') {
            channel = new BroadcastChannel(CHANNEL_NAME);
        }
    } catch (_) {}

    let lastRevision = '';
    try {
        lastRevision = sessionStorage.getItem(REV_STORAGE_KEY) || '';
    } catch (_) {}

    let lastSnapshot = null;
    let pollTimer = null;
    let plotlyPromise = null;
    let activeBundle = null;
    let activeAnalysis = null;
    let activeDrawerTab = 'viz';
    let batchRefs = [];
    let batchOnClear = null;
    let drawerModalInstance = null;
    let browserModalInstance = null;
    let browserSelectedKeys = new Set();
    let activeAudioEl = null;

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    function esc(v) {
        return String(v === null || v === undefined ? '' : v)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function fmtTs(v) {
        if (window.RedVoxProfile && typeof window.RedVoxProfile.formatTimestamp === 'function') {
            return window.RedVoxProfile.formatTimestamp(v);
        }
        if (!v) return '—';
        return String(v).replace('T', ' ').slice(0, 19);
    }

    function fmtDur(sec) {
        const s = Number(sec || 0);
        if (!isFinite(s) || s <= 0) return '0.0s';
        if (s < 60) return s.toFixed(1) + 's';
        const m = Math.floor(s / 60);
        const rem = Math.round(s % 60);
        if (m < 60) return `${m}m ${String(rem).padStart(2, '0')}s`;
        const h = Math.floor(m / 60);
        return `${h}h ${String(m % 60).padStart(2, '0')}m`;
    }

    function fmtNum(v, digits = 3) {
        if (v === null || v === undefined || v === '') return '—';
        const n = Number(v);
        if (!isFinite(n)) return esc(v);
        return Math.abs(n) >= 1000 ? n.toFixed(1) : n.toFixed(digits).replace(/\.?0+$/, '');
    }

    function fmtBytes(b) {
        const n = Number(b || 0);
        if (!n) return '—';
        if (n < 1024) return n + ' B';
        if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
        return (n / 1048576).toFixed(2) + ' MB';
    }

    function isDark() {
        return document.body && document.body.classList.contains('rv-dark-theme');
    }

    function splitCsv(val) {
        if (!val) return [];
        if (Array.isArray(val)) return val.map(x => String(x).trim()).filter(Boolean);
        return String(val).split(',').map(x => x.trim()).filter(Boolean);
    }

    function buildQuery(opts) {
        const p = new URLSearchParams();
        const fids = splitCsv(opts.file_ids || opts.file_id);
        const pids = splitCsv(opts.packet_ids || opts.packet_id);
        const eids = splitCsv(opts.extracted_ids || opts.extracted_id);
        const sids = splitCsv(opts.stations || opts.station_id);
        if (fids.length) p.set('file_ids', fids.join(','));
        if (pids.length) p.set('packet_ids', pids.join(','));
        if (eids.length) p.set('extracted_ids', eids.join(','));
        if (opts.sample) p.set('sample', String(opts.sample).trim());
        if (opts.filename) p.set('filename', String(opts.filename).trim());
        if (!fids.length && !pids.length && !eids.length) {
            if (sids.length) p.set('stations', sids.join(','));
            if (opts.date) p.set('date', String(opts.date).trim());
            if (opts.start) p.set('start', String(opts.start).trim());
            if (opts.end) p.set('end', String(opts.end).trim());
        }
        if (opts.latest) p.set('latest', String(opts.latest));
        if (opts.max_files) p.set('max_files', String(opts.max_files));
        return p;
    }

    function ensurePlotly() {
        if (typeof window.Plotly !== 'undefined') return Promise.resolve(window.Plotly);
        if (plotlyPromise) return plotlyPromise;
        plotlyPromise = new Promise((resolve, reject) => {
            const s = document.createElement('script');
            s.src = PLOTLY_CDN;
            s.async = true;
            s.onload = () => resolve(window.Plotly);
            s.onerror = (e) => reject(e);
            document.head.appendChild(s);
        });
        return plotlyPromise;
    }

    // -------------------------------------------------------------------------
    // Shared Selection Store
    // -------------------------------------------------------------------------

    function setSelection(sel, broadcast = true) {
        if (!sel || typeof sel !== 'object') return;
        const clean = {
            file_ids: splitCsv(sel.file_ids || sel.file_id).slice(0, 60),
            packet_ids: splitCsv(sel.packet_ids || sel.packet_id).slice(0, 60),
            extracted_ids: splitCsv(sel.extracted_ids || sel.extracted_id).slice(0, 60),
            stations: splitCsv(sel.stations || sel.station_id).slice(0, 30),
            date: sel.date ? String(sel.date).trim() : '',
            start: sel.start ? String(sel.start).trim() : '',
            end: sel.end ? String(sel.end).trim() : '',
            sample: sel.sample ? String(sel.sample).trim() : '',
            filename: sel.filename ? String(sel.filename).trim() : '',
            label: sel.label ? String(sel.label).trim() : '',
            updated_at: Date.now(),
        };
        try {
            localStorage.setItem(SEL_STORAGE_KEY, JSON.stringify(clean));
        } catch (_) {}
        if (broadcast && channel) {
            try { channel.postMessage({ type: 'selection-updated', selection: clean }); } catch (_) {}
        }
        window.dispatchEvent(new CustomEvent('redvox-selection-updated', { detail: clean }));
        return clean;
    }

    function getSelection() {
        try {
            const raw = localStorage.getItem(SEL_STORAGE_KEY);
            if (!raw) return null;
            const parsed = JSON.parse(raw);
            if (!parsed || typeof parsed !== 'object') return null;
            // Ignore stale selections older than 24h
            if (parsed.updated_at && (Date.now() - parsed.updated_at) > 86400000) return null;
            const hasAny = (parsed.file_ids && parsed.file_ids.length)
                || (parsed.packet_ids && parsed.packet_ids.length)
                || (parsed.extracted_ids && parsed.extracted_ids.length)
                || parsed.sample || parsed.filename || parsed.date
                || (parsed.stations && parsed.stations.length)
                || parsed.start || parsed.end;
            return hasAny ? parsed : null;
        } catch (_) {
            return null;
        }
    }

    function clearSelection() {
        try { localStorage.removeItem(SEL_STORAGE_KEY); } catch (_) {}
        window.dispatchEvent(new CustomEvent('redvox-selection-updated', { detail: null }));
    }

    function resolveUrlParams() {
        const sp = new URLSearchParams(window.location.search || '');
        const obj = {
            file_ids: splitCsv(sp.get('file_ids') || sp.get('file_id')),
            packet_ids: splitCsv(sp.get('packet_ids') || sp.get('packet_id')),
            extracted_ids: splitCsv(sp.get('extracted_ids') || sp.get('extracted_id')),
            stations: splitCsv(sp.get('stations') || sp.get('station_id')),
            date: (sp.get('date') || '').trim(),
            start: (sp.get('start') || '').trim(),
            end: (sp.get('end') || '').trim(),
            sample: (sp.get('sample') || '').trim(),
            filename: (sp.get('filename') || sp.get('file') || '').trim(),
            tab: (sp.get('tab') || '').trim(),
            latest: (sp.get('latest') || '').trim(),
        };
        obj.hasAny = Boolean(
            obj.file_ids.length || obj.packet_ids.length || obj.extracted_ids.length
            || obj.stations.length || obj.date || obj.start || obj.end
            || obj.sample || obj.filename || obj.latest
        );
        return obj;
    }

    function buildNavUrl(basePath, opts) {
        if (!opts) return basePath;
        const q = buildQuery(opts);
        const s = q.toString();
        return s ? `${basePath}?${s}` : basePath;
    }

    function navigateWithSelection(basePath, opts) {
        if (opts) setSelection(opts);
        window.location.href = buildNavUrl(basePath, opts || getSelection());
    }

    // -------------------------------------------------------------------------
    // Live Ingest Polling & Cross-Tab Toast Notification
    // -------------------------------------------------------------------------

    function updateNavFilesPill(snap) {
        const pill = document.getElementById('rvWorkspaceFilesPill');
        const txt = document.getElementById('rvWorkspaceFilesCount');
        if (!pill || !txt || !snap) return;
        const n = Number(snap.total_files ?? snap.processed_count ?? 0);
        txt.textContent = n === 1 ? '1 File' : `${n} Files`;
        pill.title = n
            ? `Browse ${n} indexed RedVox recording(s) — latest: ${snap.latest_filename || ''}`
            : 'No RedVox recordings yet — click to open library browser';
    }

    function showUpdateToast(snap, reason) {
        const container = document.getElementById('rvWorkspaceToastBox');
        if (!container) return;
        const total = Number(snap?.total_files || snap?.processed_count || 0);
        const latestName = snap?.latest_filename || '';
        const id = 'rvToast_' + Date.now();
        const reasonText = {
            usb_sync: 'USB / device extraction complete',
            webusb_sync: 'WebUSB device sync complete',
            library_import: 'Filesystem import complete',
            cloud_sync: 'RedVox Cloud sync complete',
            upload: 'File upload ingested',
            poll: 'New RedVox data ingested',
        }[reason] || 'RedVox data updated';

        const html = `
            <div id="${id}" class="toast show align-items-center text-bg-dark border border-info shadow-lg mb-2" role="alert" style="min-width: 320px;">
                <div class="d-flex">
                    <div class="toast-body small">
                        <div class="fw-bold text-info"><i class="bi bi-broadcast me-1"></i>${esc(reasonText)}</div>
                        <div class="text-white-50" style="font-size:0.75rem;">
                            ${total} file(s) ready${latestName ? ' &bull; ' + esc(latestName) : ''}. Views refreshed automatically.
                        </div>
                        <div class="mt-2 d-flex gap-1">
                            <button type="button" class="btn btn-info btn-sm text-dark fw-semibold py-0 px-2" data-rv-toast-inspect="${id}">
                                <i class="bi bi-bar-chart-line me-1"></i>View Latest
                            </button>
                            <a href="/analysis/" class="btn btn-outline-light btn-sm py-0 px-2">Signal Analysis</a>
                        </div>
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" onclick="document.getElementById('${id}')?.remove()"></button>
                </div>
            </div>`;
        container.insertAdjacentHTML('beforeend', html);
        const btn = container.querySelector(`[data-rv-toast-inspect="${id}"]`);
        if (btn) {
            btn.addEventListener('click', () => {
                document.getElementById(id)?.remove();
                openFiles({ latest: 3, title: 'Latest Ingested Recordings' });
            });
        }
        setTimeout(() => document.getElementById(id)?.remove(), 9000);
    }

    async function fetchState(opts = {}) {
        const p = new URLSearchParams();
        if (opts.light) p.set('light', '1');
        if (opts.refresh) p.set('refresh', '1');
        if (opts.limit !== undefined) p.set('limit', String(opts.limit));
        const res = await fetch('/api/workspace/state/?' + p.toString(), { cache: 'no-store' });
        if (!res.ok) return null;
        return await res.json();
    }

    async function emitDataUpdated(reason, detail = {}) {
        const snap = await fetchState({ refresh: Boolean(detail.refresh), limit: 40 });
        if (snap && snap.success) {
            const prevRev = lastRevision;
            lastRevision = snap.revision || '';
            lastSnapshot = snap;
            try { sessionStorage.setItem(REV_STORAGE_KEY, lastRevision); } catch (_) {}
            updateNavFilesPill(snap);
            if (!detail.silent && (prevRev !== lastRevision || detail.forceToast)) {
                showUpdateToast(snap, reason);
            }
            window.dispatchEvent(new CustomEvent('redvox-data-updated', {
                detail: { reason, previousRevision: prevRev, revision: lastRevision, state: snap, ...detail }
            }));
        }
    }

    async function notifyDataUpdated(reason = 'manual', detail = {}) {
        await emitDataUpdated(reason, { refresh: true, ...detail });
        if (channel) {
            try { channel.postMessage({ type: 'data-updated', reason, detail: { ...detail, fromOtherTab: true } }); } catch (_) {}
        }
    }

    async function pollRevisionOnce() {
        if (document.visibilityState === 'hidden') return;
        try {
            const data = await fetchState({ light: true });
            if (!data || !data.success) return;
            const rev = data.revision || '';
            if (!lastRevision) {
                lastRevision = rev;
                try { sessionStorage.setItem(REV_STORAGE_KEY, rev); } catch (_) {}
                return;
            }
            if (rev && rev !== lastRevision) {
                await emitDataUpdated('poll', { refresh: false });
            }
        } catch (_) {}
    }

    function startPolling() {
        if (pollTimer) return;
        // Initial non-blocking hydration of navbar pill + cached snapshot
        setTimeout(async () => {
            try {
                const snap = await fetchState({ limit: 40 });
                if (snap && snap.success) {
                    const prevRev = lastRevision;
                    lastRevision = snap.revision || '';
                    lastSnapshot = snap;
                    try { sessionStorage.setItem(REV_STORAGE_KEY, lastRevision); } catch (_) {}
                    updateNavFilesPill(snap);
                    window.dispatchEvent(new CustomEvent('redvox-workspace-state', { detail: snap }));
                    if (prevRev && prevRev !== lastRevision) {
                        showUpdateToast(snap, 'poll');
                        window.dispatchEvent(new CustomEvent('redvox-data-updated', {
                            detail: { reason: 'poll', previousRevision: prevRev, revision: lastRevision, state: snap }
                        }));
                    }
                }
            } catch (_) {}
        }, 250);

        pollTimer = setInterval(pollRevisionOnce, 10000);
        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') pollRevisionOnce();
        });
        if (channel) {
            channel.onmessage = (ev) => {
                const msg = ev.data || {};
                if (msg.type === 'data-updated') {
                    emitDataUpdated(msg.reason || 'other_tab', { ...(msg.detail || {}), refresh: false });
                } else if (msg.type === 'selection-updated') {
                    window.dispatchEvent(new CustomEvent('redvox-selection-updated', { detail: msg.selection }));
                }
            };
        }
    }

    // -------------------------------------------------------------------------
    // Floating Batch Selection Bar
    // -------------------------------------------------------------------------

    function buildBatchSelector(refs) {
        const fids = [], pids = [], eids = [];
        for (const r of refs || []) {
            if (!r) continue;
            if (typeof r === 'string') fids.push(r);
            else {
                if (r.file_id || r.id) fids.push(String(r.file_id || r.id));
                if (r.packet_id || r.processed_packet_id) pids.push(String(r.packet_id || r.processed_packet_id));
                if (r.extracted_id) eids.push(String(r.extracted_id));
            }
        }
        return {
            file_ids: Array.from(new Set(fids)),
            packet_ids: Array.from(new Set(pids)),
            extracted_ids: Array.from(new Set(eids)),
        };
    }

    function syncBatchBar(refs, onClear) {
        batchRefs = Array.isArray(refs) ? refs.filter(Boolean) : [];
        batchOnClear = typeof onClear === 'function' ? onClear : null;
        const bar = document.getElementById('rvWorkspaceBatchBar');
        const cntEl = document.getElementById('rvBatchCount');
        if (!bar || !cntEl) return;
        if (!batchRefs.length) {
            bar.classList.add('d-none');
            return;
        }
        cntEl.textContent = `${batchRefs.length} file${batchRefs.length === 1 ? '' : 's'} selected`;
        bar.classList.remove('d-none');
    }

    // -------------------------------------------------------------------------
    // Global Unified File & Group Explorer Modal
    // -------------------------------------------------------------------------

    function injectModalsAndChrome() {
        if (document.getElementById('rvWorkspaceDrawerModal')) return;
        const markup = `
        <!-- Live Ingest Toast Container -->
        <div id="rvWorkspaceToastBox" class="position-fixed bottom-0 end-0 p-3" style="z-index: 1090;"></div>

        <!-- Floating Batch Action Bar -->
        <div id="rvWorkspaceBatchBar" class="d-none position-fixed bottom-0 start-50 translate-middle-x mb-3 px-3 py-2 rounded-pill bg-dark text-white border border-info shadow-lg d-flex align-items-center gap-2 flex-wrap" style="z-index: 1075;">
            <span class="badge bg-info text-dark fw-bold" id="rvBatchCount">0 selected</span>
            <button type="button" class="btn btn-danger btn-sm py-0 px-2 rounded-pill fw-semibold" id="rvBatchViewBtn">
                <i class="bi bi-bar-chart-line me-1"></i>View, Plot &amp; Play
            </button>
            <button type="button" class="btn btn-outline-info btn-sm py-0 px-2 rounded-pill" id="rvBatchAnalyzeBtn">
                <i class="bi bi-graph-up me-1"></i>Signal Analysis (2D/3D)
            </button>
            <button type="button" class="btn btn-outline-light btn-sm py-0 px-2 rounded-pill" id="rvBatchPlayBtn">
                <i class="bi bi-play-circle me-1"></i>Audio Studio
            </button>
            <button type="button" class="btn btn-outline-warning btn-sm py-0 px-2 rounded-pill" id="rvBatchEnhanceBtn">
                <i class="bi bi-sliders2 me-1"></i>Enhance DSP
            </button>
            <button type="button" class="btn btn-outline-success btn-sm py-0 px-2 rounded-pill" id="rvBatchExportBtn">
                <i class="bi bi-download me-1"></i>Export
            </button>
            <button type="button" class="btn btn-link text-white-50 btn-sm py-0 px-1 text-decoration-none" id="rvBatchClearBtn" title="Clear selection">
                <i class="bi bi-x-lg"></i>
            </button>
        </div>

        <!-- Unified File & Group Explorer Modal -->
        <div class="modal fade" id="rvWorkspaceDrawerModal" tabindex="-1" aria-hidden="true">
            <div class="modal-dialog modal-xl modal-dialog-scrollable" style="max-width: min(1240px, 96vw);">
                <div class="modal-content">
                    <div class="modal-header py-2 bg-dark text-white d-flex flex-wrap align-items-center justify-content-between gap-2">
                        <div class="min-w-0">
                            <div class="d-flex align-items-center gap-2 flex-wrap">
                                <i class="bi bi-soundwave text-info fs-5"></i>
                                <h6 class="modal-title fw-bold mb-0 text-truncate" id="rvDrawerTitle">RedVox File Explorer</h6>
                                <span class="badge bg-info text-dark" id="rvDrawerMetaBadge"></span>
                            </div>
                        </div>
                        <div class="d-flex align-items-center gap-1 flex-wrap" id="rvDrawerHandoffBar"></div>
                        <button type="button" class="btn-close btn-close-white ms-1" data-bs-dismiss="modal" aria-label="Close"></button>
                    </div>
                    <div class="modal-body p-3" id="rvDrawerBody">
                        <div class="text-center py-5 text-muted">
                            <div class="spinner-border text-danger mb-2" role="status"></div>
                            <div class="small">Loading recording(s), waveforms, tabular sensor data &amp; exports...</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Quick Library Browser Modal (opened from navbar Files pill) -->
        <div class="modal fade" id="rvQuickBrowserModal" tabindex="-1" aria-hidden="true">
            <div class="modal-dialog modal-xl modal-dialog-scrollable" style="max-width: min(1140px, 95vw);">
                <div class="modal-content">
                    <div class="modal-header py-2 bg-dark text-white">
                        <h6 class="modal-title fw-bold mb-0">
                            <i class="bi bi-collection-play-fill text-info me-2"></i>RedVox Quick Library &amp; Date-Range Browser
                        </h6>
                        <button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal"></button>
                    </div>
                    <div class="modal-body p-3 small" id="rvQuickBrowserBody">
                        <div class="text-center py-4 text-muted">Loading indexed recordings...</div>
                    </div>
                </div>
            </div>
        </div>`;
        document.body.insertAdjacentHTML('beforeend', markup);

        // Batch bar actions
        document.getElementById('rvBatchViewBtn')?.addEventListener('click', () => {
            openFiles({ ...buildBatchSelector(batchRefs), initialTab: 'viz' });
        });
        document.getElementById('rvBatchAnalyzeBtn')?.addEventListener('click', () => {
            navigateWithSelection('/analysis/', buildBatchSelector(batchRefs));
        });
        document.getElementById('rvBatchPlayBtn')?.addEventListener('click', () => {
            navigateWithSelection('/nextgen/', buildBatchSelector(batchRefs));
        });
        document.getElementById('rvBatchEnhanceBtn')?.addEventListener('click', () => {
            navigateWithSelection('/audio-enhancer/', buildBatchSelector(batchRefs));
        });
        document.getElementById('rvBatchExportBtn')?.addEventListener('click', () => {
            openFiles({ ...buildBatchSelector(batchRefs), initialTab: 'exports' });
        });
        document.getElementById('rvBatchClearBtn')?.addEventListener('click', () => {
            const cb = batchOnClear;
            syncBatchBar([]);
            if (cb) { try { cb(); } catch (_) {} }
        });

        // Pause audio on modal close
        document.getElementById('rvWorkspaceDrawerModal')?.addEventListener('hidden.bs.modal', () => {
            if (activeAudioEl) { try { activeAudioEl.pause(); } catch (_) {} }
        });
    }

    function renderWaveformSvg(peaks, colorHex) {
        if (!peaks || !peaks.length) {
            return '<div class="text-muted small py-2 text-center bg-dark bg-opacity-10 rounded">Waveform envelope unavailable (no audio samples or loading)</div>';
        }
        const maxV = Math.max(0.02, ...peaks.map(Math.abs));
        const W = 480, H = 58, mid = H / 2;
        const step = W / peaks.length;
        const bw = Math.max(1.2, step - 0.5);
        let rects = '';
        for (let i = 0; i < peaks.length; i++) {
            const h = Math.max(2, (Math.abs(peaks[i]) / maxV) * (H - 8));
            const y = mid - h / 2;
            rects += `<rect x="${(i * step).toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" fill="${esc(colorHex || '#38bdf8')}" opacity="0.92"/>`;
        }
        return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="w-100 rounded" style="height:58px;background:#0b1120;display:block;cursor:pointer;">${rects}</svg>`;
    }

    function renderDrawerHandoff(links, bundle) {
        const bar = document.getElementById('rvDrawerHandoffBar');
        if (!bar || !links) return;
        const btns = [
            ['analysis', 'btn-danger', 'bi-graph-up', '2D/3D Analysis'],
            ['nextgen', 'btn-info text-dark', 'bi-play-circle-fill', 'Audio Studio'],
            ['enhancer', 'btn-primary', 'bi-sliders2', 'DSP'],
            ['selective', 'btn-warning text-dark', 'bi-table', 'RedPandas'],
            ['map', 'btn-outline-info', 'bi-geo-alt', 'Map'],
            ['calendar', 'btn-outline-light', 'bi-calendar3', 'Calendar'],
            ['inspect', 'btn-outline-secondary text-white', 'bi-search', 'Inspect'],
        ];
        bar.innerHTML = btns.map(([k, cls, icon, lbl]) => {
            const href = links[k] || '#';
            return `<a href="${esc(href)}" class="btn ${cls} btn-sm py-0 px-2 fw-semibold" style="font-size:0.74rem;" data-rv-handoff="${k}"><i class="bi ${icon} me-1"></i>${lbl}</a>`;
        }).join('');
        bar.querySelectorAll('[data-rv-handoff]').forEach(a => {
            a.addEventListener('click', () => {
                if (bundle) {
                    setSelection({
                        file_ids: bundle.file_ids,
                        packet_ids: bundle.packet_ids,
                        stations: bundle.stations,
                        date: bundle.date_range?.start_iso ? bundle.date_range.start_iso.slice(0, 10) : '',
                        label: bundle.label,
                    });
                }
            });
        });
    }

    function renderDrawerVizTab(bundle) {
        const files = bundle.files || [];
        const primary = files[0];
        const isMulti = files.length > 1;
        const streamSrc = isMulti ? bundle.merged_stream_url : (primary.stream_url || '');

        let groupStrip = '';
        if (isMulti) {
            groupStrip = `
                <div class="mb-3 p-2 rounded border bg-light">
                    <div class="small fw-bold mb-1">
                        <i class="bi bi-layers me-1 text-primary"></i>Files in this selection (${bundle.returned_count}${bundle.truncated ? ' of ' + bundle.total_matched : ''}) — click any filename to focus it:
                    </div>
                    <div class="d-flex flex-wrap gap-1">
                        ${files.map((f, i) => `
                            <button type="button" class="btn btn-sm btn-outline-dark py-0 px-2 font-monospace rv-drawer-focus-btn" data-idx="${i}" style="font-size:0.72rem;border-left:4px solid ${esc(f.device_color || '#38bdf8')};">
                                ${esc(f.filename)} <span class="text-muted">(${fmtDur(f.duration_s)})</span>
                            </button>
                        `).join('')}
                    </div>
                </div>`;
        }

        const audioCard = `
            <div class="card border mb-3">
                <div class="card-body p-2 px-3">
                    <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-1">
                        <div class="small fw-bold">
                            <i class="bi bi-volume-up-fill text-danger me-1"></i>
                            ${isMulti ? `Continuous Merged Playback (${files.length} files &bull; ${fmtDur(bundle.total_duration_s)})` : `Audio Playback — ${esc(primary.filename)}`}
                        </div>
                        <div class="d-flex gap-1 align-items-center flex-wrap">
                            <span class="badge" style="background:${esc(primary.device_color || '#0ea5e9')};color:#fff;">${esc(primary.device_display_name)}</span>
                            <span class="badge bg-dark">Stn ${esc(primary.station_id)}</span>
                            <span class="badge bg-secondary">${esc(primary.sample_rate_hz)} Hz</span>
                            <span class="badge bg-light text-dark border font-monospace">${esc(fmtTs(primary.start_epoch_s || primary.filename))}</span>
                        </div>
                    </div>
                    ${streamSrc
                        ? `<audio id="rvDrawerAudio" controls preload="metadata" src="${esc(streamSrc)}" class="w-100 mb-2" style="height:36px;"></audio>`
                        : `<div class="alert alert-warning py-1 px-2 small mb-2">No audio stream available for this packet.</div>`
                    }
                    <div id="rvDrawerEnvelopeWrap" class="row g-2">
                        ${files.slice(0, 4).map(f => `
                            <div class="${files.length === 1 ? 'col-12' : 'col-md-6'}">
                                ${files.length > 1 ? `<div class="small font-monospace text-truncate mb-1" style="font-size:0.7rem;"><span class="d-inline-block rounded-circle me-1" style="width:8px;height:8px;background:${esc(f.device_color)};"></span>${esc(f.filename)}</div>` : ''}
                                ${renderWaveformSvg(f.waveform_peaks, f.device_color)}
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>`;

        const plotSection = `
            <div class="card border">
                <div class="card-header py-1 px-3 bg-dark text-white d-flex flex-wrap justify-content-between align-items-center gap-2 small">
                    <span><i class="bi bi-activity text-info me-1"></i>Interactive Waveform, FFT Spectrum &amp; Spectrogram${files.length > 4 ? ' (first 4 files)' : ''}</span>
                    <div class="d-flex align-items-center gap-2">
                        <span id="rvDrawerAnalysisBadges" class="d-flex gap-1 flex-wrap"></span>
                        <a href="${esc(bundle.links.analysis)}" class="btn btn-danger btn-sm py-0 px-2" style="font-size:0.72rem;">Full 3D Studio &rarr;</a>
                    </div>
                </div>
                <div class="card-body p-2">
                    <div id="rvDrawerPlotStatus" class="text-center py-4 small text-muted">
                        <div class="spinner-border spinner-border-sm text-info me-2"></div>Rendering interactive charts (Waveform, FFT, Spectrogram, ENF &amp; 3D Pose summary)...
                    </div>
                    <div id="rvDrawerPlotsGrid" class="d-none">
                        <div class="row g-2">
                            <div class="col-12"><div id="rvPlotWf" style="height:220px;"></div></div>
                            <div class="col-md-6"><div id="rvPlotFft" style="height:220px;"></div></div>
                            <div class="col-md-6"><div id="rvPlotSpec" style="height:220px;"></div></div>
                            <div class="col-12 d-none" id="rvPlotSensorWrap"><div id="rvPlotSensor" style="height:200px;"></div></div>
                        </div>
                    </div>
                </div>
            </div>`;

        return groupStrip + audioCard + plotSection;
    }

    function renderDrawerTableTab(bundle) {
        const files = bundle.files || [];
        const fileRows = files.map((f, i) => `
            <tr>
                <td class="font-monospace text-start-force">
                    <a href="#" class="rv-file-link rv-drawer-focus-btn" data-idx="${i}">${esc(f.filename)}</a>
                </td>
                <td><span class="badge" style="background:${esc(f.device_color || '#64748b')};color:#fff;">${esc(f.device_display_name)}</span></td>
                <td class="font-monospace">${esc(f.station_id)}</td>
                <td class="font-monospace" style="font-size:0.74rem;">${esc(fmtTs(f.start_epoch_s || f.filename))}</td>
                <td>${fmtDur(f.duration_s)}</td>
                <td>${esc(f.sample_rate_hz)} Hz</td>
                <td>${f.audio_rms_db !== null && f.audio_rms_db !== undefined ? fmtNum(f.audio_rms_db, 1) + ' dB' : '—'}</td>
                <td>${f.dominant_freq_hz !== null && f.dominant_freq_hz !== undefined ? fmtNum(f.dominant_freq_hz, 1) + ' Hz' : '—'}</td>
                <td>${esc(f.sensor_count || (f.sensors || []).length)}</td>
                <td>${esc(f.speaker_count || 0)}</td>
                <td style="font-size:0.72rem;">${f.latitude != null ? `${Number(f.latitude).toFixed(4)}, ${Number(f.longitude).toFixed(4)}` : '—'}</td>
                <td>${esc(fmtBytes(f.file_size_bytes))}</td>
                <td>
                    <div class="btn-group btn-group-sm">
                        ${f.download_wav_url ? `<a href="${esc(f.download_wav_url)}" class="btn btn-outline-primary py-0 px-1" title="Download WAV">WAV</a>` : ''}
                        ${f.download_rdvxm_url ? `<a href="${esc(f.download_rdvxm_url)}" class="btn btn-outline-dark py-0 px-1" title="Download raw packet">Raw</a>` : ''}
                        ${f.pdf_url ? `<a href="${esc(f.pdf_url)}" class="btn btn-outline-danger py-0 px-1" title="PDF report">PDF</a>` : ''}
                    </div>
                </td>
            </tr>
        `).join('');

        const sensorSections = files.filter(f => (f.sensors || []).length > 0).slice(0, 6).map(f => `
            <div class="card border mb-2">
                <div class="card-header py-1 px-3 small fw-bold d-flex justify-content-between align-items-center">
                    <span><span class="d-inline-block rounded-circle me-1" style="width:9px;height:9px;background:${esc(f.device_color)};"></span>Sensor Telemetry — ${esc(f.filename)}</span>
                    <span class="text-muted">${f.sensors.length} channel(s)</span>
                </div>
                <div class="table-responsive">
                    <table class="table table-sm table-striped mb-0 small" style="font-size:0.76rem;">
                        <thead><tr><th>Sensor</th><th>Unit</th><th>Rate (Hz)</th><th>Samples</th><th>Min</th><th>Max</th><th>Mean</th><th>Std</th><th>RMS</th></tr></thead>
                        <tbody>
                            ${f.sensors.map(s => {
                                const spl = s.spl_metrics;
                                const splRow = spl && spl.db_spl_rms != null
                                    ? `<tr class="table-info">
                                        <td class="fw-bold"><i class="bi bi-patch-check-fill text-success me-1"></i>Pressure &rarr; dB SPL (ISO 1683 / IEC 61672-1)</td>
                                        <td>dB SPL (re 20 &mu;Pa, Z)</td>
                                        <td>${fmtNum(s.sample_rate_hz, 2)}</td>
                                        <td>${esc(s.sample_count)}</td>
                                        <td colspan="2" class="font-monospace">L<sub>Zeq</sub> (RMS): <strong>${fmtNum(spl.db_spl_rms, 2)} dB SPL</strong> (&Delta;p=${fmtNum(spl.delta_p_rms_pa, 4)} Pa)</td>
                                        <td colspan="2" class="font-monospace">L<sub>Zpeak</sub>: <strong>${fmtNum(spl.db_spl_peak, 2)} dB SPL</strong> &bull; Static Ref: ${fmtNum(spl.static_baro_equiv_db_re_20upa, 2)} dB</td>
                                        <td><a href="/api/analysis/spl_validate/?format=pdf&value=${encodeURIComponent(spl.delta_p_rms_kpa || 0.001)}&unit=kPa" class="btn btn-outline-danger btn-sm py-0 px-1" style="font-size:0.68rem;" title="Download Court-Ready kPa -> dB SPL Legal Validation Certificate PDF">Proof PDF</a></td>
                                    </tr>`
                                    : '';
                                return `<tr>
                                    <td class="fw-semibold">${esc(s.sensor_name)}</td>
                                    <td>${esc(s.unit || '—')}</td>
                                    <td>${fmtNum(s.sample_rate_hz, 2)}</td>
                                    <td>${esc(s.sample_count)}</td>
                                    <td class="font-monospace">${fmtNum(s.min, 4)}</td>
                                    <td class="font-monospace">${fmtNum(s.max, 4)}</td>
                                    <td class="font-monospace">${fmtNum(s.mean, 4)}</td>
                                    <td class="font-monospace">${fmtNum(s.std, 4)}</td>
                                    <td class="font-monospace">${fmtNum(s.rms, 4)}</td>
                                </tr>${splRow}`;
                            }).join('')}
                        </tbody>
                    </table>
                </div>
            </div>
        `).join('');

        return `
            <div class="card border mb-3">
                <div class="card-header py-1 px-3 bg-dark text-white d-flex justify-content-between align-items-center small">
                    <span><i class="bi bi-table me-1"></i>Packet &amp; Metadata Summary (${files.length} row(s))</span>
                    <div class="d-flex gap-1">
                        ${bundle.exports.csv ? `<a href="${esc(bundle.exports.csv)}" class="btn btn-outline-light btn-sm py-0 px-2" style="font-size:0.72rem;">CSV</a>` : ''}
                        ${bundle.exports.xlsx ? `<a href="${esc(bundle.exports.xlsx)}" class="btn btn-success btn-sm py-0 px-2" style="font-size:0.72rem;">Excel</a>` : ''}
                        ${bundle.exports.parquet ? `<a href="${esc(bundle.exports.parquet)}" class="btn btn-info text-dark btn-sm py-0 px-2" style="font-size:0.72rem;">Parquet</a>` : ''}
                    </div>
                </div>
                <div class="table-responsive" style="max-height:280px;">
                    <table class="table table-sm table-hover mb-0 small" style="font-size:0.76rem;">
                        <thead class="table-light sticky-top">
                            <tr><th>Filename</th><th>Device</th><th>Station</th><th>Timestamp</th><th>Dur</th><th>Rate</th><th>RMS</th><th>Peak Hz</th><th>Sensors</th><th>Speakers</th><th>Location</th><th>Size</th><th>Download</th></tr>
                        </thead>
                        <tbody>${fileRows}</tbody>
                    </table>
                </div>
            </div>
            ${sensorSections || '<div class="alert alert-light border small text-muted mb-0">No detailed auxiliary sensor telemetry rows stored for this selection yet. Open in <strong>2D/3D Analysis</strong> to inspect raw sensor streams on the fly.</div>'}`;
    }

    function renderDrawerTranscriptTab(bundle) {
        const files = bundle.files || [];
        const blocks = files.map(f => {
            const tr = f.transcript;
            const anns = f.sound_annotations || [];
            if (!tr && !anns.length) return '';
            const spkBadges = (tr?.speakers || []).map(s =>
                `<span class="badge bg-primary me-1">${esc(s.speaker || 'SPEAKER')} (${esc(s.turn_count || 0)} turns, ${fmtNum(s.total_speaking_s, 1)}s)</span>`
            ).join('');
            const lblBadges = (tr?.top_sound_labels || []).slice(0, 8).map(l =>
                `<span class="badge bg-warning text-dark me-1">${esc(l.label)} ${l.confidence != null ? Math.round(l.confidence * 100) + '%' : ''}</span>`
            ).join('');
            const segRows = (tr?.segments || []).slice(0, 40).map(sg =>
                `<div class="border-start border-3 border-info ps-2 mb-1 small">
                    <span class="font-monospace text-muted me-1">[${fmtNum(sg.start_s ?? sg.start, 1)}s–${fmtNum(sg.end_s ?? sg.end, 1)}s]</span>
                    <strong class="text-primary me-1">${esc(sg.speaker || 'SPEAKER')}:</strong>
                    <span>${esc(sg.text || '')}</span>
                </div>`
            ).join('');
            return `
                <div class="card border mb-3">
                    <div class="card-header py-1 px-3 d-flex flex-wrap justify-content-between align-items-center gap-2 small">
                        <span><strong>${esc(f.filename)}</strong> &bull; ${esc(fmtTs(f.start_epoch_s || f.filename))}</span>
                        <div class="d-flex gap-1">
                            ${tr?.engine ? `<span class="badge bg-secondary">${esc(tr.engine)}</span>` : ''}
                            ${f.artifact_urls?.transcript_txt ? `<a href="${esc(f.artifact_urls.transcript_txt)}" target="_blank" class="btn btn-outline-success btn-sm py-0 px-2" style="font-size:0.72rem;">.transcript.txt</a>` : ''}
                        </div>
                    </div>
                    <div class="card-body p-2 px-3 small">
                        ${spkBadges ? `<div class="mb-2">${spkBadges}</div>` : ''}
                        ${lblBadges ? `<div class="mb-2">${lblBadges}</div>` : ''}
                        ${segRows ? `<div class="mb-2" style="max-height:220px;overflow-y:auto;">${segRows}</div>` : ''}
                        ${tr?.full_text ? `<pre class="mb-0" style="max-height:180px;font-size:0.74rem;">${esc(tr.full_text)}</pre>` : '<div class="text-muted">No speech text transcribed for this recording.</div>'}
                    </div>
                </div>`;
        }).filter(Boolean).join('');

        if (blocks) return blocks;
        return `
            <div class="text-center py-4 small text-muted">
                <i class="bi bi-chat-square-text fs-2 d-block mb-2"></i>
                No saved transcripts found yet for the selected recording(s).
                <div class="mt-2">
                    <a href="${esc(bundle.links.selective)}" class="btn btn-danger btn-sm fw-semibold">
                        <i class="bi bi-mic-fill me-1"></i>Generate Merged Audio &amp; Transcript in Selective Studio
                    </a>
                </div>
            </div>`;
    }

    function renderDrawerExportsTab(bundle) {
        const ex = bundle.exports || {};
        const card = (title, icon, items) => {
            const btns = items.filter(it => it.url).map(it =>
                `<a href="${esc(it.url)}" class="btn ${it.cls || 'btn-outline-dark'} btn-sm text-start d-flex justify-content-between align-items-center">
                    <span><i class="bi ${it.icon || 'bi-download'} me-2"></i>${esc(it.label)}</span>
                    <span class="badge bg-secondary bg-opacity-25 text-reset">${esc(it.ext || '')}</span>
                </a>`
            ).join('');
            return `
                <div class="col-md-4">
                    <div class="card border h-100">
                        <div class="card-header py-1 px-3 bg-dark text-white small fw-bold"><i class="bi ${icon} me-1"></i>${esc(title)}</div>
                        <div class="card-body p-2 d-flex flex-column gap-2">${btns || '<span class="small text-muted">Not available for this selection.</span>'}</div>
                    </div>
                </div>`;
        };
        return `
            <div class="row g-3 mb-3">
                ${card('Audio & Raw Packets', 'bi-file-earmark-music', [
                    { label: 'Download 16-bit WAV', url: ex.wav_single, ext: '.wav', cls: 'btn-primary' },
                    { label: 'Download Raw RedVox Packet', url: ex.rdvxm_single, ext: '.rdvxm', cls: 'btn-outline-dark' },
                    { label: 'Merged Continuous WAV', url: ex.wav_merged, ext: '.wav', cls: 'btn-success' },
                    { label: 'All Extracted WAVs (ZIP)', url: ex.zip_wav, ext: '.zip', cls: 'btn-outline-primary' },
                    { label: 'Both WAVs + Raw Packets', url: ex.zip_both, ext: '.zip', cls: 'btn-outline-danger' },
                    { label: 'Raw Packets Only (ZIP)', url: ex.zip_raw, ext: '.zip', cls: 'btn-outline-secondary' },
                ])}
                ${card('Tabular Data (RedPandas)', 'bi-table', [
                    { label: 'Master Table CSV', url: ex.csv, ext: '.csv', cls: 'btn-outline-dark' },
                    { label: 'Master Table Excel', url: ex.xlsx, ext: '.xlsx', cls: 'btn-outline-success' },
                    { label: 'Master Table Parquet', url: ex.parquet, ext: '.parquet', cls: 'btn-outline-info' },
                    { label: 'Master Table JSON', url: ex.json, ext: '.json', cls: 'btn-outline-warning' },
                ])}
                ${card('Reports, GIS & Bundles', 'bi-file-earmark-pdf', [
                    { label: 'Holistic PDF Report', url: ex.pdf, ext: '.pdf', cls: 'btn-danger' },
                    { label: 'Full Holistic ZIP64 Bundle', url: ex.bundle_zip, ext: '.zip', cls: 'btn-outline-success' },
                    { label: 'Google Earth KML Export', url: ex.kml, ext: '.kml', cls: 'btn-outline-primary' },
                ])}
            </div>
            <div class="alert alert-light border small mb-0">
                <i class="bi bi-info-circle text-info me-1"></i>
                Need high-DPI per-chart PNGs, a combined collage PNG, or an AI-summarized custom PDF template?
                <a href="${esc(bundle.links.analysis)}" class="fw-semibold">Open this selection in Signal Analysis &rarr;</a>
            </div>`;
    }

    async function loadDrawerAnalysisPlots(bundle) {
        const statusEl = document.getElementById('rvDrawerPlotStatus');
        const gridEl = document.getElementById('rvDrawerPlotsGrid');
        const badgeEl = document.getElementById('rvDrawerAnalysisBadges');
        if (!statusEl || !gridEl) return;

        const reqParams = bundle.analysis_preview_params || {};
        if (!reqParams.file_ids?.length && !reqParams.packet_ids?.length && !reqParams.sample) {
            statusEl.textContent = 'No analyzable packet path available for interactive plots.';
            return;
        }
        try {
            if (!activeAnalysis) {
                const res = await fetch('/api/analysis/interactive/', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ...reqParams, max_files: 4 }),
                });
                const data = await res.json();
                if (!data.success || !data.files || !data.files.length) {
                    statusEl.textContent = data.message || data.error || 'Unable to compute interactive plots for this selection.';
                    return;
                }
                activeAnalysis = data;
            }
            const Plotly = await ensurePlotly();
            if (!document.getElementById('rvPlotWf')) return; // user switched tabs

            const files = activeAnalysis.files;
            const dark = isDark();
            const bg = dark ? '#0b1120' : '#0f172a';
            const fg = '#e2e8f0';
            const grid = '#1e293b';
            const baseLayout = (title, xl, yl) => ({
                title: { text: title, font: { size: 12, color: '#f8fafc' }, x: 0.01 },
                paper_bgcolor: bg, plot_bgcolor: bg, font: { color: fg, size: 10 },
                margin: { l: 48, r: 14, t: 30, b: 34 },
                xaxis: { title: xl, gridcolor: grid, zerolinecolor: grid },
                yaxis: { title: yl, gridcolor: grid, zerolinecolor: grid },
                legend: { orientation: 'h', y: 1.18, font: { size: 9 } },
            });
            const cfg = { responsive: true, displaylogo: false };

            statusEl.classList.add('d-none');
            gridEl.classList.remove('d-none');

            // Badges for ENF & 3D orientation
            if (badgeEl && files[0]?.metadata) {
                const m0 = files[0].metadata;
                const chips = [];
                if (m0.enf_mean_hz) chips.push(`<span class="badge bg-warning text-dark">ENF ${fmtNum(m0.enf_mean_hz, 3)} Hz</span>`);
                if (m0.device_placement && !String(m0.device_placement).includes('Unavailable')) {
                    chips.push(`<span class="badge bg-info text-dark">Pose: ${esc(m0.device_placement)}</span>`);
                }
                badgeEl.innerHTML = chips.join('');
            }

            // 1. Waveform
            const wfTraces = files.filter(f => f.waveform?.t?.length).map((f, i) => ({
                x: f.waveform.t, y: f.waveform.y,
                name: `${f.metadata?.station_id || ''} ${f.filename}`.slice(0, 32),
                type: 'scatter', mode: 'lines',
                line: { color: f.metadata?.device_color || TRACE_PALETTE[i % TRACE_PALETTE.length], width: 1.1 },
            }));
            Plotly.newPlot('rvPlotWf', wfTraces, baseLayout('Audio Waveform (Zoom / Pan)', 'Time (s)', 'Amplitude'), cfg);

            // 2. FFT
            const fftTraces = files.filter(f => f.fft?.freq_hz?.length).map((f, i) => ({
                x: f.fft.freq_hz, y: f.fft.magnitude_db,
                name: `${f.filename.slice(0, 18)} (${f.fft.peak_freq_hz} Hz)`,
                type: 'scatter', mode: 'lines',
                line: { color: f.metadata?.device_color || TRACE_PALETTE[i % TRACE_PALETTE.length], width: 1.1 },
            }));
            Plotly.newPlot('rvPlotFft', fftTraces, baseLayout('FFT Spectrum (dB)', 'Frequency (Hz)', 'Magnitude (dB)'), cfg);

            // 3. 2D Spectrogram (primary)
            const sp = files[0].spectrogram || {};
            if (sp.z_db?.length) {
                Plotly.newPlot('rvPlotSpec', [{
                    type: 'heatmap', x: sp.t, y: sp.f, z: sp.z_db, colorscale: 'Viridis',
                    colorbar: { title: 'dB', thickness: 10, tickfont: { size: 9, color: fg } },
                }], baseLayout(`Spectrogram — ${files[0].filename.slice(0, 24)}`, 'Time (s)', 'Freq (Hz)'), cfg);
            } else {
                document.getElementById('rvPlotSpec').innerHTML = '<div class="text-muted small text-center pt-5">Spectrogram unavailable</div>';
            }

            // 4. First auxiliary sensor if present
            const aux = (files[0].sensors || []).find(s => s.series && s.series.length);
            const auxWrap = document.getElementById('rvPlotSensorWrap');
            if (aux && auxWrap) {
                auxWrap.classList.remove('d-none');
                const sTraces = aux.series.map((tr, i) => ({
                    x: tr.t, y: tr.y, name: tr.name, type: 'scatter', mode: 'lines',
                    line: { color: TRACE_PALETTE[i % TRACE_PALETTE.length], width: 1.2 },
                }));
                Plotly.newPlot('rvPlotSensor', sTraces, baseLayout(`${aux.sensor_name} (${aux.unit || ''})`, 'Time (s)', aux.unit || 'Value'), cfg);
            }
        } catch (err) {
            if (statusEl) statusEl.textContent = 'Could not load interactive charts: ' + (err.message || err);
        }
    }

    function renderDrawerBody() {
        const body = document.getElementById('rvDrawerBody');
        const titleEl = document.getElementById('rvDrawerTitle');
        const badgeEl = document.getElementById('rvDrawerMetaBadge');
        if (!body || !activeBundle) return;

        titleEl.textContent = activeBundle.label || 'RedVox File Explorer';
        badgeEl.textContent = `${activeBundle.total_matched || 0} file(s) • ${fmtDur(activeBundle.total_duration_s)}`;
        renderDrawerHandoff(activeBundle.links, activeBundle);

        if (activeBundle.empty || !(activeBundle.files || []).length) {
            body.innerHTML = `
                <div class="text-center py-5 text-muted">
                    <i class="bi bi-inbox fs-1 d-block mb-2"></i>
                    <h6>No matching RedVox recordings found</h6>
                    <p class="small mb-3">Extract files from a connected Android/iOS device on <a href="/devices/">USB / Phone Sync</a>, import a local folder, or sync from <a href="/cloud/">Cloud Connect</a>.</p>
                </div>`;
            return;
        }

        const tabs = [
            ['viz', 'bi-soundwave', 'Visualisations & Audio'],
            ['table', 'bi-table', `Tabular Data & Sensors (${activeBundle.files.length})`],
            ['transcript', 'bi-chat-square-text', 'Transcript & Sound Labels'],
            ['exports', 'bi-download', 'Exports & Artifacts'],
        ];
        const navHtml = `
            <ul class="nav nav-pills nav-sm gap-1 mb-3">
                ${tabs.map(([k, ic, lbl]) => `
                    <li class="nav-item">
                        <button type="button" class="nav-link py-1 px-3 small fw-semibold ${activeDrawerTab === k ? 'active bg-danger text-white' : ''}" data-rv-dtab="${k}">
                            <i class="bi ${ic} me-1"></i>${lbl}
                        </button>
                    </li>
                `).join('')}
            </ul>`;

        let paneHtml = '';
        if (activeDrawerTab === 'viz') paneHtml = renderDrawerVizTab(activeBundle);
        else if (activeDrawerTab === 'table') paneHtml = renderDrawerTableTab(activeBundle);
        else if (activeDrawerTab === 'transcript') paneHtml = renderDrawerTranscriptTab(activeBundle);
        else paneHtml = renderDrawerExportsTab(activeBundle);

        body.innerHTML = navHtml + paneHtml;

        body.querySelectorAll('[data-rv-dtab]').forEach(btn => {
            btn.addEventListener('click', () => {
                activeDrawerTab = btn.getAttribute('data-rv-dtab');
                renderDrawerBody();
            });
        });
        body.querySelectorAll('.rv-drawer-focus-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.preventDefault();
                const idx = Number(btn.getAttribute('data-idx'));
                const f = activeBundle.files[idx];
                if (!f) return;
                openFiles({
                    file_id: f.file_id || undefined,
                    packet_id: f.packet_id || undefined,
                    filename: f.filename,
                    initialTab: activeDrawerTab,
                });
            });
        });

        activeAudioEl = document.getElementById('rvDrawerAudio');
        if (activeDrawerTab === 'viz') {
            loadDrawerAnalysisPlots(activeBundle);
        }
    }

    async function openFiles(opts = {}) {
        injectModalsAndChrome();
        const modalEl = document.getElementById('rvWorkspaceDrawerModal');
        const body = document.getElementById('rvDrawerBody');
        const titleEl = document.getElementById('rvDrawerTitle');
        if (!modalEl || !body) return;

        activeDrawerTab = opts.initialTab || 'viz';
        activeBundle = null;
        activeAnalysis = null;
        titleEl.textContent = opts.title || opts.filename || 'Loading RedVox recording(s)...';
        document.getElementById('rvDrawerMetaBadge').textContent = '';
        document.getElementById('rvDrawerHandoffBar').innerHTML = '';
        body.innerHTML = `
            <div class="text-center py-5 text-muted">
                <div class="spinner-border text-danger mb-2" role="status"></div>
                <div class="small">Loading recording(s), waveforms, tabular sensor data &amp; exports...</div>
            </div>`;

        if (window.bootstrap && window.bootstrap.Modal) {
            drawerModalInstance = window.bootstrap.Modal.getOrCreateInstance(modalEl);
            drawerModalInstance.show();
        }

        try {
            const q = buildQuery(opts);
            const res = await fetch('/api/workspace/inspect_bundle/?' + q.toString(), { cache: 'no-store' });
            const data = await res.json();
            if (!res.ok || !data.success) {
                body.innerHTML = `<div class="alert alert-danger small">${esc(data.error || 'Failed to load selection.')}</div>`;
                return;
            }
            activeBundle = data;
            if (!data.empty) {
                setSelection({
                    file_ids: data.file_ids,
                    packet_ids: data.packet_ids,
                    stations: data.stations,
                    date: data.date_range?.start_iso ? data.date_range.start_iso.slice(0, 10) : '',
                    label: data.label,
                });
            }
            renderDrawerBody();
        } catch (err) {
            body.innerHTML = `<div class="alert alert-danger small">Network error: ${esc(err.message || err)}</div>`;
        }
    }

    // -------------------------------------------------------------------------
    // Quick Library Browser Modal
    // -------------------------------------------------------------------------

    function renderQuickBrowser(snap, filterText = '') {
        const body = document.getElementById('rvQuickBrowserBody');
        if (!body) return;
        const files = snap?.recent_files || [];
        const devices = snap?.devices || [];
        const dates = snap?.dates_available || [];
        const q = filterText.trim().toLowerCase();
        const filtered = q
            ? files.filter(f =>
                `${f.filename} ${f.device_display_name} ${f.station_id} ${f.date} ${f.source}`.toLowerCase().includes(q)
            )
            : files;

        const keyOf = (f) => f.file_id ? `f:${f.file_id}` : `p:${f.packet_id}`;

        body.innerHTML = `
            <div class="row g-2 align-items-center mb-3">
                <div class="col-md-5">
                    <input type="text" id="rvQbSearch" class="form-control form-control-sm" value="${esc(filterText)}" placeholder="Filter by filename, device name, station ID, or date...">
                </div>
                <div class="col-md-7 d-flex flex-wrap gap-1 justify-content-md-end">
                    <button type="button" class="btn btn-danger btn-sm fw-semibold" id="rvQbOpenSelected" ${browserSelectedKeys.size ? '' : 'disabled'}>
                        <i class="bi bi-bar-chart-line me-1"></i>Open Selected (${browserSelectedKeys.size})
                    </button>
                    <button type="button" class="btn btn-outline-primary btn-sm" id="rvQbSelectAll">Select All (${filtered.length})</button>
                    <button type="button" class="btn btn-outline-secondary btn-sm" id="rvQbClearSel">Clear</button>
                    <button type="button" class="btn btn-outline-info btn-sm" id="rvQbRefresh"><i class="bi bi-arrow-clockwise me-1"></i>Refresh</button>
                </div>
            </div>
            ${dates.length ? `
                <div class="mb-2 d-flex flex-wrap align-items-center gap-1">
                    <span class="text-muted fw-bold me-1" style="font-size:0.7rem;">DATES:</span>
                    ${dates.slice(0, 14).map(d => `
                        <button type="button" class="btn btn-outline-dark btn-sm py-0 px-2 rv-qb-date-btn" data-date="${esc(d.date)}" style="font-size:0.72rem;">
                            ${esc(d.date)} <span class="badge bg-info text-dark ms-1">${d.count}</span>
                        </button>
                    `).join('')}
                </div>` : ''}
            ${devices.length ? `
                <div class="mb-3 d-flex flex-wrap align-items-center gap-1">
                    <span class="text-muted fw-bold me-1" style="font-size:0.7rem;">DEVICES:</span>
                    ${devices.map(dv => `
                        <span class="badge d-inline-flex align-items-center gap-1" style="background:${esc(dv.color_hex)};color:#fff;">
                            <i class="bi ${dv.platform === 'ios' ? 'bi-apple' : 'bi-android2'}"></i>
                            ${esc(dv.display_name)} (${dv.packet_count || 0})
                        </span>
                    `).join('')}
                </div>` : ''}
            <div class="table-responsive" style="max-height: 440px;">
                <table class="table table-sm table-hover mb-0" style="font-size:0.78rem;">
                    <thead class="table-light sticky-top">
                        <tr>
                            <th style="width:30px;"></th>
                            <th>Filename (click to open)</th>
                            <th>Device</th>
                            <th>Station</th>
                            <th>Timestamp</th>
                            <th>Dur</th>
                            <th>Rate</th>
                            <th>Quick Open</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${filtered.length ? filtered.map(f => {
                            const k = keyOf(f);
                            const chk = browserSelectedKeys.has(k) ? 'checked' : '';
                            return `
                            <tr>
                                <td><input type="checkbox" class="form-check-input rv-qb-chk" data-key="${esc(k)}" ${chk}></td>
                                <td class="font-monospace text-start-force">
                                    <a href="#" class="rv-file-link rv-qb-open-one" data-fid="${esc(f.file_id)}" data-pid="${esc(f.packet_id ?? '')}" data-fn="${esc(f.filename)}">
                                        <i class="bi bi-file-earmark-music text-info me-1"></i>${esc(f.filename)}
                                    </a>
                                </td>
                                <td><span class="badge" style="background:${esc(f.device_color)};color:#fff;">${esc(f.device_display_name)}</span></td>
                                <td class="font-monospace">${esc(f.station_id)}</td>
                                <td class="font-monospace" style="font-size:0.73rem;">${esc(fmtTs(f.start_epoch_s || f.filename))}</td>
                                <td>${fmtDur(f.duration_s)}</td>
                                <td>${esc(f.sample_rate_hz)} Hz</td>
                                <td>
                                    <div class="btn-group btn-group-sm">
                                        <a href="${esc(f.links.analysis)}" class="btn btn-outline-danger py-0 px-1" title="Signal Analysis"><i class="bi bi-graph-up"></i></a>
                                        <a href="${esc(f.links.nextgen)}" class="btn btn-outline-info py-0 px-1" title="Audio Studio"><i class="bi bi-play-fill"></i></a>
                                        ${f.download_wav_url ? `<a href="${esc(f.download_wav_url)}" class="btn btn-outline-primary py-0 px-1" title="Download WAV"><i class="bi bi-download"></i></a>` : ''}
                                    </div>
                                </td>
                            </tr>`;
                        }).join('') : `<tr><td colspan="8" class="text-muted py-4">No RedVox recordings found. Extract from a phone on <a href="/devices/">USB / Phone Sync</a> or sync from <a href="/cloud/">Cloud Connect</a>.</td></tr>`}
                    </tbody>
                </table>
            </div>`;

        body.querySelector('#rvQbSearch')?.addEventListener('input', (e) => {
            renderQuickBrowser(snap, e.target.value);
            const el = document.getElementById('rvQbSearch');
            if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
        });
        body.querySelectorAll('.rv-qb-chk').forEach(chk => {
            chk.addEventListener('change', () => {
                const k = chk.getAttribute('data-key');
                if (chk.checked) browserSelectedKeys.add(k); else browserSelectedKeys.delete(k);
                const btn = document.getElementById('rvQbOpenSelected');
                if (btn) {
                    btn.disabled = browserSelectedKeys.size === 0;
                    btn.innerHTML = `<i class="bi bi-bar-chart-line me-1"></i>Open Selected (${browserSelectedKeys.size})`;
                }
            });
        });
        body.querySelector('#rvQbSelectAll')?.addEventListener('click', () => {
            filtered.forEach(f => browserSelectedKeys.add(keyOf(f)));
            renderQuickBrowser(snap, filterText);
        });
        body.querySelector('#rvQbClearSel')?.addEventListener('click', () => {
            browserSelectedKeys.clear();
            renderQuickBrowser(snap, filterText);
        });
        body.querySelector('#rvQbRefresh')?.addEventListener('click', async () => {
            const fresh = await fetchState({ refresh: true, limit: 150 });
            if (fresh && fresh.success) {
                lastSnapshot = fresh;
                updateNavFilesPill(fresh);
                renderQuickBrowser(fresh, filterText);
            }
        });
        body.querySelector('#rvQbOpenSelected')?.addEventListener('click', () => {
            const fids = [], pids = [];
            browserSelectedKeys.forEach(k => {
                if (k.startsWith('f:')) fids.push(k.slice(2));
                else if (k.startsWith('p:')) pids.push(k.slice(2));
            });
            browserModalInstance?.hide();
            openFiles({ file_ids: fids, packet_ids: pids });
        });
        body.querySelectorAll('.rv-qb-date-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const d = btn.getAttribute('data-date');
                browserModalInstance?.hide();
                openFiles({ date: d, title: `All recordings on ${d}` });
            });
        });
        body.querySelectorAll('.rv-qb-open-one').forEach(a => {
            a.addEventListener('click', (e) => {
                e.preventDefault();
                browserModalInstance?.hide();
                openFiles({
                    file_id: a.getAttribute('data-fid') || undefined,
                    packet_id: a.getAttribute('data-pid') || undefined,
                    filename: a.getAttribute('data-fn') || undefined,
                });
            });
        });
    }

    async function openQuickBrowser() {
        injectModalsAndChrome();
        const modalEl = document.getElementById('rvQuickBrowserModal');
        const body = document.getElementById('rvQuickBrowserBody');
        if (!modalEl || !body) return;
        browserSelectedKeys.clear();
        body.innerHTML = '<div class="text-center py-4 text-muted"><div class="spinner-border spinner-border-sm text-info me-2"></div>Loading indexed recordings...</div>';
        if (window.bootstrap && window.bootstrap.Modal) {
            browserModalInstance = window.bootstrap.Modal.getOrCreateInstance(modalEl);
            browserModalInstance.show();
        }
        const snap = await fetchState({ limit: 150 });
        if (snap && snap.success) {
            lastSnapshot = snap;
            updateNavFilesPill(snap);
            renderQuickBrowser(snap, '');
        } else {
            body.innerHTML = '<div class="alert alert-warning small">Could not load workspace library.</div>';
        }
    }

    // -------------------------------------------------------------------------
    // Global Click Delegation for `[data-rv-open-file]`
    // -------------------------------------------------------------------------

    document.addEventListener('click', (ev) => {
        const el = ev.target && ev.target.closest ? ev.target.closest('[data-rv-open-file]') : null;
        if (!el) return;
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
        ev.preventDefault();
        ev.stopPropagation();
        openFiles({
            file_id: el.getAttribute('data-rv-file-id') || undefined,
            file_ids: el.getAttribute('data-rv-file-ids') || undefined,
            packet_id: el.getAttribute('data-rv-packet-id') || undefined,
            packet_ids: el.getAttribute('data-rv-packet-ids') || undefined,
            extracted_id: el.getAttribute('data-rv-extracted-id') || undefined,
            sample: el.getAttribute('data-rv-sample') || undefined,
            filename: el.getAttribute('data-rv-filename') || undefined,
            stations: el.getAttribute('data-rv-stations') || undefined,
            date: el.getAttribute('data-rv-date') || undefined,
            title: el.getAttribute('data-rv-title') || undefined,
            initialTab: el.getAttribute('data-rv-tab') || 'viz',
        });
    });

    // Boot
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            injectModalsAndChrome();
            startPolling();
        });
    } else {
        injectModalsAndChrome();
        startPolling();
    }

    window.RedVoxWorkspace = {
        openFiles,
        openQuickBrowser,
        fetchState,
        notifyDataUpdated,
        setSelection,
        getSelection,
        clearSelection,
        resolveUrlParams,
        buildNavUrl,
        navigateWithSelection,
        syncBatchBar,
        getLastSnapshot: () => lastSnapshot,
        getRevision: () => lastRevision,
    };
    window.dispatchEvent(new CustomEvent('redvox-workspace-ready'));
})();
