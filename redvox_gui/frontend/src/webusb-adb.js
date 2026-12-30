/**
 * RedVox Zero-Install Browser WebUSB ADB Engine (powered by Tango ADB / @yume-chan/adb).
 *
 * Compiled directly into Django's own static assets so users accessing RedVox via Railway
 * HTTPS or Docker Hub (`http://localhost:8000`) can plug in one or more Android phones in
 * Chrome / Edge / Brave and extract `.rdvxm` / `.rdvxz` recordings with ZERO separate `adb`
 * installation on their laptop.
 *
 * Security & Reliability:
 *  - RSA key pair is generated via Web Crypto and persisted in IndexedDB (authorize once).
 *  - Pre-checks `/api/devices/check_hashes/` BEFORE pulling files over USB.
 *  - Skips actively recording files modified within `minFileAgeSeconds`.
 *  - Streams files strictly matching `.rdvxm` / `.rdvxz` (never touches app prefs/cache).
 *  - Copy-only by default; deletes a remote file ONLY when `deleteAfterVerify === true` AND
 *    the server explicitly confirms `safe_to_delete_remote === true` with matching SHA-256 & size.
 */

import { Adb, AdbDaemonTransport, LinuxFileType } from '@yume-chan/adb';
import AdbWebCredentialStore from '@yume-chan/adb-credential-web';
import {
  AdbDaemonWebUsbDevice,
  AdbDaemonWebUsbDeviceManager,
} from '@yume-chan/adb-daemon-webusb';

const DEFAULT_ANDROID_ROOTS = [
  '/sdcard/Android/data/io.redvox.InfraSoundRecorder/files',
  '/sdcard/Android/data/io.redvox.InfraSoundRecorder',
  '/sdcard/Download/RedVox',
];

const DEFAULT_REDVOX_PACKAGES = ['io.redvox.infrasoundrecorder', 'io.redvox.'];
const LOCAL_BRIDGE_BASE = 'http://127.0.0.1:8765';

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchQuiet(url, opts = {}, timeoutMs = 1500) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...opts, signal: ctrl.signal });
  } catch {
    return null;
  } finally {
    clearTimeout(t);
  }
}

async function silentlyReleaseLocalAdb(pauseSeconds = 120) {
  // Silently ask BOTH the active Django server (when local) AND any local host bridge
  // on 127.0.0.1:8765 to pause ADB tracking and run `adb kill-server` so Chrome WebUSB
  // can claim the USB interface with ZERO user intervention or error banner.
  await Promise.allSettled([
    fetchQuiet(
      '/api/devices/adb/release/',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pause_seconds: pauseSeconds }),
      },
      2500
    ),
    fetchQuiet(
      `${LOCAL_BRIDGE_BASE}/release-adb`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pause_seconds: pauseSeconds }),
      },
      900
    ),
  ]);
}

async function silentlyResumeLocalAdb() {
  await fetchQuiet(
    '/api/devices/adb/resume/',
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' },
    1500
  );
}

async function silentlyDelegateToLocalAdb(serial, deleteAfterVerify = false) {
  // Fallback 1: Active Django server's own bundled ADB (when running locally / Linux Docker USB)
  const srvResp = await fetchQuiet(
    '/api/devices/one_click_extract/',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        serial: serial || undefined,
        delete_after_verified_pull: Boolean(deleteAfterVerify),
      }),
    },
    180000
  );
  if (srvResp && srvResp.ok) {
    const data = await srvResp.json().catch(() => null);
    if (data && data.server_adb_usb_capable) {
      const perDev = Array.isArray(data.per_device) ? data.per_device : [];
      // FORENSIC STRICTNESS: Never fall back to another device's [0] entry when a specific
      // serial was requested! Cross-device substitution must NEVER happen.
      const matched = serial
        ? perDev.find((d) => d.serial === serial || d.device_uid === `android:${serial}`)
        : perDev[0];
      if (matched) {
        return {
          delegated: true,
          transport: 'server_adb',
          serial: matched.serial || serial || '',
          manufacturer: matched.manufacturer || '',
          model: matched.display_label || matched.model || 'Android Device',
          os_version: 'Android',
          discovered: matched.discovered || 0,
          pulled: matched.pulled || 0,
          ingested: matched.ingested || 0,
          skipped_duplicate: matched.skipped_duplicate || 0,
          skipped_active: matched.skipped_active || 0,
          deleted_remote: matched.deleted_remote || 0,
          failed: matched.failed || 0,
          skipped_no_redvox: Boolean(matched.skipped_no_redvox),
          errors: matched.errors || [],
          per_device: perDev,
        };
      }
    }
  }

  // Fallback 2: Local laptop RedVox Auto-Launch / USB Bridge helper on 127.0.0.1:8765 (works even from Railway HTTPS!)
  const brResp = await fetchQuiet(
    `${LOCAL_BRIDGE_BASE}/sync`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        serial: serial || undefined,
        server_url: window.location.origin,
        delete_after_verify: Boolean(deleteAfterVerify),
      }),
    },
    180000
  );
  if (brResp && brResp.ok) {
    const bd = await brResp.json().catch(() => null);
    const brPerDev = Array.isArray(bd?.per_device) ? bd.per_device : [];
    const brMatched = serial
      ? brPerDev.find((d) => d.serial === serial || d.device_uid === `android:${serial}`)
      : brPerDev[0];
    // Only treat bridge delegation as successful when the actual requested device was seen & matched!
    if (bd && bd.success && brMatched) {
      return {
        delegated: true,
        transport: 'local_host_bridge',
        serial: brMatched.serial || serial || '',
        manufacturer: brMatched.manufacturer || '',
        model: brMatched.display_label || bd.model || 'Android Device',
        os_version: 'Android',
        discovered: brMatched.discovered || bd.discovered || 0,
        pulled: brMatched.pulled || bd.pulled || 0,
        ingested: brMatched.ingested || bd.ingested || 0,
        skipped_duplicate: brMatched.skipped_duplicate || bd.skipped_duplicate || 0,
        skipped_active: brMatched.skipped_active || bd.skipped_active || 0,
        deleted_remote: brMatched.deleted_remote || bd.deleted_remote || 0,
        failed: brMatched.failed || bd.failed || 0,
        errors: brMatched.errors || bd.errors || [],
        per_device: brPerDev,
      };
    }
  }
  return null;
}

async function checkRedvoxInstalledWebUsb(adb, patterns = DEFAULT_REDVOX_PACKAGES) {
  try {
    const out = await adb.subprocess.noneProtocol.spawnWaitText(['pm', 'list', 'packages']);
    const lowPats = (patterns || DEFAULT_REDVOX_PACKAGES).map((p) => String(p || '').trim().toLowerCase()).filter(Boolean);
    const matched = [];
    for (const rawLine of String(out || '').split(/\r?\n/)) {
      const line = rawLine.trim();
      const pkg = line.startsWith('package:') ? line.slice(8).trim() : line;
      if (!pkg) continue;
      const low = pkg.toLowerCase();
      if (lowPats.some((pat) => low === pat || low.startsWith(pat))) {
        matched.push(pkg);
      }
    }
    return { installed: matched.length > 0, packages: matched };
  } catch {
    return { installed: null, packages: [] };
  }
}

const credentialStore = new AdbWebCredentialStore('RedVox SDK GUI');

function isSupported() {
  return Boolean(
    typeof navigator !== 'undefined' &&
      'usb' in navigator &&
      AdbDaemonWebUsbDeviceManager.BROWSER
  );
}

function isPacketName(name, includeRdvxz = true) {
  const low = (name || '').toLowerCase();
  return low.endsWith('.rdvxm') || (includeRdvxz && low.endsWith('.rdvxz'));
}

function toNumber(val) {
  if (typeof val === 'bigint') return Number(val);
  return Number(val || 0);
}

function normalizeJoin(base, child) {
  return `${base.replace(/\/+$/, '')}/${child.replace(/^\/+/, '')}`;
}

function stripBase(fullPath, baseRoot) {
  const fp = (fullPath || '').replace(/\\/g, '/');
  const br = (baseRoot || '').replace(/\\/g, '/').replace(/\/+$/, '');
  if (br && fp.startsWith(br + '/')) return fp.slice(br.length + 1);
  return fp.replace(/^\/+/, '');
}

async function sha256Hex(uint8Array) {
  if (!crypto?.subtle) return '';
  const digest = await crypto.subtle.digest('SHA-256', uint8Array);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

async function readStreamToUint8Array(readable) {
  const reader = readable.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        total += value.byteLength;
      }
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged;
}

async function walkRemotePackets(sync, roots, includeRdvxz, maxDepth = 6) {
  const seen = new Map();
  const ordered = [...roots]
    .map((r) => String(r || '').trim().replace(/\/+$/, ''))
    .filter((r) => r.startsWith('/'))
    .sort((a, b) => b.length - a.length);

  async function recurse(dirPath, baseRoot, depth) {
    if (depth > maxDepth) return;
    let entries = [];
    try {
      entries = await sync.readdir(dirPath);
    } catch {
      return;
    }
    for (const entry of entries) {
      if (!entry || entry.name === '.' || entry.name === '..') continue;
      const full = normalizeJoin(dirPath, entry.name);
      if (entry.type === LinuxFileType.Directory) {
        await recurse(full, baseRoot, depth + 1);
      } else if (
        (entry.type === LinuxFileType.File || entry.type === LinuxFileType.Link) &&
        isPacketName(entry.name, includeRdvxz)
      ) {
        if (!seen.has(full)) {
          seen.set(full, {
            remote_path: full,
            rel_path: stripBase(full, baseRoot),
            base_root: baseRoot,
            filename: entry.name,
            size_bytes: toNumber(entry.size),
            mtime_epoch: toNumber(entry.mtime),
          });
        }
      }
    }
  }

  for (const root of ordered) {
    await recurse(root, root, 0);
  }
  return Array.from(seen.values()).sort((a, b) =>
    a.remote_path.localeCompare(b.remote_path)
  );
}

class RedVoxWebUsbManager {
  constructor() {
    this.activeSyncs = new Set();
    this.observer = null;
    // Keep raw AdbDaemonWebUsbDevice instances strictly inside this non-reactive Map!
    // Vue 3 reactive() wraps objects stored in component state inside JS Proxies, which
    // breaks ES2022 private class fields (#raw / #serial) inside @yume-chan/adb with:
    //   "TypeError: Cannot read from private field"
    // By only returning plain JSON descriptors to callers and resolving raw handles from
    // this private Map by serial, Vue / React / any Proxy wrapper can NEVER break WebUSB.
    this._rawDevices = new Map();
  }

  _toPlainDescriptor(d) {
    if (!d) return null;
    const serial = String(d.serial || '');
    if (serial) {
      this._rawDevices.set(serial, d);
    }
    return {
      serial,
      name: String(d.name || d.raw?.productName || 'Android Device'),
      vendorId: d.raw?.vendorId ?? null,
      productId: d.raw?.productId ?? null,
    };
  }

  async _resolveRawDevice(pairedItemOrSerial) {
    const serial =
      typeof pairedItemOrSerial === 'string'
        ? pairedItemOrSerial.trim()
        : String(pairedItemOrSerial?.serial || '').trim();
    if (serial && this._rawDevices.has(serial)) {
      return this._rawDevices.get(serial);
    }
    // Refresh from WebUSB browser manager in case the page/device list re-enumerated
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (mgr) {
      const devs = await mgr.getDevices();
      for (const d of devs) {
        if (d?.serial) this._rawDevices.set(String(d.serial), d);
      }
      if (serial && this._rawDevices.has(serial)) {
        return this._rawDevices.get(serial);
      }
    }
    return null;
  }

  isSupported() {
    return isSupported();
  }

  async listPairedDevices() {
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (!mgr) return [];
    const devs = await mgr.getDevices();
    return devs.map((d) => this._toPlainDescriptor(d)).filter(Boolean);
  }

  async requestAndPairDevice() {
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (!mgr) {
      throw new Error(
        'WebUSB is not available in this browser. Open RedVox in Chrome, Edge, or Brave over HTTPS or localhost.'
      );
    }
    const dev = await mgr.requestDevice();
    if (!dev) return null;
    return this._toPlainDescriptor(dev);
  }

  async startObserving({ onChange, onAdded, onRemoved } = {}) {
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (!mgr || this.observer) return null;
    const observer = await mgr.trackDevices();
    observer.onListChange((list) => {
      const plain = list.map((d) => this._toPlainDescriptor(d)).filter(Boolean);
      if (onChange) onChange(plain);
    });
    observer.onDeviceAdd((added) => {
      const plain = added.map((d) => this._toPlainDescriptor(d)).filter(Boolean);
      if (onAdded) onAdded(plain);
    });
    observer.onDeviceRemove((removed) => {
      const plain = removed.map((d) => {
        const ser = String(d?.serial || '');
        if (ser) this._rawDevices.delete(ser);
        return { serial: ser, name: String(d?.name || 'Android Device') };
      });
      if (onRemoved) onRemoved(plain);
    });
    this.observer = observer;
    return observer;
  }

  stopObserving() {
    if (this.observer) {
      this.observer.stop();
      this.observer = null;
    }
  }

  async syncDevice(pairedItem, options = {}) {
    const usbDev = await this._resolveRawDevice(pairedItem);
    const reqSerial =
      typeof pairedItem === 'string'
        ? pairedItem.trim()
        : String(pairedItem?.serial || '').trim();
    if (!usbDev) {
      // If browser WebUSB handle is temporarily gone, silently try local ADB / bridge first
      const delegated = await silentlyDelegateToLocalAdb(reqSerial, Boolean(options?.deleteAfterVerify));
      if (delegated) return delegated;
      throw new Error('Selected USB device is no longer attached. Reconnect the cable and try again.');
    }
    const devSerial = String(usbDev.serial || reqSerial);
    const devName = String(usbDev.name || usbDev.raw?.productName || 'Android Device');
    if (this.activeSyncs.has(devSerial)) {
      return { skipped: true, reason: 'Sync already in progress for this device.' };
    }
    this.activeSyncs.add(devSerial);

    const {
      remotePaths = DEFAULT_ANDROID_ROOTS,
      includeRdvxz = true,
      minFileAgeSeconds = 25,
      deleteAfterVerify = false,
      requireRedvoxInstalled = true,
      redvoxPackages = DEFAULT_REDVOX_PACKAGES,
      onProgress = () => {},
    } = options;

    let adb = null;
    let sync = null;
    let releasedLocalAdb = false;
    const summary = {
      serial: devSerial,
      manufacturer: '',
      model: devName,
      os_version: 'Android',
      discovered: 0,
      pulled: 0,
      ingested: 0,
      skipped_duplicate: 0,
      skipped_active: 0,
      skipped_no_redvox: false,
      deleted_remote: 0,
      failed: 0,
      errors: [],
    };

    try {
      onProgress({
        phase: 'connecting',
        message: `Connecting to ${devName || devSerial} (tap "Allow USB debugging" on the phone if prompted)...`,
      });
      let connection = null;
      let lastConnectErr = null;
      for (let attempt = 0; attempt < 4; attempt++) {
        try {
          connection = await usbDev.connect();
          lastConnectErr = null;
          break;
        } catch (err) {
          lastConnectErr = err;
          const isBusy =
            err instanceof AdbDaemonWebUsbDevice.DeviceBusyError ||
            /claim|busy|in use|access denied/i.test(String(err));
          if (!isBusy) {
            throw err;
          }
          // Silently resolve USB interface contention in the background with ZERO error banner:
          // 1) Ask local Django server & local host bridge to pause watcher and run `adb kill-server`
          if (attempt === 0) {
            onProgress({
              phase: 'connecting',
              message: `Coordinating USB channel for ${devName || devSerial}...`,
            });
            await silentlyReleaseLocalAdb(150);
            releasedLocalAdb = true;
            await sleep(750);
          } else if (attempt === 1) {
            await sleep(1100);
          } else if (attempt === 2) {
            // If an external ADB process still holds the phone, silently hand off to
            // Server-Side ADB or the local laptop bridge so extraction completes in one click!
            onProgress({
              phase: 'connecting',
              message: `Routing ${devName || devSerial} via active local ADB channel...`,
            });
            const delegated = await silentlyDelegateToLocalAdb(devSerial, deleteAfterVerify);
            if (delegated) {
              releasedLocalAdb = false; // Server-side ADB is active and just completed
              onProgress({
                phase: 'done',
                message: `Synced ${delegated.model}: ${delegated.ingested} ingested, ${delegated.skipped_duplicate} duplicates skipped.`,
              });
              return delegated;
            }
            await silentlyReleaseLocalAdb(150);
            await sleep(1300);
          }
        }
      }
      if (!connection) {
        // Final silent delegation attempt before giving a gentle non-blocking status
        const delegated = await silentlyDelegateToLocalAdb(devSerial, deleteAfterVerify);
        if (delegated) {
          releasedLocalAdb = false;
          onProgress({
            phase: 'done',
            message: `Synced ${delegated.model}: ${delegated.ingested} ingested, ${delegated.skipped_duplicate} duplicates skipped.`,
          });
          return delegated;
        }
        throw lastConnectErr || new Error('Could not open USB connection to device.');
      }

      const transport = await AdbDaemonTransport.authenticate({
        serial: devSerial,
        connection,
        credentialStore,
      });
      adb = new Adb(transport);

      try {
        summary.manufacturer =
          (await adb.getProp('ro.product.manufacturer')).trim() ||
          (await adb.getProp('ro.product.brand')).trim();
        summary.model =
          (await adb.getProp('ro.product.model')).trim() ||
          (await adb.getProp('ro.product.vendor.marketname')).trim() ||
          summary.model;
        const rel = (await adb.getProp('ro.build.version.release')).trim();
        summary.os_version = rel ? `Android ${rel}` : 'Android';
      } catch {
        // Non-fatal; fallback to USB productName
      }

      if (requireRedvoxInstalled) {
        const rvChk = await checkRedvoxInstalledWebUsb(adb, redvoxPackages);
        if (rvChk.installed === false) {
          summary.skipped_no_redvox = true;
          onProgress({
            phase: 'done',
            message: `Skipped ${summary.model} (${devSerial}) — RedVox is not installed on this device.`,
          });
          return summary;
        }
      }

      const deviceUid = `android:${devSerial}`;
      onProgress({
        phase: 'scanning',
        message: `Scanning RedVox folders on ${summary.manufacturer} ${summary.model}...`,
      });

      sync = await adb.sync();
      const allEntries = await walkRemotePackets(sync, remotePaths, includeRdvxz);
      summary.discovered = allEntries.length;

      if (allEntries.length === 0) {
        onProgress({
          phase: 'done',
          message: `No .rdvxm${includeRdvxz ? '/.rdvxz' : ''} files found on ${summary.model}.`,
        });
        return summary;
      }

      const nowSec = Math.floor(Date.now() / 1000);
      const aged = [];
      for (const e of allEntries) {
        if (e.mtime_epoch > 0 && minFileAgeSeconds > 0 && nowSec - e.mtime_epoch < minFileAgeSeconds) {
          summary.skipped_active += 1;
        } else {
          aged.push(e);
        }
      }

      // Fast pre-transfer dedup check against server
      const chkResp = await fetch('/api/devices/check_hashes/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          device_uid: deviceUid,
          items: aged.map((e) => ({
            remote_path: e.remote_path,
            filename: e.filename,
            size_bytes: e.size_bytes,
            mtime_epoch: e.mtime_epoch,
          })),
        }),
      });
      const existingSet = new Set();
      if (chkResp.ok) {
        const chkData = await chkResp.json();
        for (const it of chkData.items || []) {
          if (it.exists) existingSet.add(it.remote_path);
        }
      }

      const toPull = aged.filter((e) => !existingSet.has(e.remote_path));
      summary.skipped_duplicate += aged.length - toPull.length;

      const deletedRemotePaths = [];
      for (let i = 0; i < toPull.length; i++) {
        const entry = toPull[i];
        onProgress({
          phase: 'transferring',
          current: i + 1,
          total: toPull.length,
          message: `Pulling & uploading ${i + 1}/${toPull.length}: ${entry.filename}`,
        });
        try {
          const bytes = await readStreamToUint8Array(sync.read(entry.remote_path));
          if (!bytes.byteLength || (entry.size_bytes > 0 && bytes.byteLength !== entry.size_bytes)) {
            throw new Error(`Size mismatch (got ${bytes.byteLength}, expected ${entry.size_bytes})`);
          }
          const localSha = await sha256Hex(bytes);
          const fd = new FormData();
          fd.append('platform', 'android');
          fd.append('serial', devSerial);
          fd.append('transport', 'webusb');
          fd.append('manufacturer', summary.manufacturer);
          fd.append('model', summary.model);
          fd.append('os_version', summary.os_version);
          fd.append('base_root', entry.base_root);
          fd.append('remote_paths', entry.remote_path);
          fd.append('remote_mtimes', String(entry.mtime_epoch || 0));
          fd.append('trigger', 'webusb');
          fd.append('files', new Blob([bytes], { type: 'application/octet-stream' }), entry.filename);

          const upResp = await fetch('/api/devices/upload/', { method: 'POST', body: fd });
          if (!upResp.ok) {
            throw new Error(`Server upload HTTP ${upResp.status}`);
          }
          const upData = await upResp.json();
          const fres = (upData.files && upData.files[0]) || {};
          summary.pulled += 1;
          if (fres.status === 'ingested') summary.ingested += 1;
          else if (fres.status === 'duplicate') summary.skipped_duplicate += 1;
          else {
            summary.failed += 1;
            summary.errors.push(`${entry.filename}: ${fres.error || 'Ingest failed'}`);
          }

          const verified =
            Boolean(fres.safe_to_delete_remote) &&
            fres.verified_size_bytes === bytes.byteLength &&
            (!localSha || fres.verified_sha256 === localSha);

          if (deleteAfterVerify && verified) {
            try {
              await adb.rm(entry.remote_path, { force: true });
              deletedRemotePaths.push(entry.remote_path);
              summary.deleted_remote += 1;
            } catch (rmErr) {
              summary.errors.push(`Delete failed for ${entry.filename}: ${rmErr.message || rmErr}`);
            }
          }
        } catch (fileErr) {
          summary.failed += 1;
          summary.errors.push(`${entry.filename}: ${fileErr.message || fileErr}`);
        }
      }

      if (deletedRemotePaths.length > 0) {
        await fetch('/api/devices/mark_deleted/', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ device_uid: deviceUid, remote_paths: deletedRemotePaths }),
        }).catch(() => {});
      }

      onProgress({
        phase: 'done',
        message: `Synced ${summary.model}: ${summary.ingested} ingested, ${summary.skipped_duplicate} duplicates skipped, ${summary.skipped_active} active skipped, ${summary.failed} failed.`,
      });
      return summary;
    } finally {
      if (sync) {
        await sync.dispose().catch(() => {});
      }
      if (adb) {
        await adb.close().catch(() => {});
      }
      if (releasedLocalAdb) {
        await silentlyResumeLocalAdb().catch(() => {});
      }
      this.activeSyncs.delete(devSerial);
    }
  }

  async probeLocalBridge() {
    const resp = await fetchQuiet(`${LOCAL_BRIDGE_BASE}/status`, { method: 'GET' }, 650);
    if (!resp || !resp.ok) return null;
    return resp.json().catch(() => null);
  }

  async syncViaLocalBridge(serial = '', deleteAfterVerify = false) {
    return silentlyDelegateToLocalAdb(serial, deleteAfterVerify);
  }
}

window.RedVoxWebUsbAdb = new RedVoxWebUsbManager();
window.dispatchEvent(new CustomEvent('redvox-webusb-ready'));
