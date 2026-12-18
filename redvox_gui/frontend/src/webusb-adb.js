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
  }

  isSupported() {
    return isSupported();
  }

  async listPairedDevices() {
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (!mgr) return [];
    const devs = await mgr.getDevices();
    return devs.map((d) => ({
      serial: d.serial,
      name: d.name || d.raw?.productName || 'Android Device',
      vendorId: d.raw?.vendorId,
      productId: d.raw?.productId,
      _device: d,
    }));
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
    return {
      serial: dev.serial,
      name: dev.name || dev.raw?.productName || 'Android Device',
      vendorId: dev.raw?.vendorId,
      productId: dev.raw?.productId,
      _device: dev,
    };
  }

  async startObserving({ onChange, onAdded, onRemoved } = {}) {
    const mgr = AdbDaemonWebUsbDeviceManager.BROWSER;
    if (!mgr || this.observer) return null;
    const observer = await mgr.trackDevices();
    observer.onListChange((list) => {
      if (onChange) {
        onChange(
          list.map((d) => ({
            serial: d.serial,
            name: d.name || d.raw?.productName || 'Android Device',
            _device: d,
          }))
        );
      }
    });
    observer.onDeviceAdd((added) => {
      if (onAdded) {
        onAdded(
          added.map((d) => ({
            serial: d.serial,
            name: d.name || d.raw?.productName || 'Android Device',
            _device: d,
          }))
        );
      }
    });
    observer.onDeviceRemove((removed) => {
      if (onRemoved) {
        onRemoved(removed.map((d) => ({ serial: d.serial, name: d.name })));
      }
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
    const usbDev = pairedItem?._device;
    if (!usbDev) throw new Error('Invalid paired WebUSB device handle.');
    if (this.activeSyncs.has(usbDev.serial)) {
      return { skipped: true, reason: 'Sync already in progress for this device.' };
    }
    this.activeSyncs.add(usbDev.serial);

    const {
      remotePaths = DEFAULT_ANDROID_ROOTS,
      includeRdvxz = true,
      minFileAgeSeconds = 25,
      deleteAfterVerify = false,
      onProgress = () => {},
    } = options;

    let adb = null;
    let sync = null;
    const summary = {
      serial: usbDev.serial,
      manufacturer: '',
      model: usbDev.name || 'Android',
      os_version: 'Android',
      discovered: 0,
      pulled: 0,
      ingested: 0,
      skipped_duplicate: 0,
      skipped_active: 0,
      deleted_remote: 0,
      failed: 0,
      errors: [],
    };

    try {
      onProgress({
        phase: 'connecting',
        message: `Connecting to ${usbDev.name || usbDev.serial} (tap "Allow USB debugging" on the phone if prompted)...`,
      });
      let connection;
      try {
        connection = await usbDev.connect();
      } catch (err) {
        if (err instanceof AdbDaemonWebUsbDevice.DeviceBusyError || /claim|busy/i.test(String(err))) {
          throw new Error(
            'USB interface is busy — another ADB server (such as local adb.exe) is holding this phone. ' +
              'Either use Server-Side ADB Sync above, or run "adb kill-server" once before connecting via Browser WebUSB.'
          );
        }
        throw err;
      }

      const transport = await AdbDaemonTransport.authenticate({
        serial: usbDev.serial,
        connection,
        credentialStore,
      });
      adb = new Adb(transport);

      try {
        summary.manufacturer = (await adb.getProp('ro.product.manufacturer')).trim();
        summary.model = (await adb.getProp('ro.product.model')).trim() || summary.model;
        const rel = (await adb.getProp('ro.build.version.release')).trim();
        summary.os_version = rel ? `Android ${rel}` : 'Android';
      } catch {
        // Non-fatal; fallback to USB productName
      }

      const deviceUid = `android:${usbDev.serial}`;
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
          fd.append('serial', usbDev.serial);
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
      this.activeSyncs.delete(usbDev.serial);
    }
  }
}

window.RedVoxWebUsbAdb = new RedVoxWebUsbManager();
window.dispatchEvent(new CustomEvent('redvox-webusb-ready'));
