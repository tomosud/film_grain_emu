// Film Grain Lab — physically-based film emulation (WebGPU)
// Sources: local video / image / YouTube (tab share + Element Capture)
// cache buster: index.html loads main.js with ?v=<timestamp>; pass it down
const __v = new URL(import.meta.url).searchParams.get('v') || Date.now();
const { SHADER_SRC } = await import(`./shaders.js?v=${__v}`);
const { FILM_STOCKS, PRINT_STOCKS, GAUGES, DEFAULTS } = await import(`./film.js?v=${__v}`);

'use strict';
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

// ---------------------------------------------------------------- state
const S = {
  ...DEFAULTS,
  zoom: 1, panX: 0, panY: 0,
  split: 0,
  showMode: 0, // 0 result, 1 original, 2 negative
  playing: false,
  srcKind: 'none', // none | video | image | capture
  frame: 0,
};

// ---------------------------------------------------------------- WebGPU
let device, ctx, pipeline, pipelineDev, pipelineGrain, shaderMod, uniformBuf, sampler, tileSampGPU, srcTex, devTex, grainTileTex, srcW = 0, srcH = 0, bindGroup, bindGroupDev, bindGroupGrain, curFmt = '';
let tileDirty = true, lastTileKey = '';
const TILE_SIZE = 512;
// measured per-layer mean of the grain plate (MC estimator bias correction)
const tileMean = [0.5, 0.5, 0.5];
let tileReadBuf = null, tileReadBusy = false, tileReadPending = false;

function decodeF16(u) {
  const s = (u & 0x8000) ? -1 : 1, e = (u >> 10) & 0x1f, m = u & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

async function readTileMean() {
  if (tileReadBusy) { tileReadPending = true; return; }
  tileReadBusy = true;
  try {
    const bytesPerRow = TILE_SIZE * 8; // rgba16float
    if (!tileReadBuf) tileReadBuf = device.createBuffer({ size: bytesPerRow * TILE_SIZE, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: grainTileTex }, { buffer: tileReadBuf, bytesPerRow }, [TILE_SIZE, TILE_SIZE]);
    device.queue.submit([enc.finish()]);
    await tileReadBuf.mapAsync(GPUMapMode.READ);
    const words = new Uint16Array(tileReadBuf.getMappedRange());
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < words.length; i += 4) { r += decodeF16(words[i]); g += decodeF16(words[i + 1]); b += decodeF16(words[i + 2]); }
    const n = TILE_SIZE * TILE_SIZE;
    tileMean[0] = r / n; tileMean[1] = g / n; tileMean[2] = b / n;
    tileReadBuf.unmap();
  } catch (e) { /* keep previous means */ }
  tileReadBusy = false;
  if (tileReadPending) { tileReadPending = false; readTileMean(); }
}
const UNAMES = ['srcSize','view','zoomPan','exposure','grain0','layerR','layerSig','grainMisc',
  'negMatR','negMatG','negMatB','curveR','curveG','curveB','dir','printCrv','printL',
  'halation','halTint','fx','outp','tileMean'];
const UOFF = Object.fromEntries(UNAMES.map((n, i) => [n, i * 4]));
const U = new Float32Array(UNAMES.length * 4);
const setU = (n, x = 0, y = 0, z = 0, w = 0) => { const o = UOFF[n]; U[o] = x; U[o+1] = y; U[o+2] = z; U[o+3] = w; };

const canvas = $('#gpuCanvas');

async function initGPU() {
  if (!navigator.gpu) { fatal('このブラウザは WebGPU に対応していません。Chrome / Edge の最新版をお使いください。'); return false; }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { fatal('WebGPU アダプタを取得できませんでした。'); return false; }
  device = await adapter.requestDevice();
  device.lost.then(info => { if (info.reason !== 'destroyed') fatal('GPU デバイスが失われました: ' + info.message); });
  ctx = canvas.getContext('webgpu');
  uniformBuf = device.createBuffer({ size: U.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  shaderMod = device.createShaderModule({ code: SHADER_SRC });
  pipelineDev = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shaderMod, entryPoint: 'vs' },
    fragment: { module: shaderMod, entryPoint: 'fs_dev', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list' },
  });
  pipelineGrain = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shaderMod, entryPoint: 'vs' },
    fragment: { module: shaderMod, entryPoint: 'fs_grain', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list' },
  });
  tileSampGPU = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear' });
  grainTileTex = device.createTexture({ size: [TILE_SIZE, TILE_SIZE], format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  bindGroupGrain = device.createBindGroup({ layout: pipelineGrain.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: uniformBuf } } ] });
  makeSrcTex(16, 16);
  configureCanvas();
  return true;
}

function configureCanvas() {
  const hdr = S.hdr;
  const fmt = hdr ? 'rgba16float' : navigator.gpu.getPreferredCanvasFormat();
  try {
    ctx.configure({ device, format: fmt, alphaMode: 'opaque', colorSpace: 'srgb',
      toneMapping: { mode: hdr ? 'extended' : 'standard' } });
  } catch (e) {
    ctx.configure({ device, format: fmt, alphaMode: 'opaque' });
    if (hdr) toast('このブラウザは HDR (extended) 出力に未対応のようです。SDR 相当で表示します。');
  }
  if (fmt !== curFmt) {
    curFmt = fmt;
    pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: shaderMod, entryPoint: 'vs' },
      fragment: { module: shaderMod, entryPoint: 'fs', targets: [{ format: fmt }] },
      primitive: { topology: 'triangle-list' },
    });
    bindGroup = null;
  }
}

function makeSrcTex(w, h) {
  if (srcTex && srcW === w && srcH === h) return;
  if (srcTex) srcTex.destroy();
  if (devTex) devTex.destroy();
  srcW = w; srcH = h;
  srcTex = device.createTexture({ size: [w, h], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  devTex = device.createTexture({ size: [w, h], format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  bindGroup = null; bindGroupDev = null;
  fitCanvas();
}

function fitCanvas() {
  const box = $('#stage').getBoundingClientRect();
  if (!srcW || !box.width) return;
  const ar = srcW / srcH, bar = box.width / box.height;
  let w, h;
  if (bar > ar) { h = box.height; w = h * ar; } else { w = box.width; h = w / ar; }
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  const dpr = Math.min(devicePixelRatio || 1, 2);
  let bw = Math.max(8, Math.round(w * dpr)), bh = Math.max(8, Math.round(h * dpr));
  // not zoomed: rendering more pixels than the source adds cost but no detail
  if (S.zoom <= 1.001 && srcW > 8 && bw > srcW) {
    const s = srcW / bw;
    bw = Math.round(bw * s); bh = Math.round(bh * s);
  }
  if (canvas.width !== bw) canvas.width = bw;
  if (canvas.height !== bh) canvas.height = bh;
  // ytWrap is ALWAYS 16:9 (the YouTube player's aspect), independent of the
  // current processing source — before capture starts srcW is 16x16 (1:1) and
  // sizing ytWrap from it made Element Capture grab a square region
  const yw = $('#ytWrap');
  if (yw) {
    let yww, ywh;
    if (bar > 16 / 9) { ywh = box.height; yww = ywh * 16 / 9; } else { yww = box.width; ywh = yww * 9 / 16; }
    yw.style.width = yww + 'px'; yw.style.height = ywh + 'px';
  }
}
addEventListener('resize', fitCanvas);

function fatal(msg) { $('#fatal').textContent = msg; $('#fatal').hidden = false; }
let toastT = 0;
function toast(msg) { const t = $('#toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('on'), 4200); }

// ---------------------------------------------------------------- sources
const lv = $('#lv'); // local <video>
let imageBitmap = null, needImageUpload = false;
let capStream = null, capVideo = null, capMode = '';

function setSource(kind) {
  S.zoom = 1; S.panX = 0; S.panY = 0; uiZoom(); // a new source never starts zoomed in
  S.srcKind = kind;
  document.body.dataset.src = kind;
  $('#transport').hidden = kind !== 'video';
  $('#ytPanel').classList.toggle('active', kind === 'capture');
}

async function openFile(file) {
  stopCapture();
  if (file.type.startsWith('image/')) {
    imageBitmap = await createImageBitmap(file);
    makeSrcTex(imageBitmap.width, imageBitmap.height);
    needImageUpload = true;
    setSource('image');
    ytHide();
  } else {
    lv.src && URL.revokeObjectURL(lv.src);
    lv.src = URL.createObjectURL(file);
    lv.muted = true; lv.loop = true;
    await lv.play().catch(() => {});
    setSource('video');
    ytHide();
  }
  $('#srcName').textContent = file.name;
}

$('#filePick').addEventListener('change', e => { const f = e.target.files[0]; if (f) openFile(f); e.target.value = ''; });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) openFile(f); });

lv.addEventListener('loadedmetadata', () => { makeSrcTex(lv.videoWidth, lv.videoHeight); $('#seek').max = lv.duration || 0; });
lv.addEventListener('timeupdate', () => { if (!seekDrag) $('#seek').value = lv.currentTime; $('#time').textContent = fmtTime(lv.currentTime) + ' / ' + fmtTime(lv.duration); });
const fmtTime = t => isFinite(t) ? `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}` : '-';
let seekDrag = false;
$('#seek').addEventListener('input', e => { seekDrag = true; lv.currentTime = +e.target.value; });
$('#seek').addEventListener('change', () => seekDrag = false);
$('#playBtn').addEventListener('click', () => { lv.paused ? lv.play() : lv.pause(); });
lv.addEventListener('play', () => $('#playBtn').textContent = '⏸');
lv.addEventListener('pause', () => $('#playBtn').textContent = '▶');

// ---------------------------------------------------------------- YouTube
let ytPlayer = null, ytApiReady = false, ytId = '';
window.onYouTubeIframeAPIReady = () => { ytApiReady = true; ytAttach(); };

function parseYtId(url) {
  try {
    const u = new URL(url.trim());
    const h = u.hostname.replace(/^www\.|^m\./, '');
    if (h === 'youtu.be') return u.pathname.slice(1).split('/')[0];
    if (h === 'youtube.com' || h === 'youtube-nocookie.com') {
      if (u.pathname === '/watch') return u.searchParams.get('v');
      const m = u.pathname.match(/^\/(embed|shorts|live)\/([\w-]{6,})/);
      if (m) return m[2];
    }
  } catch {}
  return /^[\w-]{11}$/.test(url.trim()) ? url.trim() : null;
}

function ytShow() { $('#ytWrap').hidden = false; }
function ytHide() { $('#ytWrap').hidden = true; $('#ytOverlayHint').hidden = true; canvas.classList.remove('overlay'); }

// ---- YouTube history (localStorage, newest first, max 20)
const YT_HIST_MAX = 20;
function ytHistLoad() { try { return JSON.parse(localStorage.getItem('ytHistory')) || []; } catch { return []; } }
function ytHistSave(list) { try { localStorage.setItem('ytHistory', JSON.stringify(list.slice(0, YT_HIST_MAX))); } catch {} }
function ytHistAdd(id, title) {
  const list = ytHistLoad().filter(e => e.id !== id);
  list.unshift({ id, title: title || id, at: Date.now() });
  ytHistSave(list); ytHistRender();
}
function ytHistTitle(id, title) { // fill the title in once the player knows it
  if (!title) return;
  const list = ytHistLoad();
  const e = list.find(x => x.id === id);
  if (e && e.title !== title) { e.title = title; ytHistSave(list); ytHistRender(); }
}
function ytHistRender() {
  const sel = $('#ytHist'); if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = '<option value="">履歴…</option>';
  for (const e of ytHistLoad()) {
    const o = document.createElement('option');
    o.value = e.id; o.textContent = e.title.length > 42 ? e.title.slice(0, 42) + '…' : e.title;
    sel.append(o);
  }
  sel.value = cur && [...sel.options].some(o => o.value === cur) ? cur : '';
}

$('#ytLoad').addEventListener('click', () => {
  const id = parseYtId($('#ytUrl').value);
  if (!id) return toast('YouTube の URL または動画 ID を入れてください');
  ytId = id;
  ytHistAdd(id);
  stopCapture();
  const el = $('#ytFrame');
  el.src = `https://www.youtube.com/embed/${id}?rel=0&playsinline=1&enablejsapi=1&origin=${encodeURIComponent(location.origin)}`;
  ytShow(); setSource('none');
  canvas.classList.remove('overlay');
  $('#srcName').textContent = 'YouTube: ' + id;
  if (!window.YT) { const s = document.createElement('script'); s.src = 'https://www.youtube.com/iframe_api'; s.async = true; document.head.append(s); }
  else ytAttach();
  $('#ytCapture').disabled = false;
  toast('動画を再生できる状態にしてから「処理を開始」を押してください');
});

function ytAttach() {
  if (!ytApiReady || !$('#ytFrame').src) return;
  ytPlayer = new YT.Player($('#ytFrame'), {});
}

// capture: tab share + Element Capture (restrictTo) like yt-grade-studio
$('#ytCapture').addEventListener('click', async () => {
  if (capStream) { stopCapture(); return; }
  if (!navigator.mediaDevices?.getDisplayMedia) return toast('このブラウザはタブ共有に対応していません');
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: 60 }, audio: false, preferCurrentTab: true, selfBrowserSurface: 'include' });
  } catch { return toast('タブ共有が許可されませんでした'); }
  const track = stream.getVideoTracks()[0];
  const wrap = $('#ytWrap');
  let mode = '';
  // YouTube プレイヤーを表示中にこのタブを共有したときだけ、プレイヤー要素だけを切り出す
  // (他のタブ/ウィンドウ/画面なら、共有した映像をそのまま全面処理する)
  const wantElem = !wrap.hidden;
  if (wantElem && window.RestrictionTarget && track.restrictTo) {
    try { await track.restrictTo(await RestrictionTarget.fromElement(wrap)); mode = 'elem'; }
    catch (e) { console.warn('restrictTo failed', e); }
  }
  if (wantElem && !mode && window.CropTarget && track.cropTo) {
    try { await track.cropTo(await CropTarget.fromElement(wrap)); mode = 'crop'; }
    catch (e) { console.warn('cropTo failed', e); }
  }
  if (!mode) mode = 'full'; // 別のタブ・ウィンドウ・画面全体: 共有した映像をそのまま処理
  capStream = stream; capMode = mode;
  capVideo = document.createElement('video');
  capVideo.muted = true; capVideo.srcObject = stream;
  await capVideo.play();
  track.addEventListener('ended', stopCapture);
  attachFrameTicker(capVideo, 'capture');
  // watchdog: no frames (wrong surface shared) or black frames (element not eligible)
  let frames = 0;
  const myVideo = capVideo;
  const cb = () => { if (capVideo === myVideo) { frames++; myVideo.requestVideoFrameCallback(cb); } };
  if (myVideo.requestVideoFrameCallback) myVideo.requestVideoFrameCallback(cb);
  setTimeout(() => {
    if (capVideo !== myVideo) return;
    if (frames < 2) toast('共有した映像が届いていません。共有ダイアログで「このタブ」を選んでください');
    else if (isCanvasBlack()) toast('映像が黒いままです。共有で「このタブ」を選んだか、Chrome を最新にして試してください');
  }, 3000);
  setSource('capture');
  canvas.classList.remove('overlay'); document.body.classList.remove('sbs');
  if (mode === 'elem') {
    // elem capture: the canvas overlay is NOT captured, so we can draw on top at full size
    canvas.classList.add('overlay'); $('#ytOverlayHint').hidden = false;
    toast('処理を開始しました (Element Capture)');
  } else if (mode === 'crop') {
    document.body.classList.add('sbs'); fitCanvas();
    toast('処理を開始しました (画面切り出し)。古い Chrome のため並列表示にします');
  } else {
    ytHide(); fitCanvas(); // 共有した別タブ / ウィンドウ / 画面をそのまま処理
    toast('共有した画面をそのまま処理します。このタブ自体を全面共有すると合わせ鏡になるので注意');
  }
  $('#ytCapture').textContent = '処理を停止';
});

function isCanvasBlack() { // sample the captured frame (not the WebGPU canvas)
  try {
    if (!capVideo || !capVideo.videoWidth) return true;
    const c = document.createElement('canvas'); c.width = 32; c.height = 18;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.drawImage(capVideo, 0, 0, 32, 18);
    const d = x.getImageData(0, 0, 32, 18).data;
    let s = 0; for (let i = 0; i < d.length; i += 4) s += d[i] + d[i+1] + d[i+2];
    return s / (d.length / 4) < 3;
  } catch { return false; }
}

function stopCapture() {
  if (!capStream) return;
  capStream.getTracks().forEach(t => t.stop());
  capStream = null; capVideo = null; capMode = '';
  canvas.classList.remove('overlay');
  document.body.classList.remove('sbs');
  $('#ytCapture').textContent = '処理を開始 (タブ共有)';
  if (S.srcKind === 'capture') setSource('none');
}

$('#ytPlay').addEventListener('click', () => { try { const st = ytPlayer.getPlayerState(); st === 1 ? ytPlayer.pauseVideo() : ytPlayer.playVideo(); } catch { toast('プレイヤーをまだ操作できません'); } });
$('#ytBack').addEventListener('click', () => { try { ytPlayer.seekTo(ytPlayer.getCurrentTime() - 10, true); } catch {} });
$('#ytFwd').addEventListener('click', () => { try { ytPlayer.seekTo(ytPlayer.getCurrentTime() + 10, true); } catch {} });

// YouTube seek bar: live position while processing, drag to seek
let ytSeekDrag = false;
$('#ytSeek').addEventListener('input', e => {
  ytSeekDrag = true;
  try { ytPlayer.seekTo(+e.target.value, true); } catch { toast('プレイヤーをまだ操作できません'); }
});
$('#ytSeek').addEventListener('change', () => { ytSeekDrag = false; });
$('#ytHist').addEventListener('change', e => {
  if (!e.target.value) return;
  $('#ytUrl').value = e.target.value;
  $('#ytLoad').click();
});
ytHistRender();

setInterval(() => {
  if (!ytPlayer || ytSeekDrag) return;
  try {
    if (ytId) ytHistTitle(ytId, ytPlayer.getVideoData?.().title);
    const dur = ytPlayer.getDuration(), cur = ytPlayer.getCurrentTime();
    if (!dur) return;
    const el = $('#ytSeek');
    if (+el.max !== dur) el.max = dur;
    el.value = cur;
    $('#ytTime').textContent = fmtTime(cur) + ' / ' + fmtTime(dur);
  } catch { /* player not ready */ }
}, 500);

// ---------------------------------------------------------------- zoom / pan
let dragging = null;
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  const vx = (e.clientX - r.left) / r.width, vy = (e.clientY - r.top) / r.height;
  const sx = (vx - 0.5) / S.zoom + 0.5 + S.panX, sy = (vy - 0.5) / S.zoom + 0.5 + S.panY;
  S.zoom = clamp(S.zoom * Math.exp(-e.deltaY * 0.0012), 1, 40);
  if (S.zoom <= 1.001) { S.zoom = 1; S.panX = 0; S.panY = 0; }
  else { S.panX = sx - (vx - 0.5) / S.zoom - 0.5; S.panY = sy - (vy - 0.5) / S.zoom - 0.5; }
  uiZoom();
}, { passive: false });
canvas.addEventListener('pointerdown', e => {
  if (S.zoom <= 1 && !e.shiftKey) return;
  dragging = { x: e.clientX, y: e.clientY, px: S.panX, py: S.panY };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', e => {
  if (!dragging) return;
  const r = canvas.getBoundingClientRect();
  S.panX = dragging.px - (e.clientX - dragging.x) / r.width / S.zoom;
  S.panY = dragging.py - (e.clientY - dragging.y) / r.height / S.zoom;
  uiZoom();
});
canvas.addEventListener('pointerup', () => dragging = null);
canvas.addEventListener('dblclick', () => { S.zoom = 1; S.panX = 0; S.panY = 0; uiZoom(); });
function uiZoom() {
  $('#zoomInfo').textContent = S.zoom <= 1 ? '' : `×${S.zoom.toFixed(1)} (ダブルクリックで戻す)`;
  fitCanvas(); // zoomed-in rendering gets the full backing resolution
}

// ---------------------------------------------------------------- UI binding
function bind(id, key, fn) {
  const el = $(id);
  const apply = () => { S[key] = el.type === 'checkbox' ? el.checked : +el.value; if (fn) fn(); updateLabels(); };
  el.addEventListener('input', apply);
  if (el.type === 'checkbox') el.checked = !!S[key]; else el.value = S[key];
}
function fillSelect(id, obj, cur) {
  const el = $(id);
  el.innerHTML = '';
  for (const [k, v] of Object.entries(obj)) { const o = document.createElement('option'); o.value = k; o.textContent = v.name; el.append(o); }
  el.value = cur;
}

function updateLabels() {
  const lbl = {
    '#exposureV': S.exposure.toFixed(1) + ' EV', '#samplesV': S.samples,
    '#intensityV': S.grainIntensity.toFixed(2), '#sizeMulV': '×' + (S.sizeMul < 0.2 ? S.sizeMul.toFixed(3) : S.sizeMul.toFixed(2)),
    '#blurV': S.blurSigmaUm.toFixed(0) + 'µm', '#fastGainV': S.fastGain.toFixed(2),
    '#toneSV': S.toneS.toFixed(2), '#toneMV': S.toneM.toFixed(2), '#toneHV': S.toneH.toFixed(2),
    '#dirV': S.dirScale.toFixed(2), '#halV': S.halScale.toFixed(2),
    '#weaveV': S.weave.toFixed(2), '#flickerV': S.flicker.toFixed(3),
    '#vigV': S.vignette.toFixed(2), '#dustV': S.dust.toFixed(2), '#scrV': S.scratch.toFixed(2),
    '#satV': S.satTrim.toFixed(2), '#surroundV': (S.surround ?? 1.25).toFixed(2), '#splitV': S.split <= 0 ? 'オフ' : (S.split * 100).toFixed(0) + '%',
    '#chromaSepV': (S.chromaSep ?? 0).toFixed(2),
    '#plRV': S.plR.toFixed(2), '#plGV': S.plG.toFixed(2), '#plBV': S.plB.toFixed(2),
  };
  for (const [k, v] of Object.entries(lbl)) { const e = $(k); if (e) e.textContent = v; }
}

function initUI() {
  fillSelect('#stockSel', FILM_STOCKS, S.stock);
  fillSelect('#printSel', PRINT_STOCKS, S.print);
  fillSelect('#gaugeSel', GAUGES, S.gauge);
  $('#stockSel').addEventListener('change', e => { S.stock = e.target.value; });
  $('#printSel').addEventListener('change', e => { S.print = e.target.value; });
  $('#gaugeSel').addEventListener('change', e => { S.gauge = e.target.value; });
  bind('#exposure', 'exposure'); bind('#samples', 'samples'); bind('#intensity', 'grainIntensity');
  // log2 slider: equal drag distance = equal size ratio, fine control at small sizes
  $('#sizeMul').value = Math.log2(S.sizeMul);
  $('#sizeMul').addEventListener('input', e => { S.sizeMul = Math.pow(2, +e.target.value); updateLabels(); });
  bind('#blurSigma', 'blurSigmaUm'); bind('#fastGain', 'fastGain');
  bind('#toneS', 'toneS'); bind('#toneM', 'toneM'); bind('#toneH', 'toneH');
  bind('#dirScale', 'dirScale'); bind('#halScale', 'halScale');
  bind('#weave', 'weave'); bind('#flicker', 'flicker'); bind('#vignette', 'vignette');
  bind('#dust', 'dust'); bind('#scratch', 'scratch'); bind('#satTrim', 'satTrim'); bind('#surround', 'surround');
  bind('#split', 'split'); bind('#plR', 'plR'); bind('#plG', 'plG'); bind('#plB', 'plB');
  bind('#chromaSep', 'chromaSep'); bind('#autoPerf', 'autoPerf');
  $('#grainMode').addEventListener('change', e => { S.grainMode = +e.target.value; });
  $('#grainMode').value = S.grainMode;
  $('#showMode').addEventListener('change', e => { S.showMode = +e.target.value; });
  $('#hdrChk').addEventListener('change', e => { S.hdr = e.target.checked; configureCanvas(); });
  $('#peakNits').addEventListener('change', e => { S.peakNits = +e.target.value; });
  $('#bypassChk').addEventListener('change', e => { S.bypass = e.target.checked; });
  $('#shot').addEventListener('click', () => {
    canvas.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'film_grain_' + Date.now() + '.png'; a.click(); }, 'image/png');
  });
  updateLabels();
}

// ---------------------------------------------------------------- source-frame sync
// grain/weave/flicker/dust advance ONLY when the source presents a new frame
// (video & capture: requestVideoFrameCallback; image: fixed 24fps clock).
// Pausing the video therefore freezes the grain completely.
let grainFrame = 1, lastTickAt = 0, imgAcc = 0;
function tickSourceFrame() {
  const now = performance.now();
  const dt = clamp((now - lastTickAt) / 1000 || 0.042, 0.001, 0.1);
  lastTickAt = now;
  grainFrame++;
  stepMotion(dt);
}
function attachFrameTicker(vid, kind) {
  if (!vid.requestVideoFrameCallback) { vid._noRVFC = true; return; }
  const cb = () => {
    if ((kind === 'video' && vid !== lv) || (kind === 'capture' && vid !== capVideo)) return; // stale
    if (S.srcKind === kind) tickSourceFrame();
    vid.requestVideoFrameCallback(cb);
  };
  vid.requestVideoFrameCallback(cb);
}

// ---------------------------------------------------------------- motion (weave / flicker) — OU random walks
const weaveSt = { x: 0, y: 0, vx: 0, vy: 0 };
let flickerV = 1;
function stepMotion(dt) {
  const g = () => (Math.random() * 2 - 1);
  weaveSt.vx += (-weaveSt.x * 2.2 - weaveSt.vx * 1.4) * dt + g() * dt * 22;
  weaveSt.vy += (-weaveSt.y * 2.2 - weaveSt.vy * 1.4) * dt + g() * dt * 16;
  weaveSt.x += weaveSt.vx * dt; weaveSt.y += weaveSt.vy * dt;
  flickerV += (1 - flickerV) * dt * 6 + g() * dt * 2.2 * S.flicker * 10;
  flickerV = clamp(flickerV, 0.7, 1.3);
}

// ---------------------------------------------------------------- render
let lastT = 0, fpsAcc = 0, fpsN = 0, fpsAt = 0;

// ---- CPU-side simulation of the grain-free chain, for auto printer-light
// neutralization (orange mask) and mid-gray normalization
const log10 = x => Math.log(Math.max(x, 1e-9)) / Math.LN10;
const logistic = (le, le0, k) => 1 / (1 + Math.exp(-k * (le - le0)));
// effective curve center: mid gray (0.18) lands at the middle of the H&D curve
function layerLogE0(stock, ch) {
  const rowSum = stock.sens[ch][0] + stock.sens[ch][1] + stock.sens[ch][2];
  return log10(0.18 * rowSum) + (stock.curve[ch].off || 0);
}
function negDensity(v, stock, ch) {
  const e = (stock.sens[ch][0] + stock.sens[ch][1] + stock.sens[ch][2]) * v;
  const c = stock.curve[ch];
  return c.Dmin + logistic(log10(e), layerLogE0(stock, ch), c.k) * (c.Dmax - c.Dmin);
}
function chainCalib(stock, print, userLights) {
  const MID = 0.18;
  const Dm = [0, 1, 2].map(ch => negDensity(MID, stock, ch));
  const Dmean = (Dm[0] + Dm[1] + Dm[2]) / 3;
  const auto = Dm.map(d => d - Dmean); // neutralize mask at mid gray
  const lights = auto.map((a, i) => a + userLights[i]);
  let gain;
  if (print.scan) {
    gain = MID / Math.pow(10, Dmean);
  } else {
    const pc = print.curve;
    // put mid gray at the stock's aim density (LAD), not at the logistic
    // midpoint — leaves headroom toward Dmax so shadows keep separation
    const ppMid = clamp((print.midD - pc.Dmin) / (pc.Dmax - pc.Dmin), 0.05, 0.95);
    const off = Math.log(1 / ppMid - 1) / pc.k; // logistic shift so pp(mid)=ppMid
    const Dp = pc.Dmin + ppMid * (pc.Dmax - pc.Dmin);
    gain = MID / Math.pow(10, -Dp);
    return { lights, gain, printLogE0: -Dmean + off };
  }
  return { lights, gain, printLogE0: -Dmean };
}

function packUniforms(t) {
  const stock = FILM_STOCKS[S.stock], print = PRINT_STOCKS[S.print], gauge = GAUGES[S.gauge];
  const calib = chainCalib(stock, print, [S.plR, S.plG, S.plB]);
  const umPerPx = gauge.frameWidthMm * 1000 / srcW; // micrometers per source pixel
  const rPx = stock.grainUm.map(um => Math.max(um * S.sizeMul / umPerPx, 0.12));
  const blurPx = Math.max(S.blurSigmaUm / umPerPx, 0.15);
  const weaveAmp = S.weave * srcH / 1080;
  const flick = 1 + (flickerV - 1) * (S.flicker > 0 ? 1 : 0) * clamp(S.flicker * 25, 0, 1);

  // tile zoom bucket: when zoomed in, regenerate the grain plate at finer scale
  const tzEff = S.zoom <= 1 ? 1 : Math.pow(1.5, Math.round(Math.log(S.zoom) / Math.log(1.5)));
  const tileKey = `${rPx.map(v => v.toFixed(4)).join(',')}|${stock.grainSig.join(',')}|${blurPx.toFixed(3)}|${S.samples}|${tzEff.toFixed(3)}`;
  if (tileKey !== lastTileKey) { lastTileKey = tileKey; tileDirty = true; }

  setU('srcSize', srcW, srcH, t, grainFrame);
  setU('view', canvas.width, canvas.height, S.showMode === 0 ? S.split : 0, tzEff);
  setU('zoomPan', S.zoom, S.panX, S.panY, S.chromaSep);
  setU('exposure', S.exposure, flick, weaveSt.x * weaveAmp * 3, weaveSt.y * weaveAmp * 3);
  setU('grain0', S.grainMode, S.samples, blurPx, (grainFrame * 2654435761) >>> 8 & 0xffff);
  setU('layerR', rPx[0], rPx[1], rPx[2], S.fastGain);
  setU('layerSig', stock.grainSig[0], stock.grainSig[1], stock.grainSig[2], stock.mono ? 1 : 0);
  setU('grainMisc', S.grainIntensity, S.toneS, S.toneM, S.toneH);
  setU('negMatR', ...stock.sens[0], 0); setU('negMatG', ...stock.sens[1], 0); setU('negMatB', ...stock.sens[2], 0);
  const c = stock.curve;
  setU('curveR', layerLogE0(stock, 0), c[0].k, c[0].Dmin, c[0].Dmax);
  setU('curveG', layerLogE0(stock, 1), c[1].k, c[1].Dmin, c[1].Dmax);
  setU('curveB', layerLogE0(stock, 2), c[2].k, c[2].Dmin, c[2].Dmax);
  setU('dir', stock.dir * S.dirScale, calib.gain, 0, S.bypass ? 1 : 0);
  if (print.scan) { setU('printCrv', 0, 0, 0, 0); setU('printL', ...calib.lights, 1); }
  else { const pc = print.curve; setU('printCrv', calib.printLogE0, pc.k, pc.Dmin, pc.Dmax); setU('printL', ...calib.lights, 0); }
  const hal = stock.halation;
  setU('halation', hal.strength * S.halScale, Math.max(hal.radiusUm / umPerPx, 2), hal.threshold, 0);
  setU('halTint', ...hal.tint, 0);
  setU('fx', S.vignette, S.dust, S.scratch, S.surround);
  setU('outp', S.hdr ? 1 : 0, S.hdr ? S.peakNits : 100, S.satTrim, S.showMode);
  setU('tileMean', tileMean[0], tileMean[1], tileMean[2], 0);
}

function uploadFrame() {
  let src = null;
  if (S.srcKind === 'video' && lv.readyState >= 2) src = lv;
  else if (S.srcKind === 'capture' && capVideo && capVideo.readyState >= 2 && capVideo.videoWidth) src = capVideo;
  else if (S.srcKind === 'image' && imageBitmap && needImageUpload) { src = imageBitmap; }
  if (!src) return;
  const w = src.videoWidth || src.width, h = src.videoHeight || src.height;
  if (w && h) makeSrcTex(w, h);
  try {
    device.queue.copyExternalImageToTexture({ source: src }, { texture: srcTex }, [srcW, srcH]);
    if (src === imageBitmap) needImageUpload = false;
  } catch (e) { /* frame not ready */ }
}

// GPU pacing: never queue a new frame while the last one is still on the GPU.
// Unbounded queuing is what froze the whole browser — rAF kept submitting
// 100ms+ frames faster than the GPU finished them.
let gpuBusy = false, gpuMs = 0, gpuMsAvg = 0, lastAutoDrop = 0, renderedN = 0;
function autoGuard() {
  if (!S.autoPerf || S.grainMode !== 0 || gpuMsAvg < 90 || S.samples <= 16) return;
  const now = performance.now();
  if (now - lastAutoDrop < 2000) return;
  lastAutoDrop = now;
  S.samples = Math.max(16, S.samples - 8);
  const el = $('#samples'); el.value = S.samples; updateLabels();
  toast(`GPUが重いため (平均${gpuMsAvg.toFixed(0)}ms/フレーム) サンプル数を${S.samples}に下げました`);
}

function frame(t) {
  requestAnimationFrame(frame);
  if (!device) return;
  const dt = Math.min((t - lastT) / 1000 || 0.016, 0.1); lastT = t;
  // image (and browsers without requestVideoFrameCallback): fixed 24fps grain clock
  if (S.srcKind === 'image' || (S.srcKind === 'video' && lv._noRVFC) || (S.srcKind === 'capture' && capVideo && capVideo._noRVFC)) {
    imgAcc += dt;
    if (imgAcc >= 1 / 24) { imgAcc = 0; tickSourceFrame(); }
  }
  fpsAcc += dt;
  if (gpuBusy) { fpsTick(t); return; } // GPU still chewing the last frame: skip, keep UI alive
  uploadFrame();
  if (!bindGroup) {
    bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: srcTex.createView() },
      { binding: 2, resource: sampler },
      { binding: 3, resource: devTex.createView() },
      { binding: 4, resource: grainTileTex.createView() },
      { binding: 5, resource: tileSampGPU } ] });
    bindGroupDev = device.createBindGroup({ layout: pipelineDev.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: srcTex.createView() },
      { binding: 2, resource: sampler } ] });
  }
  packUniforms(t / 1000);
  device.queue.writeBuffer(uniformBuf, 0, U);
  const enc = device.createCommandEncoder();
  // pass G (rare): bake the Boolean grain plate when grain params changed
  let tileBaked = false;
  if (tileDirty && S.grainMode === 0) {
    tileDirty = false; tileBaked = true;
    const pG = enc.beginRenderPass({ colorAttachments: [{ view: grainTileTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.5, b: 0.5, a: 1 } }] });
    pG.setPipeline(pipelineGrain); pG.setBindGroup(0, bindGroupGrain); pG.draw(3);
    pG.end();
  }
  // pass A: develop the negative at source resolution (grain-free fractions)
  const passA = enc.beginRenderPass({ colorAttachments: [{ view: devTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
  passA.setPipeline(pipelineDev); passA.setBindGroup(0, bindGroupDev); passA.draw(3);
  passA.end();
  // pass B: grain + print + ACES to the canvas
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
  pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.draw(3);
  pass.end();
  device.queue.submit([enc.finish()]);
  if (tileBaked) readTileMean();
  gpuBusy = true; renderedN++;
  const t0 = performance.now();
  // only trust the timing when the page is actually being presented —
  // a hidden/occluded page throttles callbacks and inflates the numbers
  const trustTiming = document.visibilityState === 'visible' && dt < 0.09;
  device.queue.onSubmittedWorkDone().then(() => {
    gpuBusy = false;
    if (!trustTiming) return;
    gpuMs = performance.now() - t0;
    gpuMsAvg = gpuMsAvg ? gpuMsAvg * 0.85 + gpuMs * 0.15 : gpuMs;
    autoGuard();
  });
  fpsTick(t);
}

function fpsTick(t) {
  if (t - fpsAt > 500 && fpsAcc > 0) {
    $('#fps').textContent = `${(renderedN / fpsAcc).toFixed(0)} fps · GPU ${gpuMsAvg.toFixed(0)}ms · ${srcW}×${srcH} → ${canvas.width}×${canvas.height}`;
    fpsAcc = 0; renderedN = 0; fpsAt = t;
  }
}
// debug/benchmark handle
window.__fgl = () => ({ gpuMs: +gpuMs.toFixed(1), gpuMsAvg: +gpuMsAvg.toFixed(1), samples: S.samples, mode: S.grainMode, canvas: [canvas.width, canvas.height], src: [srcW, srcH], tileMean: tileMean.map(v => +v.toFixed(4)) });
// offscreen benchmark: pure GPU cost at source resolution, no canvas presentation
window.__bench = async (grainMode, samples, iters = 20) => {
  const saveM = S.grainMode, saveS = S.samples;
  S.grainMode = grainMode; S.samples = samples;
  const tex = device.createTexture({ size: [srcW, srcH], format: curFmt, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  packUniforms(performance.now() / 1000);
  device.queue.writeBuffer(uniformBuf, 0, U);
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  const enc = device.createCommandEncoder();
  for (let i = 0; i < iters; i++) {
    const pA = enc.beginRenderPass({ colorAttachments: [{ view: devTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    pA.setPipeline(pipelineDev); pA.setBindGroup(0, bindGroupDev); pA.draw(3); pA.end();
    const p = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    p.setPipeline(pipeline); p.setBindGroup(0, bindGroup); p.draw(3); p.end();
  }
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  const ms = (performance.now() - t0) / iters;
  tex.destroy(); S.grainMode = saveM; S.samples = saveS;
  return +ms.toFixed(2);
};

// ---------------------------------------------------------------- boot
(async () => {
  initUI();
  attachFrameTicker(lv, 'video');
  if (await initGPU()) requestAnimationFrame(frame);
})();
