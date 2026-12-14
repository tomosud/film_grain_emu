// WGSL shaders: physically-based film emulation pipeline
// Negative exposure -> 3-layer spectral crosstalk -> H&D curves ->
// per-layer Boolean-model grain (Newson et al., IPOL 2017) ->
// DIR inter-layer inhibition -> negative dye density -> printer lights ->
// print stock H&D curve -> projection -> ACES 2.0 tonescale (SDR/HDR)

export const SHADER_SRC = /* wgsl */`

struct U {
  srcSize   : vec4f, // srcW, srcH, time, frame
  view      : vec4f, // canvasW, canvasH, splitX (0..1), reserved
  zoomPan   : vec4f, // zoom, panX, panY, reserved
  exposure  : vec4f, // exposureStops, flickerGain, weaveX(px), weaveY(px)
  grain0    : vec4f, // mode (0=MC,1=fast), samples, blurSigmaPx, seed
  layerR    : vec4f, // grain mean radius px per layer (R,G,B), w: fast-mode gain
  layerSig  : vec4f, // lognormal sigma per layer, w: mono (1=silver, correlated)
  grainMisc : vec4f, // intensity, shadowW, midW, highW
  negMatR   : vec4f, // layer spectral sensitivity rows (crosstalk)
  negMatG   : vec4f,
  negMatB   : vec4f,
  curveR    : vec4f, // per-layer H&D: logE0, slopeK, Dmin, Dmax
  curveG    : vec4f,
  curveB    : vec4f,
  dir       : vec4f, // DIR coupler inhibition strength, edgeBoost, reserved, filmBypass
  printCrv  : vec4f, // print H&D: logE0, slopeK, Dmin, Dmax
  printL    : vec4f, // printer lights R,G,B (log trims), w: printBypass (scan of neg)
  halation  : vec4f, // strength, radiusPx, threshold, reserved
  halTint   : vec4f, // tint rgb
  fx        : vec4f, // vignette, dustAmt, scratchAmt, reserved
  outp      : vec4f, // outputMode (0=SDR,1=HDR extended), peakNits, satTrim, showMode(0 result,1 original,2 negative)
  tileMean  : vec4f, // measured mean of the grain plate per layer (MC estimator bias correction)
};

@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(1) var srcTex : texture_2d<f32>;
@group(0) @binding(2) var srcSamp : sampler;
@group(0) @binding(3) var devTex : texture_2d<f32>; // developed fractions from fs_dev (main pass only)
@group(0) @binding(4) var grainTile : texture_2d<f32>; // Boolean-model grain plate (main pass only)
@group(0) @binding(5) var tileSamp : sampler;          // repeat-addressing sampler for the plate

// ---------------------------------------------------------------- vertex
struct VSOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi : u32) -> VSOut {
  var p = array<vec2f,3>(vec2f(-1,-3), vec2f(-1,1), vec2f(3,1));
  var o : VSOut;
  o.pos = vec4f(p[vi], 0, 1);
  o.uv  = vec2f(p[vi].x*0.5+0.5, 0.5-p[vi].y*0.5);
  return o;
}

// ---------------------------------------------------------------- RNG
fn pcg3d(vin: vec3u) -> vec3u {
  var v = vin * 1664525u + 1013904223u;
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y*v.z; v.y += v.z*v.x; v.z += v.x*v.y;
  return v;
}
fn hash1(v: vec3u) -> u32 { return pcg3d(v).x; }
fn nextRand(state: ptr<function,u32>) -> f32 {
  *state = *state * 747796405u + 2891336453u;
  var w = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
  w = (w >> 22u) ^ w;
  return f32(w) * 2.3283064e-10;
}
fn gauss2(state: ptr<function,u32>) -> vec2f { // Box-Muller
  let r1 = max(nextRand(state), 1e-7);
  let r2 = nextRand(state);
  let m = sqrt(-2.0*log(r1));
  return vec2f(m*cos(6.2831853*r2), m*sin(6.2831853*r2));
}

// ---------------------------------------------------------------- color
const M_709_TO_AP1 = mat3x3f(
  vec3f(0.61309732, 0.07019422, 0.02061560),
  vec3f(0.33952285, 0.91635557, 0.10956983),
  vec3f(0.04737928, 0.01345007, 0.86981512));
const M_AP1_TO_709 = mat3x3f(
  vec3f( 1.70505099, -0.13025642, -0.02400336),
  vec3f(-0.62179212,  1.14080474, -0.12896898),
  vec3f(-0.08329562, -0.01054832,  1.15297233));

fn srgbEOTF(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + 0.055)/1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}
fn srgbOETF(c: vec3f) -> vec3f {
  let cc = clamp(c, vec3f(0), vec3f(1));
  let lo = cc * 12.92;
  let hi = 1.055*pow(cc, vec3f(1.0/2.4)) - 0.055;
  return select(hi, lo, cc <= vec3f(0.0031308));
}

// Video (bt709) -> scene-linear AP1, exposure in stops applied
fn sampleSceneLinear(uv: vec2f) -> vec3f {
  let enc = textureSampleLevel(srcTex, srcSamp, clamp(uv, vec2f(0), vec2f(1)), 0.0).rgb;
  let lin709 = srgbEOTF(enc); // approx bt709 camera decode
  var ap1 = M_709_TO_AP1 * lin709;
  ap1 *= exp2(u.exposure.x) * u.exposure.y; // exposure + flicker
  return max(ap1, vec3f(0.0));
}

// ---------------------------------------------------------------- film model
// Developed fraction from log exposure (logistic H&D curve).
fn devFraction(logE: f32, c: vec4f) -> f32 {
  // c = (logE0, slopeK, Dmin, Dmax); fraction of developable crystals
  return 1.0 / (1.0 + exp(-c.y * (logE - c.x)));
}

// Per-layer log exposures incl. spectral crosstalk + halation added to exposure
fn layerLogE(ap1: vec3f, hal: vec3f) -> vec3f {
  // rows are layer sensitivities (R-sensitive cyan layer, G->magenta, B->yellow)
  let e = vec3f(
    dot(u.negMatR.xyz, ap1),
    dot(u.negMatG.xyz, ap1),
    dot(u.negMatB.xyz, ap1)) + hal;
  return log(max(e, vec3f(1e-6))) / log(10.0);
}

// ---------------------------------------------------------------- pass A: development
// Renders the grain-free developed fractions (incl. halation) once per SOURCE pixel
// into devTex, so the grain pass never re-evaluates the film chain per cell.
@fragment
fn fs_dev(in: VSOut) -> @location(0) vec4f {
  let ap1 = sampleSceneLinear(in.uv);
  let hal = halationExposure(in.uv);
  let logE = layerLogE(ap1, hal);
  let p = vec3f(
    devFraction(logE.x, u.curveR),
    devFraction(logE.y, u.curveG),
    devFraction(logE.z, u.curveB));
  return vec4f(p, dot(p, vec3f(0.30, 0.55, 0.15)));
}

// ---------------------------------------------------------------- Boolean-model grain (Monte Carlo)
// Newson, Delon, Galerne et al. — inhomogeneous Boolean model:
// grain centers ~ Poisson(lambda(p)), lambda = -ln(1-p) / (pi*E[r^2]),
// output = MC estimate of coverage probability after Gaussian filtering.

// The Boolean realization is rendered ONCE into a tiling 512x512 texture
// (grainTile) whenever grain parameters change — like a physically generated
// grain plate. Per video frame the tile is only sampled at a random offset,
// so the per-frame cost is a few texture reads instead of a Monte Carlo run.
const TILE = 512.0;

// MC coverage of the Boolean model at constant reference level p=0.5.
// pixPos is in TILE texels; rMean/sigBlur are already scaled to texels.
fn grainMCTile(pixPos: vec2f, layer: u32, rMean: f32, sigLog: f32) -> f32 {
  let seed = 0x1234ABCu ^ (layer * 0x9E3779B9u); // fixed: frame variation comes from tile offsets
  let nS = min(max(u32(u.grain0.y), 8u), 64u);
  let tz = max(u.view.w, 1.0);
  let sigBlur = max(u.grain0.z * tz, 0.05);

  let sl = max(sigLog, 1e-4);
  let muLog = log(max(rMean, 0.05)) - 0.5*sl*sl;
  let er2 = exp(2.0*muLog + 2.0*sl*sl);        // E[r^2]
  let rMax = exp(muLog + 3.0*sl);
  let cell = max(rMax, 0.5);
  let lamC = 0.6931472 / (3.14159265 * er2) * cell * cell; // -ln(1-0.5)/(pi E[r^2]) * cellArea

  // stratified Box-Muller sample offsets
  var offs : array<vec2f, 64>;
  var sState = hash1(vec3u(bitcast<u32>(pixPos.x), bitcast<u32>(pixPos.y), seed));
  for (var s = 0u; s < nS; s++) {
    let r1 = (f32(s) + nextRand(&sState)) / f32(nS);
    let mm = sqrt(-2.0*log(max(1.0 - r1, 1e-7)));
    let ang = 6.2831853 * nextRand(&sState);
    offs[s] = vec2f(mm*cos(ang), mm*sin(ang)) * sigBlur;
  }
  let fullLo = select((1u << nS) - 1u, 0xFFFFFFFFu, nS >= 32u);
  let fullHi = select(0u, select((1u << (nS - 32u)) - 1u, 0xFFFFFFFFu, nS >= 64u), nS > 32u);
  var covLo = 0u; var covHi = 0u;
  let baseCell = vec2i(floor(pixPos / cell));
  let L = exp(-min(lamC, 8.0));
  for (var j = 0; j < 3; j++) {
    for (var i = 0; i < 3; i++) {
      if (covLo == fullLo && covHi == fullHi) { break; }
      // wrap cells so the tile is seamless (cell count rounded per tile)
      let nCell = max(i32(round(TILE / cell)), 1);
      var c = baseCell + vec2i(i-1, j-1);
      let cw = vec2i((c.x % nCell + nCell) % nCell, (c.y % nCell + nCell) % nCell);
      var cState = hash1(vec3u(u32(cw.x), u32(cw.y), seed ^ 0xC2B2AE35u));
      var k = 0u; var pprod = 1.0;
      loop {
        pprod *= nextRand(&cState);
        if (pprod <= L || k >= 16u) { break; }
        k++;
        let gx = nextRand(&cState); let gy = nextRand(&cState);
        let gr = nextRand(&cState);
        let center = (vec2f(c) + vec2f(gx, gy)) * cell;
        let radius = min(exp(muLog + sl * (gr*2.0-1.0)*1.6), rMax);
        let r2 = radius*radius;
        for (var s = 0u; s < nS; s++) {
          let bitLo = select(0u, 1u << s, s < 32u);
          let bitHi = select(0u, 1u << (s - 32u), s >= 32u);
          if ((covLo & bitLo) != 0u || (covHi & bitHi) != 0u) { continue; }
          let d = pixPos + offs[s] - center;
          if (dot(d,d) < r2) { covLo |= bitLo; covHi |= bitHi; }
        }
      }
    }
  }
  let hits = countOneBits(covLo) + countOneBits(covHi);
  // Wiener shrink: drop the white estimator noise, keep the true grain variance
  let c = f32(hits) / f32(nS);
  let ag = 3.14159265 * er2;
  let af = 12.566 * sigBlur * sigBlur + 1.0;
  let nF = f32(nS);
  let shrink = nF * ag / (nF * ag + ag + af);
  return 0.5 + (c - 0.5) * shrink;
}

// grain-plate pass: deviation field per layer at p=0.5, in tile texels
@fragment
fn fs_grain(in: VSOut) -> @location(0) vec4f {
  let tz = max(u.view.w, 1.0);
  let p = in.pos.xy;
  return vec4f(
    grainMCTile(p, 0u, u.layerR.x * tz, u.layerSig.x),
    grainMCTile(p, 1u, u.layerR.y * tz, u.layerSig.y),
    grainMCTile(p, 2u, u.layerR.z * tz, u.layerSig.z),
    1.0);
}

// per-frame lookup of the grain plate: random offset + sign flip per layer
fn tileDeviation(pixPos: vec2f, layer: u32) -> f32 {
  let tz = max(u.view.w, 1.0);
  let fr = u32(u.srcSize.w);
  let h = pcg3d(vec3u(fr, 0x9E37u + layer, 0x85EB11u));
  let off = vec2f(f32(h.x & 8191u), f32(h.y & 8191u)) * 0.25;
  let tuv = (pixPos * tz + off) / TILE;
  let smp = textureSampleLevel(grainTile, tileSamp, tuv, 0.0);
  var v : f32; var m : f32;
  if (layer == 0u) { v = smp.x; m = u.tileMean.x; }
  else if (layer == 1u) { v = smp.y; m = u.tileMean.y; }
  else { v = smp.z; m = u.tileMean.z; }
  // subtract the MEASURED mean, not 0.5: the MC estimator is slightly biased
  // (Poisson caps), and a constant offset here shifts density and saturation
  // through the steep print curve. No per-frame sign flip (reads as blinking).
  return v - m;
}

// fast approximation: band-limited Gaussian value noise, std ~ sqrt(p(1-p)) scaled by grain/filter area ratio
fn valueNoiseGauss(p: vec2f, seed: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let w = f*f*(3.0-2.0*f);
  var n : array<f32,4>;
  for (var j = 0; j < 2; j++) {
    for (var k = 0; k < 2; k++) {
      var st = hash1(vec3u(u32(i.x+k+32768), u32(i.y+j+32768), seed));
      let g = gauss2(&st);
      n[j*2+k] = g.x;
    }
  }
  return mix(mix(n[0],n[1],w.x), mix(n[2],n[3],w.x), w.y);
}

fn grainFast(pixPos: vec2f, pv: f32, layer: u32, rMean: f32) -> f32 {
  let seedBase = u32(u.grain0.w);
  let pitch = max(2.0*rMean, 0.75);
  // chroma separation: 0 = layers fully correlated (silver-like), 1 = independent dye layers
  let nL = valueNoiseGauss(pixPos / pitch, seedBase ^ 0xABCD123u);
  let nC = valueNoiseGauss(pixPos / pitch, seedBase ^ (layer*0x9E3779B9u) ^ 0x51u);
  let n = mix(nL, nC, select(u.zoomPan.w, 0.0, layer == 3u));
  // analytic approximation (cf. Zhang et al. 2023): variance of the filtered
  // Boolean model ~ p(1-p) * grainArea / (grainArea + filterArea)
  let sigBlur = max(u.grain0.z, 0.2);
  let ag = 3.14159 * rMean * rMean;
  let af = 12.566 * sigBlur * sigBlur + 1.0; // + pixel integration
  let sdev = sqrt(clamp(pv*(1.0-pv), 0.0, 0.25) * ag/(ag+af)) * u.layerR.w;
  return clamp(pv + n*sdev, 0.0, 1.0);
}

// ---------------------------------------------------------------- halation
// light passing through emulsion, reflecting off the base -> re-exposes mainly the red-sensitive (bottom) layer
fn halationExposure(uv: vec2f) -> vec3f {
  let strength = u.halation.x;
  if (strength <= 0.0001) { return vec3f(0.0); }
  let radius = u.halation.y;
  let thr = u.halation.z;
  var acc = vec3f(0.0);
  // 16-tap spiral
  for (var i = 0u; i < 16u; i++) {
    let a = f32(i) * 2.399963; // golden angle
    let r = radius * sqrt((f32(i)+0.5)/16.0);
    let o = vec2f(cos(a), sin(a)) * r / u.srcSize.xy;
    let s = sampleSceneLinear(uv + o);
    let lum = dot(s, vec3f(0.272229, 0.674082, 0.053689));
    acc += s * max(lum - thr, 0.0) / max(lum, 1e-5);
  }
  acc /= 16.0;
  return acc * strength * u.halTint.rgb;
}

// ---------------------------------------------------------------- ACES 2.0 tonescale (Daniele Evo)
fn acesTonescaleParams(Lp: f32) -> vec3f {
  // returns (m_2, s_2, g) ; luminance in units of n_r=100 nit
  let n = Lp; let n_r = 100.0; let g = 1.15;
  let c = 0.18; let c_d = 10.013; let w_g = 0.14; let t_1 = 0.04;
  let r_hit = 128.0 + 768.0 * (log(n/n_r)/log(10000.0/100.0));
  let m_0 = n / n_r;
  let m_1 = 0.5*(m_0 + sqrt(m_0*(m_0 + 4.0*t_1)));
  let u_ = pow((r_hit/m_1)/((r_hit/m_1)+1.0), g);
  let m = m_1 / u_;
  let w_i = log(n/100.0)/log(2.0);
  let c_t = c_d/n_r * (1.0 + w_i*w_g);
  let g_ip = 0.5*(c_t + sqrt(c_t*(c_t + 4.0*t_1)));
  let g_ipp2 = -(m_1 * pow(g_ip/m, 1.0/g)) / (pow(g_ip/m, 1.0/g) - 1.0);
  let w_2 = c / g_ipp2;
  let s_2 = w_2 * m_1;
  let u_2 = pow((r_hit/m_1)/((r_hit/m_1) + w_2), g);
  let m_2 = m_1 / u_2;
  return vec3f(m_2, s_2, g);
}
fn tonescale(x: f32, p: vec3f) -> f32 {
  let xx = max(x, 0.0);
  return p.x * pow(xx/(xx + p.y), p.z); // in n_r units (1.0 = 100 nit)
}

// ratio-preserving application + simple gamut compression toward achromatic
fn applyACES2(rgbAP1: vec3f, Lp: f32, hdr: bool) -> vec3f {
  let p = acesTonescaleParams(Lp);
  let n = max(max(rgbAP1.r, max(rgbAP1.g, rgbAP1.b)), 1e-6);
  let t = tonescale(n, p);
  var outc = rgbAP1 * (t / n);
  // chroma compression near peak
  let sat = clamp(1.0 - pow(t/(Lp/100.0), 4.0)*0.35, 0.0, 1.0) * u.outp.z;
  let outLum = dot(outc, vec3f(0.272229, 0.674082, 0.053689));
  outc = mix(vec3f(outLum), outc, sat);
  var disp = M_AP1_TO_709 * outc;
  disp = max(disp, vec3f(0.0));
  if (hdr) {
    return disp; // extended linear, 1.0 = SDR white (100 nit ref)
  }
  return srgbOETF(disp / 1.0); // SDR: m_2 caps near 1.0 for Lp=100
}

// ---------------------------------------------------------------- dust & scratches
fn dustScratch(uv: vec2f, frame: f32) -> vec2f {
  // returns (printDust darkening, negDust brightening)
  var dark = 0.0; var bright = 0.0;
  let px = uv * u.srcSize.xy;
  if (u.fx.y > 0.0001) {
    let fseed = u32(frame);
    let count = u32(clamp(u.fx.y * 24.0, 0.0, 48.0));
    for (var i = 0u; i < count; i++) {
      var st = hash1(vec3u(i, fseed, 0xD0570000u));
      let dx = nextRand(&st)*u.srcSize.x;
      let dy = nextRand(&st)*u.srcSize.y;
      let sz = 0.5 + nextRand(&st)*2.6;
      let kind = nextRand(&st);
      let d = distance(px, vec2f(dx,dy));
      let m = smoothstep(sz, sz*0.3, d);
      if (kind < 0.5) { dark += m; } else { bright += m; }
    }
  }
  if (u.fx.z > 0.0001) {
    let life = floor(frame/18.0);
    var st = hash1(vec3u(u32(life), 0x5C4A7Cu, 0u));
    if (nextRand(&st) < u.fx.z) {
      let sx = nextRand(&st)*u.srcSize.x;
      let wob = (valueNoiseGauss(vec2f(px.y*0.02, frame*0.3), 77u))*1.5;
      let d = abs(px.x - sx + wob);
      bright += smoothstep(0.9, 0.2, d)*0.6;
    }
  }
  return vec2f(clamp(dark,0.0,1.0), clamp(bright,0.0,1.0));
}

// ---------------------------------------------------------------- fragment
@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let frame = u.srcSize.w;
  // zoom/pan (view -> source uv), then gate weave offset in source pixels
  let zoom = max(u.zoomPan.x, 0.05);
  var uv = (in.uv - 0.5) / zoom + 0.5 + u.zoomPan.yz;
  uv += u.exposure.zw / u.srcSize.xy;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    return vec4f(0.02, 0.02, 0.025, 1.0);
  }
  let pixPos = uv * u.srcSize.xy;

  let showMode = u.outp.w;
  let split = u.view.z;
  let isOrig = (split > 0.0001 && in.uv.x < split) || showMode == 1.0;

  let hdr = u.outp.x > 0.5;
  let Lp = select(100.0, u.outp.y, hdr);

  // ---- original passthrough (still through ACES output for fair compare)
  if (isOrig) {
    let ap1 = sampleSceneLinear(uv);
    var o = applyACES2(ap1, Lp, hdr);
    return vec4f(o, 1.0);
  }

  if (u.dir.w > 0.5) { // film bypass
    let ap1 = sampleSceneLinear(uv);
    return vec4f(applyACES2(ap1, Lp, hdr), 1.0);
  }

  // ---- 1+2. development (exposure, halation, H&D) was rendered into devTex by
  // pass A at source resolution; here we only realize the grain on top of it.
  let dev4 = textureSampleLevel(devTex, srcSamp, uv, 0.0);
  var pT = dev4.xyz;

  let mono = u.layerSig.w > 0.5;
  var pG : vec3f;
  let mcMode = u.grain0.x < 0.5;
  if (mono) {
    // single silver layer, luminance-driven, fully correlated across channels
    let lum = dot(pT, vec3f(0.30,0.55,0.15));
    var g : f32;
    if (mcMode) {
      // deviation at reference p=0.5, rescaled to the local Bernoulli variance
      g = lum + tileDeviation(pixPos, 0u) * 2.0 * sqrt(max(lum*(1.0-lum), 0.0));
    }
    else { g = grainFast(pixPos, lum, 3u, u.layerR.x); }
    pG = clamp(pT + vec3f(g - lum), vec3f(0.0), vec3f(1.0));
  } else {
    if (mcMode) {
      let d = vec3f(
        tileDeviation(pixPos, 0u),
        tileDeviation(pixPos, 1u),
        tileDeviation(pixPos, 2u));
      let amp = 2.0 * sqrt(max(pT * (vec3f(1.0) - pT), vec3f(0.0)));
      pG = clamp(pT + d * amp, vec3f(0.0), vec3f(1.0));
      // chroma separation control: project grain deviation onto luma when < 1
      let dev = pG - pT;
      let lumDev = dot(dev, vec3f(0.30, 0.55, 0.15));
      pG = mix(pT + vec3f(lumDev), pG, u.zoomPan.w);
    } else {
      pG = vec3f(
        grainFast(pixPos, pT.x, 0u, u.layerR.x),
        grainFast(pixPos, pT.y, 1u, u.layerR.y),
        grainFast(pixPos, pT.z, 2u, u.layerR.z));
    }
  }

  // tone-weighted grain intensity (shadow/mid/high of the POSITIVE image ~ 1-p)
  let pos = 1.0 - pT;
  let lumPos = dot(pos, vec3f(0.30,0.55,0.15));
  let wS = smoothstep(0.5, 0.0, lumPos)*u.grainMisc.y;
  let wM = (1.0 - abs(lumPos-0.5)*2.0)*u.grainMisc.z;
  let wH = smoothstep(0.5, 1.0, lumPos)*u.grainMisc.w;
  let gw = clamp((wS+wM+wH), 0.0, 2.0) * u.grainMisc.x;
  var p = mix(pT, pG, clamp(gw, 0.0, 1.0)) + max(gw-1.0, 0.0)*(pG-pT);

  // ---- 3. DIR couplers: development inhibition from neighbor layers
  // (inhibition: a strongly developing layer releases inhibitors that suppress
  //  the other layers -> increased color separation / saturation on the negative)
  let dirS = u.dir.x;
  let mean3 = (p.x+p.y+p.z)/3.0;
  p = clamp(p + dirS*(p - vec3f(mean3)), vec3f(0.0), vec3f(1.0));

  // ---- 4. negative densities
  let Dneg = vec3f(
    u.curveR.z + p.x*(u.curveR.w - u.curveR.z),
    u.curveG.z + p.y*(u.curveG.w - u.curveG.z),
    u.curveB.z + p.z*(u.curveB.w - u.curveB.z));

  if (showMode == 2.0) { // show the negative itself (orange mask approx)
    let T = pow(vec3f(10.0), -Dneg) * vec3f(1.0, 0.55, 0.35);
    return vec4f(srgbOETF(clamp(T*2.2, vec3f(0),vec3f(1))), 1.0);
  }

  // ---- 5. print exposure through printer lights
  // u.dir.y = overall gain computed on the CPU so that mid gray maps to 0.18
  var outAP1 : vec3f;
  if (u.printL.w > 0.5) {
    // "scan of negative": log inversion of the negative (video-style transfer)
    outAP1 = pow(vec3f(10.0), Dneg - u.printL.xyz) * u.dir.y;
  } else {
    let Eprint = pow(vec3f(10.0), -(Dneg) + u.printL.xyz);
    let logEp = log(max(Eprint, vec3f(1e-6)))/log(10.0);
    let pp = vec3f(
      devFraction(logEp.x, u.printCrv),
      devFraction(logEp.y, u.printCrv),
      devFraction(logEp.z, u.printCrv));
    // print stock is also negative-working: more print exposure -> more density.
    // The positive image appears because a dense (bright-scene) negative passes little light.
    let Dprint = u.printCrv.z + pp*(u.printCrv.w - u.printCrv.z);
    outAP1 = pow(vec3f(10.0), -Dprint) * u.dir.y;
  }

  // ---- 5b. dark-surround -> monitor compensation (Bartleson-Breneman):
  // the neg*print chain carries theatrical system gamma (~1.5) meant for a
  // dark cinema. Viewed on a monitor it reads as crushed blacks and extra
  // saturation, so unwind part of it around mid gray.
  if (u.printL.w <= 0.5) {
    let sg = max(u.fx.w, 1.0);
    outAP1 = 0.18 * pow(max(outAP1, vec3f(0.0)) / 0.18, vec3f(1.0 / sg));
  }

  // ---- 6. dust & scratches
  let ds = dustScratch(uv, frame);
  outAP1 = mix(outAP1, vec3f(0.002), ds.x);
  outAP1 = mix(outAP1, vec3f(min(Lp/100.0, 2.0)*0.9), ds.y);

  // ---- 7. vignette
  let vc = (in.uv - 0.5) * vec2f(u.view.x/u.view.y, 1.0) * 1.4142;
  outAP1 *= 1.0 - u.fx.x * smoothstep(0.5, 1.4, length(vc));

  // ---- 8. ACES 2.0 output transform
  var o = applyACES2(outAP1, Lp, hdr);

  // split line
  if (split > 0.0001 && abs(in.uv.x - split) < 0.0012) { o = vec3f(1.0,0.85,0.2); }
  return vec4f(o, 1.0);
}
`;
