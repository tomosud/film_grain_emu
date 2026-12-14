// Film stock definitions.
// Each negative stock: 3 emulsion layers (R-sensitive -> cyan dye, G -> magenta, B -> yellow).
//  - sens: 3x3 spectral sensitivity / crosstalk matrix (rows = layers, cols = scene RGB)
//  - curve[layer]: { logE0 (speed offset), k (slope of logistic), Dmin, Dmax }
//  - grainUm[layer]: mean developed grain/dye-cloud radius in micrometers
//  - grainSig[layer]: lognormal sigma of radius
//  - dir: DIR coupler inter-layer inhibition strength (0..~0.35)
//  - halation: { strength, radiusUm, threshold, tint } (remjet-backed stocks: low)
//  - mono: true for B&W silver stocks (single layer, correlated)

export const FILM_STOCKS = {
  'vision3-500t': {
    name: 'Kodak Vision3 500T 5219',
    sens: [ [1.00, 0.10, 0.03], [0.12, 1.00, 0.10], [0.04, 0.14, 1.00] ],
    curve: [
      { off: 0, k: 1.05, Dmin: 0.18, Dmax: 2.30 }, // γ≈0.55 (実測準拠: k = 4γ/ΔD)
      { off: 0, k: 1.05, Dmin: 0.55, Dmax: 2.60 },
      { off: 0, k: 1.10, Dmin: 0.85, Dmax: 2.85 },
    ],
    grainUm: [4.4, 4.0, 5.6], grainSig: [0.38, 0.38, 0.42],
    dir: 0.10,
    halation: { strength: 0.10, radiusUm: 220, threshold: 1.2, tint: [1.0, 0.35, 0.12] },
  },
  'vision3-50d': {
    name: 'Kodak Vision3 50D 5203',
    sens: [ [1.00, 0.08, 0.02], [0.10, 1.00, 0.08], [0.03, 0.12, 1.00] ],
    curve: [
      { off: 0, k: 1.05, Dmin: 0.18, Dmax: 2.25 }, // γ≈0.55
      { off: 0, k: 1.10, Dmin: 0.55, Dmax: 2.55 },
      { off: 0, k: 1.10, Dmin: 0.85, Dmax: 2.80 },
    ],
    grainUm: [2.6, 2.4, 3.4], grainSig: [0.32, 0.32, 0.36],
    dir: 0.08,
    halation: { strength: 0.06, radiusUm: 180, threshold: 1.4, tint: [1.0, 0.35, 0.12] },
  },
  'eastman-5247': {
    name: 'Eastman 100T 5247 (1980)',
    sens: [ [1.00, 0.14, 0.05], [0.16, 1.00, 0.14], [0.06, 0.18, 1.00] ],
    curve: [
      { off: 0, k: 1.30, Dmin: 0.22, Dmax: 2.10 }, // γ≈0.60 (1980年世代はやや高め)
      { off: 0, k: 1.35, Dmin: 0.60, Dmax: 2.40 },
      { off: 0, k: 1.40, Dmin: 0.90, Dmax: 2.60 },
    ],
    grainUm: [5.2, 4.8, 6.6], grainSig: [0.42, 0.42, 0.46],
    dir: 0.06,
    halation: { strength: 0.16, radiusUm: 260, threshold: 1.0, tint: [1.0, 0.40, 0.15] },
  },
  'vision2-200t': {
    name: 'Kodak Vision2 200T 5217',
    sens: [ [1.00, 0.11, 0.03], [0.13, 1.00, 0.11], [0.04, 0.15, 1.00] ],
    curve: [
      { off: 0, k: 1.05, Dmin: 0.18, Dmax: 2.25 }, // γ≈0.55
      { off: 0, k: 1.10, Dmin: 0.55, Dmax: 2.55 },
      { off: 0, k: 1.10, Dmin: 0.85, Dmax: 2.80 },
    ],
    grainUm: [3.6, 3.3, 4.6], grainSig: [0.36, 0.36, 0.40],
    dir: 0.08,
    halation: { strength: 0.08, radiusUm: 200, threshold: 1.3, tint: [1.0, 0.36, 0.13] },
  },
  'tri-x': {
    name: 'Kodak Tri-X 400 (B&W)',
    mono: true,
    sens: [ [0.35, 0.50, 0.15], [0.35, 0.50, 0.15], [0.35, 0.50, 0.15] ],
    curve: [
      { off: 0, k: 1.30, Dmin: 0.10, Dmax: 2.10 },
      { off: 0, k: 1.30, Dmin: 0.10, Dmax: 2.10 },
      { off: 0, k: 1.30, Dmin: 0.10, Dmax: 2.10 },
    ],
    grainUm: [5.8, 5.8, 5.8], grainSig: [0.44, 0.44, 0.44],
    dir: 0.0,
    halation: { strength: 0.14, radiusUm: 240, threshold: 1.1, tint: [1.0, 0.9, 0.8] },
  },
  'double-x': {
    name: 'Eastman Double-X 5222 (B&W)',
    mono: true,
    sens: [ [0.38, 0.48, 0.14], [0.38, 0.48, 0.14], [0.38, 0.48, 0.14] ],
    curve: [
      { off: 0, k: 1.35, Dmin: 0.10, Dmax: 2.20 },
      { off: 0, k: 1.35, Dmin: 0.10, Dmax: 2.20 },
      { off: 0, k: 1.35, Dmin: 0.10, Dmax: 2.20 },
    ],
    grainUm: [4.8, 4.8, 4.8], grainSig: [0.40, 0.40, 0.40],
    dir: 0.0,
    halation: { strength: 0.12, radiusUm: 220, threshold: 1.2, tint: [1.0, 0.9, 0.8] },
  },
};

// Print stocks (positive). Logistic H&D in print-exposure domain.
export const PRINT_STOCKS = {
  // midD: aim print density of mid gray (spec LAD ~1.09). Centering the
  // logistic ON mid gray would put mid at (Dmin+Dmax)/2 ≈ 1.8 and shove all
  // scene shadows into the shoulder: lifted, flattened blacks.
  '2383': { name: 'Kodak Vision 2383', curve: { off: 0, k: 3.7, Dmin: 0.05, Dmax: 3.6 }, midD: 1.09, lights: [0.00, 0.00, 0.00] },
  '2393': { name: 'Kodak Premier 2393', curve: { off: 0, k: 3.6, Dmin: 0.04, Dmax: 4.0 }, midD: 1.09, lights: [0.00, 0.00, 0.00] },
  'scan': { name: 'ネガスキャン (プリントなし)', scan: true, lights: [0.0, 0.0, 0.0] },
};

// Film gauge: width of the exposed frame in mm -> grain size in pixels
export const GAUGES = {
  '35mm-academy': { name: '35mm Academy (22mm)', frameWidthMm: 22.0 },
  '35mm-s35':     { name: 'Super 35 (24.9mm)',   frameWidthMm: 24.9 },
  '16mm':         { name: '16mm (10.3mm)',        frameWidthMm: 10.3 },
  's8mm':         { name: 'Super 8 (5.8mm)',      frameWidthMm: 5.8 },
};

export const DEFAULTS = {
  stock: 'vision3-500t',
  print: '2393',
  gauge: '35mm-academy',
  exposure: -0.3,
  grainMode: 0,          // 0 = Monte Carlo (Boolean model), 1 = analytic approx
  samples: 32,
  blurSigmaUm: 25,       // scanner/printer+HVS Gaussian filter sigma in micrometers
  grainIntensity: 0.92,
  sizeMul: 1.15,
  fastGain: 1.25,
  chromaSep: 0.46,
  autoPerf: true,
  toneS: 0.0, toneM: 1.1, toneH: 1.35,
  dirScale: 1.0,
  halScale: 1.1,
  weave: 1.25,           // gate weave amplitude (px at 1080p-ish)
  flicker: 0.025,
  vignette: 0.12,
  dust: 0.08,
  scratch: 0.0,
  satTrim: 1.28,
  surround: 1.35,       // dark-surround (theatrical) -> monitor gamma compensation
  plR: 0, plG: -0.02, plB: 0, // printer-light trims
  hdr: false,
  peakNits: 1000,
};
