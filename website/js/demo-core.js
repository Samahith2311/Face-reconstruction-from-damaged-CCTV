/* Toy damage + selection model for the showcase page.
   Pure functions on grayscale Float32Arrays (values 0..1), no DOM, so Node can run it too.
   It is NOT the ForensiFace selector: it scores a frame by how closely it still matches
   the clean chart, which the real selector never sees. */
(function (root) {
  "use strict";

  var W = 160, H = 120, FRAMES = 24, KEEP = 6, MIN_RELIABLE = 3;
  var RELIABLE = 0.6, DETECTED = 0.38;

  function rng(seed) { // mulberry32
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function between(r, lo, hi) { return lo + (hi - lo) * r(); }
  function gauss(r) {
    var u = 1 - r(), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Presets: toy settings in the spirit of the simulator's presets (README "Damage simulator").
  var PRESETS = {
    light:     { down: 2, blur: [0, 0.6], motionP: 0,   motion: [0, 0],  noise: [0.02, 0.04], block: [0.05, 0.15], occP: 0,    drop: 0,    cracks: 0, fade: 0 },
    medium:    { down: 4, blur: [0.4, 1], motionP: 0.3, motion: [2, 5],  noise: [0.04, 0.08], block: [0.2, 0.4],   occP: 0.12, drop: 0.08, cracks: 0, fade: 0 },
    severe:    { down: 4, blur: [0.6, 1.4], motionP: 0.5, motion: [3, 8], noise: [0.07, 0.12], block: [0.3, 0.55], occP: 0.22, drop: 0.14, cracks: 3, fade: 0 },
    destroyed: { down: 8, blur: [1.2, 2.4], motionP: 0.6, motion: [5, 10], noise: [0.12, 0.2], block: [0.5, 0.8], occP: 0.32, drop: 0.2, cracks: 6, fade: 0.3 }
  };

  // Clean test chart: Siemens star, bar groups, grey wedge, fiducials. 2x2 supersampled.
  function chart(dx, dy, rot) {
    var out = new Float32Array(W * H);
    var cx = 52 + dx, cy = 58 + dy, R = 40;
    for (var y = 0; y < H; y++) {
      for (var x = 0; x < W; x++) {
        var acc = 0;
        for (var sy = 0; sy < 2; sy++) for (var sx = 0; sx < 2; sx++) {
          var px = x + 0.25 + sx * 0.5, py = y + 0.25 + sy * 0.5, v = 0.78;
          var ox = px - cx, oy = py - cy, d = Math.sqrt(ox * ox + oy * oy);
          if (d < R) {
            var ang = Math.atan2(oy, ox) + rot;
            v = (Math.floor(((ang + Math.PI * 4) / (2 * Math.PI)) * 24) % 2) ? 0.12 : 0.9;
            if (d < 3) v = 0.5;
          } else if (d < R + 1.5) v = 0.2;
          var bx = px - (104 + dx), by = py - (20 + dy);
          if (bx >= 0 && bx < 44 && by >= 0 && by < 60) {
            var group = Math.floor(by / 20), period = [8, 5, 3][group];
            v = (Math.floor(bx / (period / 2)) % 2) ? 0.88 : 0.1;
          }
          var wy = py - (92 + dy), wx = px - (100 + dx);
          if (wy >= 0 && wy < 14 && wx >= 0 && wx < 54) v = 0.05 + Math.floor(wx / 9) * 0.17;
          var fx = [8, W - 14, 8, W - 14], fy = [6, 6, H - 12, H - 12];
          for (var f = 0; f < 4; f++) {
            if (px >= fx[f] && px < fx[f] + 6 && py >= fy[f] && py < fy[f] + 6) v = 0.04;
          }
          acc += v;
        }
        out[y * W + x] = acc / 4;
      }
    }
    return out;
  }

  function boxBlur(img, rx, ry) {
    var tmp = new Float32Array(W * H), out = new Float32Array(W * H), x, y, k, s, n;
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      s = 0; n = 0;
      for (k = -rx; k <= rx; k++) { var xx = Math.min(W - 1, Math.max(0, x + k)); s += img[y * W + xx]; n++; }
      tmp[y * W + x] = s / n;
    }
    for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
      s = 0; n = 0;
      for (k = -ry; k <= ry; k++) { var yy = Math.min(H - 1, Math.max(0, y + k)); s += tmp[yy * W + x]; n++; }
      out[y * W + x] = s / n;
    }
    return out;
  }

  function resample(img, f) { // box down by f, bilinear back up
    var w = Math.floor(W / f), h = Math.floor(H / f), small = new Float32Array(w * h), out = new Float32Array(W * H);
    for (var y = 0; y < h; y++) for (var x = 0; x < w; x++) {
      var s = 0;
      for (var j = 0; j < f; j++) for (var i = 0; i < f; i++) s += img[(y * f + j) * W + x * f + i];
      small[y * w + x] = s / (f * f);
    }
    for (var Y = 0; Y < H; Y++) for (var X = 0; X < W; X++) {
      var gx = Math.min(w - 1.001, Math.max(0, (X + 0.5) / f - 0.5)), gy = Math.min(h - 1.001, Math.max(0, (Y + 0.5) / f - 0.5));
      var x0 = Math.floor(gx), y0 = Math.floor(gy), tx = gx - x0, ty = gy - y0;
      var a = small[y0 * w + x0], b = small[y0 * w + x0 + 1], c = small[(y0 + 1) * w + x0], d = small[(y0 + 1) * w + x0 + 1];
      out[Y * W + X] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
    }
    return out;
  }

  function blockLoss(img, amount) { // JPEG-like: pull each 8x8 block toward its mean
    for (var by = 0; by < H; by += 8) for (var bx = 0; bx < W; bx += 8) {
      var s = 0, n = 0, x, y;
      for (y = by; y < by + 8 && y < H; y++) for (x = bx; x < bx + 8 && x < W; x++) { s += img[y * W + x]; n++; }
      var m = s / n;
      for (y = by; y < by + 8 && y < H; y++) for (x = bx; x < bx + 8 && x < W; x++) img[y * W + x] += (m - img[y * W + x]) * amount;
    }
  }

  function crackLines(seed, n) { // persistent lens cracks for a whole clip
    var r = rng(seed * 7 + 3), lines = [];
    var ox = between(r, 30, 130), oy = between(r, 20, 100);
    for (var i = 0; i < n; i++) {
      var pts = [[ox, oy]], ang = r() * Math.PI * 2, x = ox, y = oy;
      for (var s = 0; s < 8; s++) { ang += between(r, -0.5, 0.5); x += Math.cos(ang) * 12; y += Math.sin(ang) * 12; pts.push([x, y]); }
      lines.push(pts);
      if (i === 2) { ox = between(r, 30, 130); oy = between(r, 20, 100); }
    }
    return lines;
  }
  function drawCracks(img, lines) {
    lines.forEach(function (pts) {
      for (var i = 1; i < pts.length; i++) {
        var a = pts[i - 1], b = pts[i], steps = 24;
        for (var t = 0; t <= steps; t++) {
          var x = Math.round(a[0] + (b[0] - a[0]) * t / steps), y = Math.round(a[1] + (b[1] - a[1]) * t / steps);
          if (x >= 0 && x < W && y >= 0 && y < H) img[y * W + x] = 0.03;
        }
      }
    });
  }

  function ncc(a, b) {
    var n = a.length, ma = 0, mb = 0, i;
    for (i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    var sab = 0, saa = 0, sbb = 0;
    for (i = 0; i < n; i++) { var da = a[i] - ma, db = b[i] - mb; sab += da * db; saa += da * da; sbb += db * db; }
    return saa > 1e-9 && sbb > 1e-9 ? sab / Math.sqrt(saa * sbb) : 0;
  }

  // One run: 24 frames of the moving chart, damaged with a preset and seed, then selected.
  function run(presetName, seed) {
    var p = PRESETS[presetName], r = rng(seed * 1000 + presetName.length), cracks = crackLines(seed, p.cracks);
    var frames = [];
    for (var i = 0; i < FRAMES; i++) {
      var t = i / (FRAMES - 1);
      var clean = chart(Math.round(Math.sin(t * 5) * 4), Math.round(Math.cos(t * 3) * 3), t * 0.6);
      var f = { index: i, clean: clean, img: null, state: "", score: 0, reason: "" };
      if (r() < p.drop) {
        f.img = new Float32Array(W * H); f.state = "dropped"; f.reason = "frame dropped";
        frames.push(f); continue;
      }
      var img = resample(clean, p.down);
      var b = Math.round(between(r, p.blur[0], p.blur[1]));
      if (b > 0) img = boxBlur(img, b, b);
      if (r() < p.motionP) img = boxBlur(img, Math.round(between(r, p.motion[0], p.motion[1])), 0);
      blockLoss(img, between(r, p.block[0], p.block[1]));
      var sigma = between(r, p.noise[0], p.noise[1]);
      for (var k = 0; k < img.length; k++) img[k] += gauss(r) * sigma;
      if (r() < p.occP) {
        var ow = Math.round(between(r, 30, 70)), oh = Math.round(between(r, 24, 60));
        var ox = Math.round(between(r, 0, W - ow)), oy = Math.round(between(r, 0, H - oh));
        for (var yy = oy; yy < oy + oh; yy++) for (var xx = ox; xx < ox + ow; xx++) img[yy * W + xx] = 0.08;
      }
      if (p.cracks) drawCracks(img, cracks);
      if (p.fade && t > 1 - p.fade) {
        var g = Math.max(0, 1 - (t - (1 - p.fade)) / p.fade * 1.15);
        for (var q = 0; q < img.length; q++) img[q] *= g;
      }
      for (var c = 0; c < img.length; c++) img[c] = Math.min(1, Math.max(0, img[c]));
      f.img = img;
      f.score = ncc(img, clean);
      if (f.score < DETECTED) { f.state = "rejected"; f.reason = "chart not found"; }
      else if (f.score < RELIABLE) { f.state = "weak"; f.reason = "found, below the reliability floor"; }
      else { f.state = "reliable"; }
      frames.push(f);
    }
    var reliable = frames.filter(function (f) { return f.state === "reliable"; });
    var abstain = reliable.length < MIN_RELIABLE;
    if (!abstain) {
      reliable.slice().sort(function (a, b) { return b.score - a.score; }).slice(0, KEEP)
        .forEach(function (f) { f.state = "kept"; });
    }
    return { preset: presetName, seed: seed, frames: frames, reliable: reliable.length, abstain: abstain,
             kept: abstain ? 0 : Math.min(KEEP, reliable.length) };
  }

  var api = { W: W, H: H, FRAMES: FRAMES, KEEP: KEEP, MIN_RELIABLE: MIN_RELIABLE, RELIABLE: RELIABLE,
              DETECTED: DETECTED, PRESETS: PRESETS, run: run };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ToyDemo = api;
})(this);
