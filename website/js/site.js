/* ForensiFace showcase: reveals, the toy demo, the page chain verifier, copy buttons.
   No network access of any kind. */
(function () {
  "use strict";
  var doc = document, root = doc.documentElement;
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var hasIO = "IntersectionObserver" in window;
  function $(s, el) { return (el || doc).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || doc).querySelectorAll(s)); }

  if (!reduce && hasIO) root.classList.add("js");

  /* ---------- reveals ---------- */
  if (!reduce && hasIO) {
    var revealSel = [".sec .eyebrow", ".sec h2", ".sec .intro", ".hero-grid", ".split", ".demo",
      "#results .table-scroll", ".chart", ".results-more", ".recovery", ".shots", ".limits",
      ".use", ".disclaimer", ".run-grid", ".tags"].join(",");
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); }
      });
    }, { threshold: 0.15, rootMargin: "0px 0px -5% 0px" });
    $$(revealSel).forEach(function (el) {
      if (el.closest(".hero")) return; // the statement is visible at once
      el.classList.add("reveal"); seen.observe(el);
    });
    $$(".chain .step").forEach(function (el, i) { el.style.setProperty("--i", i); });
    $$(".bars .bar").forEach(function (el, i) { el.style.setProperty("--i", i); });
    $$(".chain, .bars, .ci").forEach(function (el) { seen.observe(el); });
  }

  /* ---------- current section in the nav ---------- */
  if (hasIO) {
    var links = {};
    $$(".nav a").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    var navIO = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var a = links[e.target.id];
        if (!a) { // the opening statement has no nav entry: clear the marker there
          if (e.isIntersecting) $$(".nav a[aria-current]").forEach(function (x) { x.removeAttribute("aria-current"); });
          return;
        }
        if (e.isIntersecting) {
          $$(".nav a[aria-current]").forEach(function (x) { x.removeAttribute("aria-current"); });
          a.setAttribute("aria-current", "true");
        }
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    $$("section[id]").forEach(function (s) { navIO.observe(s); });
  }

  /* ---------- toy demo ---------- */
  var T = window.ToyDemo, strip = $("#strip"), form = $("#demo-form");
  if (T && strip && form) {
    var seed = 42, tiles = [];
    for (var i = 0; i < T.FRAMES; i++) {
      var tile = doc.createElement("div");
      tile.className = "tile";
      var c = doc.createElement("canvas");
      c.width = T.W; c.height = T.H;
      c.setAttribute("aria-hidden", "true");
      var l = doc.createElement("span");
      l.className = "tile-l";
      tile.appendChild(c); tile.appendChild(l); strip.appendChild(tile);
      tiles.push({ el: tile, ctx: c.getContext("2d"), label: l });
    }
    var WORD = { kept: "kept", reliable: "reliable", weak: "weak", rejected: "lost", dropped: "drop" };

    var paint = function (t, f) {
      var img = t.ctx.createImageData(T.W, T.H), d = img.data;
      for (var p = 0; p < f.img.length; p++) {
        var v = Math.round(f.img[p] * 255);
        d[4 * p] = v; d[4 * p + 1] = v; d[4 * p + 2] = Math.min(255, v + 4); d[4 * p + 3] = 255;
      }
      t.ctx.putImageData(img, 0, 0);
      if (f.state === "dropped") {
        t.ctx.fillStyle = "#A9B3BB";
        t.ctx.font = "500 18px monospace";
        t.ctx.textAlign = "center";
        t.ctx.fillText("no frame", T.W / 2, T.H / 2 + 6);
      }
    };

    var render = function () {
      var preset = (form.querySelector("input[name=preset]:checked") || {}).value || "medium";
      var r = T.run(preset, seed);
      r.frames.forEach(function (f, k) {
        var t = tiles[k];
        paint(t, f);
        t.el.className = "tile " + f.state;
        var num = "f" + (k < 10 ? "0" : "") + k;
        t.label.innerHTML = "<span>" + num + "</span><span>" + WORD[f.state] + "</span>";
      });
      var counts = { kept: 0, reliable: 0, weak: 0, rejected: 0, dropped: 0 };
      r.frames.forEach(function (f) { counts[f.state]++; });
      strip.classList.toggle("is-abstain", r.abstain);
      var v = $("#demo-verdict");
      v.className = "verdict " + (r.abstain ? "is-stop" : "is-pass");
      var reliableAll = counts.kept + counts.reliable;
      var head = r.abstain
        ? '<p class="verdict-word">STOP · INSUFFICIENT EVIDENCE</p><p class="verdict-line">' + reliableAll +
          " reliable frame" + (reliableAll === 1 ? "" : "s") + ", " + T.MIN_RELIABLE + " needed. Nothing is kept, fused or enhanced.</p>"
        : '<p class="verdict-word">PASS · RELIABLE CHART FOUND</p><p class="verdict-line">' + r.kept + " of " + T.FRAMES +
          " frames kept, the best-matching reliable ones. Nothing has been enhanced.</p>";
      v.innerHTML = head + '<p class="counts"><span><b>' + reliableAll + "</b>reliable</span><span><b>" + counts.weak +
        "</b>weak</span><span><b>" + counts.rejected + "</b>lost</span><span><b>" + counts.dropped + "</b>dropped</span></p>";
      strip.setAttribute("aria-label", "24 frames of a drawn test chart with " + preset + " damage, seed " + seed + ". " +
        (r.abstain ? "The toy selector abstains: insufficient evidence." : r.kept + " frames kept."));
      $("#seed-v").textContent = String(seed);
    };

    var swap = function () {
      if (reduce) { render(); return; }
      strip.classList.add("is-swapping");
      window.setTimeout(function () {
        render();
        window.requestAnimationFrame(function () { strip.classList.remove("is-swapping"); });
      }, 120);
    };
    form.addEventListener("change", swap);
    form.addEventListener("submit", function (e) { e.preventDefault(); });
    $$(".seed-b", form).forEach(function (b) {
      b.addEventListener("click", function () {
        seed += Number(b.getAttribute("data-seed"));
        if (seed < 1) seed = 99;
        if (seed > 99) seed = 1;
        swap();
      });
    });
    render();
  }

  /* ---------- page chain verifier ---------- */
  var GENESIS = new Array(65).join("0");
  function sectionText(sec) {
    var c = sec.cloneNode(true);
    $$(".stamp, [data-unhashed]", c).forEach(function (n) { n.parentNode.removeChild(n); });
    return c.textContent.replace(/\s+/g, " ").trim();
  }
  function short(h) { return h.slice(0, 12) + "…" + h.slice(-6); }
  var verifyBtn = $("#verify-btn"), tamperBtn = $("#tamper-btn"), ledger = $("#ledger");

  function verify() {
    if (!window.sha256 || !ledger) return;
    var secs = $$("section[data-link]");
    var prev = GENESIS, firstBad = -1, rows = [];
    secs.forEach(function (sec, i) {
      var stamp = $(".stamp", sec);
      var published = $("[data-hash]", stamp).textContent.trim();
      var publishedPrev = $("[data-prev]", stamp).textContent.trim();
      var text = sectionText(sec);
      var now = window.sha256(prev + "\n" + text);
      var state = "ok";
      if (now !== published) {
        state = window.sha256(publishedPrev + "\n" + text) === published ? "broken" : "changed";
        if (firstBad < 0) firstBad = i;
      }
      rows.push({ i: i, name: $(".stamp-k", stamp).textContent.split("·")[1].trim(), state: state, now: now, sec: sec, stamp: stamp });
      prev = now;
    });
    var html = "<ol>";
    rows.forEach(function (r) {
      var word = r.state === "ok" ? '<span class="st-ok">OK</span>'
        : r.state === "changed" ? '<span class="st-bad">CHANGED</span>' : '<span class="st-bad">BROKEN</span>';
      var note = r.state === "ok" ? "matches its stamp"
        : r.state === "changed" ? "its text no longer matches its stamp" : "its text is intact, but an earlier link changed";
      html += "<li><span>" + r.i + "</span><span>" + r.name + "</span>" + word +
        '<span class="lh">' + short(r.now) + " · " + note + "</span></li>";
    });
    html += "</ol>";
    html += firstBad < 0
      ? '<p class="ledger-sum st-ok">PASS: INTEGRITY VERIFIED. ' + rows.length + " links, chain intact.</p>"
      : '<p class="ledger-sum st-bad">FAIL: link ' + firstBad + " changed" +
        (firstBad < rows.length - 1 ? "; every later link no longer chains to the stamps." : ".") + "</p>";
    ledger.innerHTML = html;
    rows.forEach(function (r, k) {
      var mark = $(".mark", r.sec);
      var apply = function () {
        mark.classList.toggle("is-ok", r.state === "ok");
        mark.classList.toggle("is-bad", r.state !== "ok");
        r.stamp.classList.toggle("is-bad", r.state !== "ok");
      };
      if (reduce) apply(); else window.setTimeout(apply, k * 60);
    });
  }
  if (verifyBtn) verifyBtn.addEventListener("click", verify);
  if (tamperBtn) {
    tamperBtn.addEventListener("click", function () {
      var span = $("[data-tamper]");
      var on = tamperBtn.getAttribute("aria-pressed") !== "true";
      span.textContent = on ? "PASS" : "FAIL";
      span.className = "v " + (on ? "v-pass" : "v-fail");
      tamperBtn.setAttribute("aria-pressed", on ? "true" : "false");
      tamperBtn.textContent = on ? "Restore FAIL" : "Flip F1 from FAIL to PASS";
      verify();
    });
  }

  /* ---------- copy buttons ---------- */
  $$("pre.code").forEach(function (pre) {
    var wrap = doc.createElement("div");
    wrap.className = "code-wrap";
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    var b = doc.createElement("button");
    b.type = "button"; b.className = "copy"; b.textContent = "Copy";
    b.setAttribute("data-unhashed", "");
    b.setAttribute("aria-label", "Copy these commands");
    b.addEventListener("click", function () {
      var text = pre.textContent;
      var done = function () { b.textContent = "Copied"; window.setTimeout(function () { b.textContent = "Copy"; }, 1500); };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () { b.textContent = "Select and copy"; });
      } else { b.textContent = "Select and copy"; }
    });
    wrap.appendChild(b);
  });
})();
