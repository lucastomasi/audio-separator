/* Premium shell polish. Gradio owns the widgets; this keeps chrome honest. */
(function () {
  var scheduled = false;
  var booting = false;
  var lastBoot = 0;

  function syncScheme() {
    var dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.classList.toggle("as-dark", dark);
    if (document.body) {
      document.body.classList.toggle("dark", dark);
    }
  }

  function unlockTitles() {
    var nodes = document.querySelectorAll(
      ".panel-title, .panel-title .prose, .panel-title .md, .hint, .hint .prose, .hint .md"
    );
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].style.setProperty("overflow", "visible", "important");
      nodes[i].style.setProperty("height", "auto", "important");
      nodes[i].style.setProperty("max-height", "none", "important");
    }
  }

  function unlockWelcome() {
    var card = document.querySelector(".welcome-card");
    if (!card || card.classList.contains("hide") || !card.innerText.trim()) {
      return;
    }
    var nodes = document.querySelectorAll(
      ".welcome-card, .welcome-copy, .welcome-copy .prose, .welcome-copy .md"
    );
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      el.style.setProperty("overflow", "visible", "important");
      el.style.setProperty("height", "auto", "important");
      el.style.setProperty("max-height", "none", "important");
      el.style.setProperty("min-height", "0", "important");
    }
  }

  var NAV_ICONS = {
    "1 Canción":
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 12.5V3.8l7-1.4v8.3"/><circle cx="4.4" cy="12.6" r="1.7"/><circle cx="11.4" cy="11.2" r="1.7"/></svg>',
    "2 Separar":
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h4.2L9 8l-1.8 3.5H3"/><path d="M13 4.5H8.8L7 8l1.8 3.5H13"/></svg>',
    "3 Convertir":
      '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="6" y="2.4" width="4" height="7.2" rx="2"/><path d="M4.2 8.2a3.8 3.8 0 0 0 7.6 0"/><path d="M8 12v1.8"/></svg>',
    "4 Unir":
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 5.2h4.2L9.2 8 7.2 10.8H3"/><path d="M13 5.2H8.8L6.8 8l2 2.8H13"/></svg>',
    "Cambiar letra":
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.2 12.8 4 10.2 11.2 3l1.8 1.8-7.2 7.2z"/><path d="M10.4 3.8 12.2 5.6"/></svg>',
    Acordes:
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3.5h10v9H3z"/><path d="M6.2 3.5v9M9.8 3.5v9M3 6.6h10M3 9.4h10"/></svg>',
    Entrenar:
      '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.2 12.2 8 3.6l4.8 8.6"/><path d="M5.2 9.4h5.6"/></svg>',
    Ajustes:
      '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="2.1"/><path d="M8 2.4v1.5M8 12.1v1.5M2.4 8h1.5M12.1 8h1.5M4 4l1.1 1.1M10.9 10.9 12 12M12 4l-1.1 1.1M5.1 10.9 4 12"/></svg>',
  };

  function revealTabs() {
    var roots = document.querySelectorAll("#main-tabs, #song-source-tabs, #settings-tabs");
    for (var r = 0; r < roots.length; r++) {
      var root = roots[r];
      var buttons = root.querySelectorAll('[role="tablist"] [role="tab"]');
      for (var i = 0; i < buttons.length; i++) {
        if (buttons[i].style.getPropertyValue("display") !== "flex") {
          buttons[i].style.setProperty("display", "flex", "important");
        }
        buttons[i].style.setProperty("visibility", "visible", "important");
        buttons[i].hidden = false;
        if (root.id === "main-tabs") {
          buttons[i].style.setProperty("height", "auto", "important");
          buttons[i].style.setProperty("max-height", "40px", "important");
        }
      }
      var wrappers = root.querySelectorAll(".tab-wrapper, .tab-container, [role='tablist']");
      var wideNav = window.innerWidth > 860;
      for (var w = 0; w < wrappers.length; w++) {
        var node = wrappers[w];
        var isMainWrap = root.id === "main-tabs" && node.classList.contains("tab-wrapper");
        node.style.setProperty("height", isMainWrap && wideNav ? "100%" : "auto", "important");
        node.style.setProperty("max-height", "none", "important");
        if (root.id === "main-tabs" && node.getAttribute("role") === "tablist") {
          node.style.setProperty("flex", "0 0 auto", "important");
        }
      }
      var menus = root.querySelectorAll(".overflow-menu");
      for (var m = 0; m < menus.length; m++) {
        menus[m].classList.add("hide");
        menus[m].style.setProperty("display", "none", "important");
      }
    }
    decorateSidebar();
  }

  function decorateSidebar() {
    var wrap = document.querySelector("#main-tabs > .tab-wrapper");
    var list = wrap && wrap.querySelector('[role="tablist"]:not(.visually-hidden)');
    if (!wrap || !list) return;
    if (!wrap.querySelector(".as-nav-label")) {
      var label = document.createElement("div");
      label.className = "as-nav-label";
      label.textContent = "Estudio";
      wrap.insertBefore(label, wrap.firstChild);
    }
    var tabs = list.querySelectorAll('[role="tab"]');
    for (var i = 0; i < tabs.length; i++) {
      var tab = tabs[i];
      var name = (tab.textContent || "").replace(/\s+/g, " ").trim();
      if (!tab.querySelector(".as-nav-icon") && NAV_ICONS[name]) {
        var icon = document.createElement("span");
        icon.className = "as-nav-icon";
        icon.innerHTML = NAV_ICONS[name];
        tab.insertBefore(icon, tab.firstChild);
      }
    }
    placeLicense();
  }

  function placeLicense() {
    var badge = document.querySelector(".premium-badge");
    var wrap = document.querySelector("#main-tabs > .tab-wrapper");
    var chrome = document.querySelector(".app-chrome");
    if (!badge || !wrap || !chrome) return;
    var wide = window.innerWidth > 860;
    if (wide) {
      if (badge.parentElement !== wrap) wrap.appendChild(badge);
    } else if (!chrome.contains(badge)) {
      chrome.appendChild(badge);
    }
  }

  function collapseWelcome() {
    var card = document.querySelector(".welcome-card");
    if (!card) return;
    var copy = card.querySelector(".welcome-copy, h3, button");
    var hidden = card.classList.contains("hide")
      || card.getAttribute("hidden") !== null
      || getComputedStyle(card).display === "none"
      || !copy;
    if (hidden || !card.innerText.trim()) {
      card.style.setProperty("display", "none", "important");
      card.style.setProperty("height", "0", "important");
      card.style.setProperty("margin", "0", "important");
      card.style.setProperty("padding", "0", "important");
      card.style.setProperty("overflow", "hidden", "important");
    }
  }

  function polishDropzones() {
    var buttons = document.querySelectorAll(
      '.step button[aria-label*="Drop"], .step button[aria-label*="upload" i], .step button[aria-label*="Click to upload" i]'
    );
    for (var i = 0; i < buttons.length; i++) {
      var btn = buttons[i];
      btn.style.setProperty("background-color", "var(--as-surface-2)", "important");
      btn.style.setProperty("border", "1px dashed var(--as-border-strong)", "important");
      btn.style.setProperty("border-radius", "14px", "important");
      var dropH = window.innerWidth <= 1100 ? "120px" : "168px";
      btn.style.setProperty("min-height", dropH, "important");
      btn.style.setProperty("color", "var(--as-text-secondary)", "important");
      if (!btn.querySelector(".as-drop-label")) {
        var label = document.createElement("span");
        label.className = "as-drop-label";
        label.textContent = "Arrastrá o hacé clic";
        btn.appendChild(label);
      }
    }
  }

  function markEmptyOutputs() {
    var files = document.querySelectorAll(".step .file-preview, .step .empty");
    for (var i = 0; i < files.length; i++) {
      var node = files[i];
      var block = node.closest(".block") || node;
      var empty = !block.querySelector("a, .file-name, audio, canvas, video");
      block.classList.toggle("as-empty", empty);
      var isAudio = !!block.querySelector(
        ".feather-music, .audio-container, audio, video, canvas"
      );
      var isFile = !isAudio
        && !block.closest("#yt-video")
        && !!(
          block.querySelector(".feather-file, .file-preview, [data-testid='file']")
          || block.querySelector(".empty.large")
        );
      block.classList.toggle("as-file-empty", !!(isFile && empty));
    }
    var chords = document.querySelector("#chords-out textarea");
    if (chords && !chords.getAttribute("placeholder")) {
      chords.setAttribute(
        "placeholder",
        "Los acordes y la tablatura aparecen acá después de estimar."
      );
    }
  }

  function quietGradioChips() {
    var chips = document.querySelectorAll(".step label span, .step .head span");
    for (var i = 0; i < chips.length; i++) {
      chips[i].style.setProperty("background", "var(--as-fill)", "important");
      chips[i].style.setProperty("color", "var(--as-text)", "important");
    }
  }

  function closestScrollable(node) {
    var current = node;
    while (current && current !== document.body) {
      var style = window.getComputedStyle(current);
      var overflowY = style.overflowY;
      if (
        (overflowY === "auto" || overflowY === "scroll") &&
        current.scrollHeight > current.clientHeight + 2
      ) {
        return current;
      }
      current = current.parentElement;
    }
    return null;
  }

  function ensureScrollable() {
    var column = document.querySelector(
      ".gradio-container .contain > .column, .gradio-container > .main > .wrap > .column"
    );
    if (!column) return;
    column.style.setProperty("min-height", "0", "important");
    column.style.setProperty("overflow-x", "hidden", "important");
    var panel = null;
    var items = document.querySelectorAll("#main-tabs > .tabitem");
    for (var i = 0; i < items.length; i++) {
      var item = items[i];
      if (item.hidden || window.getComputedStyle(item).display === "none") continue;
      panel = item;
      break;
    }
    if (panel) {
      panel.style.setProperty("min-height", "0", "important");
      panel.style.setProperty("overflow-y", "auto", "important");
      panel.style.setProperty("overflow-x", "hidden", "important");
    }
    var probe = panel || column;
    var last = probe;
    var kids = probe.querySelectorAll("button, a, textarea, input, p, li, label, h3");
    if (kids.length) last = kids[kids.length - 1];
    var clipped = last.getBoundingClientRect().bottom > window.innerHeight + 2;
    var columnOverflows = column.scrollHeight > column.clientHeight + 2;
    if ((clipped && !closestScrollable(last)) || columnOverflows) {
      column.style.setProperty("overflow-y", "auto", "important");
    }
    if (clipped && !closestScrollable(last) && columnOverflows) {
      document.documentElement.classList.add("as-scroll-fallback");
    } else {
      document.documentElement.classList.remove("as-scroll-fallback");
    }
  }

  function boot() {
    if (booting) return;
    var now = Date.now();
    if (now - lastBoot < 120) return;
    booting = true;
    lastBoot = now;
    try {
      document.documentElement.classList.add("as-premium");
      syncScheme();
      unlockWelcome();
      unlockTitles();
      revealTabs();
      placeLicense();
      collapseWelcome();
      polishDropzones();
      markEmptyOutputs();
      quietGradioChips();
      ensureScrollable();
    } finally {
      booting = false;
    }
  }

  function schedule() {
    if (scheduled || booting) return;
    scheduled = true;
    window.requestAnimationFrame(function () {
      scheduled = false;
      boot();
    });
  }

  function token() {
    var match = document.cookie.match(/(?:^|; )as_token=([^;]+)/);
    if (match) return decodeURIComponent(match[1]);
    return new URLSearchParams(window.location.search).get("access_token") || "";
  }

  function paintStatus(data) {
    var bar = document.getElementById("job-status");
    if (!bar || !data) return;
    var text = data.message || "";
    var running = !!data.running;
    if (running && text) {
      var target = bar.querySelector("p") || bar;
      if ((target.textContent || "").trim() !== text) {
        target.textContent = text;
      }
      bar.classList.add("is-run");
      bar.classList.remove("is-idle", "is-ok", "is-error");
      bar.setAttribute("data-running", "1");
    } else {
      bar.removeAttribute("data-running");
    }
    var toast = document.getElementById("job-toast");
    if (toast) {
      var note = data.toast || "";
      toast.textContent = note;
      toast.classList.toggle("is-on", !!note);
    }
    var cancel = document.getElementById("job-cancel-btn");
    if (cancel) {
      cancel.style.display = running ? "" : "none";
    }
  }

  function pollProgress() {
    var headers = {};
    var tok = token();
    if (tok) headers["x-audio-separator-token"] = tok;
    fetch("/job-progress", { headers: headers, credentials: "same-origin" })
      .then(function (res) {
        if (!res.ok) return null;
        return res.json();
      })
      .then(function (data) {
        if (data) paintStatus(data);
      })
      .catch(function () {});
  }

  boot();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncScheme);
  var obs = new MutationObserver(function () {
    if (booting) return;
    schedule();
  });
  obs.observe(document.documentElement, { childList: true, subtree: true });
  window.addEventListener("load", boot);
  window.addEventListener("resize", schedule);
  window.setInterval(function () {
    if (!booting) boot();
  }, 4000);
  pollProgress();
  window.setInterval(pollProgress, 1000);
})();
