/* Premium shell polish. Gradio owns the widgets; this keeps chrome honest. */
(function () {
  var scheduled = false;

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
      }
      var wrappers = root.querySelectorAll(".tab-wrapper, .tab-container, [role='tablist']");
      for (var w = 0; w < wrappers.length; w++) {
        wrappers[w].style.setProperty("height", "auto", "important");
        wrappers[w].style.setProperty("max-height", "none", "important");
      }
      var menus = root.querySelectorAll(".overflow-menu");
      for (var m = 0; m < menus.length; m++) {
        menus[m].classList.add("hide");
        menus[m].style.setProperty("display", "none", "important");
      }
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

  function boot() {
    document.documentElement.classList.add("as-premium");
    syncScheme();
    unlockWelcome();
    unlockTitles();
    revealTabs();
    collapseWelcome();
    polishDropzones();
    markEmptyOutputs();
    quietGradioChips();
  }

  function schedule() {
    if (scheduled) return;
    scheduled = true;
    window.requestAnimationFrame(function () {
      scheduled = false;
      boot();
    });
  }

  boot();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncScheme);
  var obs = new MutationObserver(schedule);
  obs.observe(document.documentElement, { childList: true, subtree: true });
  window.addEventListener("load", boot);
  window.setInterval(boot, 800);
})();
