/* Presentation Engine and Interaction Controller (slides/js/deck.js) */
(function (global) {
  "use strict";

  function initDeck() {
    var slides = Array.prototype.slice.call(document.querySelectorAll(".slide"));
    if (!slides.length) return;

    var mainSlides = slides.filter(function (s) {
      return s.getAttribute("data-kind") === "main";
    });
    var appendixSlides = slides.filter(function (s) {
      return s.getAttribute("data-kind") === "appendix";
    });
    var allOrdered = mainSlides.concat(appendixSlides);

    var state = {
      currentId: mainSlides[0].getAttribute("data-slide-id"),
      archPillar: "all",
      archStep: 0,
      threat: "dlg",
      s4Mode: "bandwidth_latency",
      funnelCase: "skip_clip",
      pqcAttack: "T1_tamper_clipping_bound",
      ablationFilter: "all",
      timerSeconds: 0,
      timerRunning: false,
      timerHandle: null,
      lastFocusedBeforeModal: null
    };

    var errorBanner = document.getElementById("deck-error-banner");
    var errorText = document.getElementById("deck-error-text");
    var liveRegion = document.getElementById("deck-status-live");
    var sectionLabel = document.getElementById("folio-section-label");
    var counterEl = document.getElementById("slide-counter");
    var progressFill = document.getElementById("progress-fill");
    var btnPrev = document.getElementById("btn-prev");
    var btnNext = document.getElementById("btn-next");
    var btnOverview = document.getElementById("btn-overview");
    var btnAppendix = document.getElementById("btn-appendix");
    var btnNotes = document.getElementById("btn-notes");

    var overviewDialog = document.getElementById("overview-dialog");
    var overviewGrid = document.getElementById("overview-grid");
    var closeOverviewBtn = document.getElementById("close-overview-btn");
    var coverOverviewBtn = document.getElementById("cover-open-overview");

    var notesDrawer = document.getElementById("notes-drawer");
    var closeNotesBtn = document.getElementById("close-notes-btn");
    var notesBody = document.getElementById("notes-body");
    var notesTarget = document.getElementById("notes-target");
    var timerDisplay = document.getElementById("timer-display");
    var timerToggleBtn = document.getElementById("timer-toggle-btn");
    var timerResetBtn = document.getElementById("timer-reset-btn");
    var timerCaution = document.getElementById("timer-caution");

    var lightboxDialog = document.getElementById("lightbox-dialog");
    var openLightboxBtn = document.getElementById("open-lightbox-btn");
    var closeLightboxBtn = document.getElementById("close-lightbox-btn");
    var dlgImg = document.getElementById("img-dlg-grid");
    var dlgImgContainer = document.getElementById("dlg-img-container");

    function validateData(data) {
      if (!data || typeof data !== "object") {
        return "Không tìm thấy dữ liệu window.SFL_SLIDES_DATA từ slides/data/evidence_data.js.";
      }
      var required = ["contract", "ablation", "secagg_d3", "dlg_d6", "pqc_d8"];
      for (var i = 0; i < required.length; i++) {
        if (!data[required[i]]) {
          return "Thiếu nhóm dữ liệu bắt buộc: " + required[i] + " trong evidence_data.js.";
        }
      }
      return null;
    }

    var data = global.SFL_SLIDES_DATA;
    var dataErr = validateData(data);
    if (dataErr) {
      if (errorBanner && errorText) {
        errorText.textContent = dataErr;
        errorBanner.hidden = false;
      }
      var fallbackMounts = [
        "diagram-paradox",
        "diagram-architecture",
        "chart-he-vs-secagg",
        "diagram-funnel",
        "chart-pqc-overhead",
        "diagram-pqc-flow",
        "table-pqc-summary",
        "chart-ablation",
        "table-d3-cases",
        "chart-appendix-limits",
        "table-pqc-full"
      ];
      fallbackMounts.forEach(function (id) {
        var node = document.getElementById(id);
        if (node) {
          node.innerHTML =
            '<div class="empty-state"><p style="margin:0;color:var(--crimson);font-weight:700;">Không thể dựng biểu đồ do thiếu slides/data/evidence_data.js.</p>' +
            '<p style="margin:0;font-size:0.88rem;">Chạy lệnh <code>python scripts/build_slides_data.py</code> rồi tải lại trang.</p></div>';
        }
      });
    } else {
      mountVisuals(data);
    }

    /* Broken image fallback (R-27) */
    if (dlgImg && dlgImgContainer) {
      dlgImg.addEventListener("error", function () {
        dlgImgContainer.innerHTML =
          '<div class="empty-state">' +
          '<p style="margin:0;color:var(--crimson);font-weight:700;">Không tải được ảnh thực nghiệm X-quang (assets/tv2_dlg_study_grid.png).</p>' +
          '<p style="margin:0;font-size:0.88rem;">Chạy lại <code>python scripts/build_slides_data.py</code> để đồng bộ ảnh từ <code>evidence/d6_privacy_attacks/dlg_medmnist/</code>.</p>' +
          "</div>";
        if (openLightboxBtn) {
          openLightboxBtn.disabled = true;
        }
      });
    }

    function mountVisuals(d) {
      if (global.SFLDiagrams) {
        global.SFLDiagrams.renderParadox(document.getElementById("diagram-paradox"), d, state.threat);
        global.SFLDiagrams.renderArchitecture(document.getElementById("diagram-architecture"), d, {
          pillar: state.archPillar,
          step: state.archStep
        });
        global.SFLDiagrams.renderFunnel(document.getElementById("diagram-funnel"), d, state.funnelCase);
        global.SFLDiagrams.renderPqcFlow(document.getElementById("diagram-pqc-flow"), d, state.pqcAttack);
      }
      if (global.SFLCharts) {
        global.SFLCharts.renderHeVsSecAgg(document.getElementById("chart-he-vs-secagg"), d, state.s4Mode);
        global.SFLCharts.renderPqcOverhead(document.getElementById("chart-pqc-overhead"), d);
        global.SFLCharts.renderAblation(
          document.getElementById("chart-ablation"),
          document.getElementById("ablation-round-note"),
          d,
          state.ablationFilter,
          resetAblationFilter
        );
        global.SFLCharts.renderAppendixLimits(document.getElementById("chart-appendix-limits"), d);
        global.SFLCharts.renderAuditTables(d);
      }
    }

    function findSlideIndex(id) {
      for (var i = 0; i < allOrdered.length; i++) {
        if (allOrdered[i].getAttribute("data-slide-id") === id) return i;
      }
      return 0;
    }

    function updateNotesPanel(slideEl) {
      if (!notesBody || !notesTarget) return;
      var notes = slideEl.getAttribute("data-notes") || "Không có ghi chú cho slide này.";
      var sec = parseInt(slideEl.getAttribute("data-pacing-sec") || "0", 10);
      var title = slideEl.getAttribute("data-title") || "";
      notesTarget.textContent = sec > 0
        ? title + " | Nhịp đề xuất: " + sec + " giây"
        : title + " | Phụ lục Q&A cho Supporter";
      notesBody.textContent = notes;
    }

    function showSlide(id, updateHash) {
      var idx = findSlideIndex(id);
      var target = allOrdered[idx];
      var targetId = target.getAttribute("data-slide-id");
      state.currentId = targetId;

      allOrdered.forEach(function (s) {
        var active = s === target;
        s.classList.toggle("is-active", active);
        s.setAttribute("aria-hidden", active ? "false" : "true");
      });

      var kind = target.getAttribute("data-kind");
      if (kind === "main") {
        var mainPos = mainSlides.indexOf(target) + 1;
        counterEl.textContent = (mainPos < 10 ? "0" : "") + mainPos + " / 0" + mainSlides.length;
        progressFill.style.width = ((mainPos / mainSlides.length) * 100).toFixed(1) + "%";
        btnAppendix.classList.remove("is-active");
      } else {
        var appPos = appendixSlides.indexOf(target) + 1;
        counterEl.textContent = "A" + appPos + " / A" + appendixSlides.length;
        progressFill.style.width = "100%";
        btnAppendix.classList.add("is-active");
      }

      if (sectionLabel) {
        sectionLabel.textContent = target.getAttribute("data-section") || "";
      }

      btnPrev.disabled = idx === 0;
      btnNext.disabled = idx === allOrdered.length - 1;

      updateNotesPanel(target);
      if (liveRegion) {
        liveRegion.textContent = "Đang xem " + (target.getAttribute("data-title") || targetId);
      }
      if (updateHash !== false) {
        try {
          history.replaceState(null, "", "#" + targetId);
        } catch (_err) {
          /* ignore restricted file:// history errors */
        }
      }
      buildOverviewGrid();
    }

    function goDelta(delta) {
      var idx = findSlideIndex(state.currentId);
      var nextIdx = Math.max(0, Math.min(allOrdered.length - 1, idx + delta));
      showSlide(allOrdered[nextIdx].getAttribute("data-slide-id"));
    }

    function buildOverviewGrid() {
      if (!overviewGrid) return;
      overviewGrid.innerHTML = "";
      allOrdered.forEach(function (s) {
        var sid = s.getAttribute("data-slide-id");
        var kind = s.getAttribute("data-kind");
        var title = s.getAttribute("data-title") || sid;
        var card = document.createElement("button");
        card.type = "button";
        card.className = "overview-card" +
          (kind === "appendix" ? " is-appendix" : "") +
          (sid === state.currentId ? " is-current" : "");
        var tag = kind === "main"
          ? "SLIDE " + sid.slice(1)
          : "PHỤ LỤC " + sid.toUpperCase().replace("0", "");
        card.innerHTML =
          '<span class="overview-card-num">' + tag + "</span>" +
          '<span class="overview-card-title">' + title + "</span>";
        card.addEventListener("click", function () {
          closeModal(overviewDialog);
          showSlide(sid);
        });
        overviewGrid.appendChild(card);
      });
    }

    function openModal(dialogEl, triggerEl) {
      if (!dialogEl) return;
      state.lastFocusedBeforeModal = triggerEl || document.activeElement;
      dialogEl.hidden = false;
      if (dialogEl === overviewDialog && btnOverview) {
        btnOverview.setAttribute("aria-expanded", "true");
      }
      var focusable = dialogEl.querySelector("button");
      if (focusable) focusable.focus();
    }

    function closeModal(dialogEl) {
      if (!dialogEl || dialogEl.hidden) return;
      dialogEl.hidden = true;
      if (dialogEl === overviewDialog && btnOverview) {
        btnOverview.setAttribute("aria-expanded", "false");
      }
      if (state.lastFocusedBeforeModal && typeof state.lastFocusedBeforeModal.focus === "function") {
        state.lastFocusedBeforeModal.focus();
      }
      state.lastFocusedBeforeModal = null;
    }

    function toggleNotes(forceOpen) {
      if (!notesDrawer) return;
      var willOpen = typeof forceOpen === "boolean" ? forceOpen : notesDrawer.hidden;
      notesDrawer.hidden = !willOpen;
      btnNotes.setAttribute("aria-expanded", willOpen ? "true" : "false");
      btnNotes.classList.toggle("is-active", willOpen);
      if (willOpen && timerToggleBtn) {
        timerToggleBtn.focus();
      } else if (!willOpen && btnNotes) {
        btnNotes.focus();
      }
    }

    function renderTimer() {
      var mins = Math.floor(state.timerSeconds / 60);
      var secs = state.timerSeconds % 60;
      timerDisplay.textContent = (mins < 10 ? "0" : "") + mins + ":" + (secs < 10 ? "0" : "") + secs;
      var overSeven = state.timerSeconds >= 420;
      timerDisplay.classList.toggle("is-over", overSeven);
      if (timerCaution) timerCaution.hidden = !overSeven;
    }

    function toggleTimer() {
      if (state.timerRunning) {
        clearInterval(state.timerHandle);
        state.timerHandle = null;
        state.timerRunning = false;
        timerToggleBtn.textContent = "Tiếp tục";
      } else {
        state.timerRunning = true;
        timerToggleBtn.textContent = "Tạm dừng";
        state.timerHandle = setInterval(function () {
          state.timerSeconds += 1;
          renderTimer();
        }, 1000);
      }
    }

    function resetTimer() {
      if (state.timerHandle) {
        clearInterval(state.timerHandle);
        state.timerHandle = null;
      }
      state.timerRunning = false;
      state.timerSeconds = 0;
      timerToggleBtn.textContent = "Bắt đầu";
      renderTimer();
    }

    /* Wire navigation buttons */
    btnPrev.addEventListener("click", function () { goDelta(-1); });
    btnNext.addEventListener("click", function () { goDelta(1); });
    btnOverview.addEventListener("click", function () {
      if (overviewDialog.hidden) {
        buildOverviewGrid();
        openModal(overviewDialog, btnOverview);
      } else {
        closeModal(overviewDialog);
      }
    });
    if (coverOverviewBtn) {
      coverOverviewBtn.addEventListener("click", function () {
        buildOverviewGrid();
        openModal(overviewDialog, coverOverviewBtn);
      });
    }
    if (closeOverviewBtn) {
      closeOverviewBtn.addEventListener("click", function () { closeModal(overviewDialog); });
    }
    if (overviewDialog) {
      overviewDialog.addEventListener("click", function (ev) {
        if (ev.target === overviewDialog) closeModal(overviewDialog);
      });
    }

    btnAppendix.addEventListener("click", function () {
      var cur = document.getElementById(state.currentId);
      if (cur && cur.getAttribute("data-kind") === "appendix") {
        showSlide("s09");
      } else {
        showSlide("a01");
      }
    });

    btnNotes.addEventListener("click", function () { toggleNotes(); });
    if (closeNotesBtn) {
      closeNotesBtn.addEventListener("click", function () { toggleNotes(false); });
    }
    if (timerToggleBtn) timerToggleBtn.addEventListener("click", toggleTimer);
    if (timerResetBtn) timerResetBtn.addEventListener("click", resetTimer);

    if (openLightboxBtn) {
      openLightboxBtn.addEventListener("click", function () {
        openModal(lightboxDialog, openLightboxBtn);
      });
    }
    if (closeLightboxBtn) {
      closeLightboxBtn.addEventListener("click", function () { closeModal(lightboxDialog); });
    }
    if (lightboxDialog) {
      lightboxDialog.addEventListener("click", function (ev) {
        if (ev.target === lightboxDialog) closeModal(lightboxDialog);
      });
    }

    /* Wire data-goto jump buttons */
    document.querySelectorAll("[data-goto]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        showSlide(btn.getAttribute("data-goto"));
      });
    });

    /* Wire Slide 02 Threat selector */
    var threatBtns = Array.prototype.slice.call(document.querySelectorAll("[data-threat]"));
    threatBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.threat = btn.getAttribute("data-threat");
        threatBtns.forEach(function (b) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        if (!dataErr && global.SFLDiagrams) {
          global.SFLDiagrams.renderParadox(document.getElementById("diagram-paradox"), data, state.threat);
        }
      });
    });

    /* Wire Slide 03 Architecture Pillar Filter + Step Walkthrough */
    var pillarBtns = Array.prototype.slice.call(document.querySelectorAll("[data-arch-pillar]"));
    var archStepBtn = document.getElementById("arch-step-btn");
    var archResetBtn = document.getElementById("arch-reset-btn");

    function syncArchControls() {
      pillarBtns.forEach(function (b) {
        var active = state.archStep === 0 && b.getAttribute("data-arch-pillar") === state.archPillar;
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
      if (archStepBtn) {
        var nextLabel = state.archStep === 0 ? "1/4" : ((state.archStep % 4) + 1) + "/4";
        archStepBtn.textContent = "Đi theo từng chặng (" + nextLabel + ")";
      }
      if (!dataErr && global.SFLDiagrams) {
        global.SFLDiagrams.renderArchitecture(document.getElementById("diagram-architecture"), data, {
          pillar: state.archPillar,
          step: state.archStep
        });
      }
    }

    pillarBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.archPillar = btn.getAttribute("data-arch-pillar");
        state.archStep = 0;
        syncArchControls();
      });
    });
    if (archStepBtn) {
      archStepBtn.addEventListener("click", function () {
        state.archStep = (state.archStep % 4) + 1;
        syncArchControls();
      });
    }
    if (archResetBtn) {
      archResetBtn.addEventListener("click", function () {
        state.archPillar = "all";
        state.archStep = 0;
        syncArchControls();
      });
    }

    /* Wire Slide 04 Mode Tabs */
    var s4Btns = Array.prototype.slice.call(document.querySelectorAll("[data-s4-mode]"));
    s4Btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.s4Mode = btn.getAttribute("data-s4-mode");
        s4Btns.forEach(function (b) {
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        if (!dataErr && global.SFLCharts) {
          global.SFLCharts.renderHeVsSecAgg(document.getElementById("chart-he-vs-secagg"), data, state.s4Mode);
        }
      });
    });

    /* Wire Slide 05 Funnel Simulation */
    var funnelBtns = Array.prototype.slice.call(document.querySelectorAll("[data-funnel-case]"));
    funnelBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.funnelCase = btn.getAttribute("data-funnel-case");
        funnelBtns.forEach(function (b) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        if (!dataErr && global.SFLDiagrams) {
          global.SFLDiagrams.renderFunnel(document.getElementById("diagram-funnel"), data, state.funnelCase);
        }
      });
    });

    /* Wire Slide 06 PQC Attack Inspector */
    var pqcBtns = Array.prototype.slice.call(document.querySelectorAll("[data-pqc-attack]"));
    pqcBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.pqcAttack = btn.getAttribute("data-pqc-attack");
        pqcBtns.forEach(function (b) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        });
        if (!dataErr && global.SFLDiagrams) {
          global.SFLDiagrams.renderPqcFlow(document.getElementById("diagram-pqc-flow"), data, state.pqcAttack);
        }
      });
    });

    /* Wire Slide 08 Ablation Tabs */
    var ablationBtns = Array.prototype.slice.call(document.querySelectorAll("[data-ablation-filter]"));
    function resetAblationFilter() {
      state.ablationFilter = "all";
      ablationBtns.forEach(function (b) {
        b.setAttribute("aria-selected", b.getAttribute("data-ablation-filter") === "all" ? "true" : "false");
      });
      if (!dataErr && global.SFLCharts) {
        global.SFLCharts.renderAblation(
          document.getElementById("chart-ablation"),
          document.getElementById("ablation-round-note"),
          data,
          "all",
          resetAblationFilter
        );
      }
    }

    ablationBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.ablationFilter = btn.getAttribute("data-ablation-filter");
        ablationBtns.forEach(function (b) {
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        if (!dataErr && global.SFLCharts) {
          global.SFLCharts.renderAblation(
            document.getElementById("chart-ablation"),
            document.getElementById("ablation-round-note"),
            data,
            state.ablationFilter,
            resetAblationFilter
          );
        }
      });
    });

    /* Global Keyboard Shortcuts (respecting active controls & modals) */
    document.addEventListener("keydown", function (ev) {
      var tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "textarea" || tag === "select") return;

      if (ev.key === "Escape") {
        if (lightboxDialog && !lightboxDialog.hidden) {
          closeModal(lightboxDialog);
          return;
        }
        if (overviewDialog && !overviewDialog.hidden) {
          closeModal(overviewDialog);
          return;
        }
        if (notesDrawer && !notesDrawer.hidden) {
          toggleNotes(false);
          return;
        }
        return;
      }

      if ((overviewDialog && !overviewDialog.hidden) || (lightboxDialog && !lightboxDialog.hidden)) {
        return;
      }

      if (ev.key === "ArrowRight" || ev.key === "PageDown") {
        ev.preventDefault();
        goDelta(1);
      } else if (ev.key === "ArrowLeft" || ev.key === "PageUp") {
        ev.preventDefault();
        goDelta(-1);
      } else if (ev.key === " " && tag !== "button" && tag !== "a") {
        ev.preventDefault();
        goDelta(ev.shiftKey ? -1 : 1);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        showSlide(mainSlides[0].getAttribute("data-slide-id"));
      } else if (ev.key === "End") {
        ev.preventDefault();
        showSlide(mainSlides[mainSlides.length - 1].getAttribute("data-slide-id"));
      } else if (ev.key === "g" || ev.key === "G") {
        ev.preventDefault();
        buildOverviewGrid();
        openModal(overviewDialog, btnOverview);
      } else if (ev.key === "n" || ev.key === "N") {
        ev.preventDefault();
        toggleNotes();
      } else if (ev.key === "a" || ev.key === "A") {
        ev.preventDefault();
        btnAppendix.click();
      }
    });

    /* Initial Slide Resolution from URL hash */
    var initialHash = (global.location.hash || "").replace(/^#/, "");
    var initialExists = allOrdered.some(function (s) {
      return s.getAttribute("data-slide-id") === initialHash;
    });
    renderTimer();
    showSlide(initialExists ? initialHash : mainSlides[0].getAttribute("data-slide-id"), false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initDeck);
  } else {
    initDeck();
  }
})(window);
