/* Data-Driven SVG Charts and Evidence Tables (slides/js/charts.js) */
(function (global) {
  "use strict";

  var C = {
    paper: "#F7F6F2",
    sheet: "#FFFFFF",
    ink: "#111827",
    muted: "#4B5563",
    rule: "#D6D3CB",
    border: "#57534E",
    teal: "#0D665F",
    tealTint: "#E6F4F1",
    crimson: "#B91C1C",
    crimsonTint: "#FEE2E2",
    ochre: "#92400E",
    ochreTint: "#FEF3C7"
  };

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtVi(num, decimals) {
    return Number(num).toFixed(decimals).replace(".", ",");
  }

  function renderHeVsSecAgg(el, data, mode) {
    if (!el) return;
    var view = mode || "bandwidth_latency";
    var cases = (data && data.secagg_d3 && data.secagg_d3.cases) || [];
    var allThree = cases.find(function (c) { return c.case === "all_three_clients"; });
    var dropAfter = cases.find(function (c) { return c.case === "drop_after_upload"; });
    var unmaskAll = allThree ? allThree.unmask_duration_ms : 0.94;
    var unmaskDrop = dropAfter ? dropAfter.unmask_duration_ms : 1.47;
    var payloadKb = data && data.he_reference_baseline ? data.he_reference_baseline.secagg_payload_kb : 346.88;

    if (view === "dropout_d3") {
      var rowsHtml = cases.map(function (c) {
        var labelMap = {
          all_three_clients: "Đủ 3 bệnh viện sống sót",
          drop_after_upload: "TW Huế rớt sau upload (Shamir cứu)",
          drop_before_upload: "TW Huế rớt trước upload (chặn gửi cả b_i và s_i*)",
          live_below_threshold: "Chỉ còn 1 node sống (< ngưỡng t=2)"
        };
        var badgeClass = c.success ? "is-pass" : "is-warn";
        var badgeText = c.success ? "THÀNH CÔNG" : "FAIL-CLOSED AN TOÀN";
        var errText = c.decode_error_max_abs != null ? Number(c.decode_error_max_abs).toExponential(2) : "N/A";
        return (
          "<tr>" +
          "<td><strong>" + esc(labelMap[c.case] || c.case) + "</strong></td>" +
          '<td class="mono">' + c.surviving_clients.length + "/3</td>" +
          '<td><span class="status-chip ' + badgeClass + '">' + badgeText + "</span></td>" +
          '<td class="mono">' + fmtVi(c.unmask_duration_ms, 2) + " ms</td>" +
          '<td class="mono">' + esc(errText) + "</td>" +
          "</tr>"
        );
      }).join("");

      el.innerHTML =
        '<p style="margin:0 0 10px; font-weight:700; font-size:0.95rem;">Thực đo 4 trạng thái vận hành &amp; chịu lỗi Dropout (Corpus D3, trường Shamir M521)</p>' +
        '<div class="table-scroll">' +
        '<table class="folio-table">' +
        "<thead><tr><th>Trạng thái vòng (Corpus D3)</th><th>Node sống</th><th>Kết quả giao thức</th><th>Thời gian unmask</th><th>Sai số decode max</th></tr></thead>" +
        "<tbody>" + rowsHtml + "</tbody>" +
        "</table></div>";
      return;
    }

    var svg =
      '<svg class="svg-stage" viewBox="0 0 960 220" role="img" aria-label="Biểu đồ so sánh băng thông và thời gian giải mã giữa HE/CKKS và SecAgg+">' +
      '<text x="12" y="22" font-family="Cambria, Times New Roman, serif" font-size="14.5" font-weight="700" fill="' + C.ink + '">Chênh lệch chi phí truyền tải &amp; giải mã trên CPU: HE/CKKS (mốc tài liệu) so với SecAgg+ (thực đo D3)</text>' +

      /* Metric 1: Payload */
      '<text x="12" y="54" font-size="12.5" font-weight="700" fill="' + C.ink + '">1. Dung lượng gói tải lên mỗi vòng (KB) - Càng nhỏ càng tốt</text>' +
      '<text x="12" y="80" font-size="11.5" fill="' + C.crimson + '" font-weight="700">HE / CKKS (Mốc README 2.1)</text>' +
      '<rect x="230" y="66" width="590" height="22" rx="3" fill="' + C.crimsonTint + '" stroke="' + C.crimson + '" stroke-width="1.4"/>' +
      '<text x="832" y="81" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.crimson + '">~5.000 KB (25-30x)</text>' +

      '<text x="12" y="110" font-size="11.5" fill="' + C.teal + '" font-weight="700">SecAgg+ (Thực đo nhóm)</text>' +
      '<rect x="230" y="96" width="41" height="22" rx="3" fill="' + C.teal + '"/>' +
      '<text x="281" y="111" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.teal + '">' + fmtVi(payloadKb, 2) + ' KB (gấp 2 lần float32)</text>' +

      /* Metric 2: Unmask latency */
      '<line x1="12" y1="132" x2="948" y2="132" stroke="' + C.rule + '" stroke-width="1"/>' +
      '<text x="12" y="154" font-size="12.5" font-weight="700" fill="' + C.ink + '">2. Độ trễ giải mã / giải mặt nạ mỗi vòng trên CPU (ms) - Thang tỷ lệ trực quan</text>' +
      '<text x="12" y="180" font-size="11.5" fill="' + C.crimson + '" font-weight="700">HE / CKKS (Mốc CPU)</text>' +
      '<rect x="230" y="166" width="590" height="22" rx="3" fill="' + C.crimsonTint + '" stroke="' + C.crimson + '" stroke-width="1.4"/>' +
      '<text x="832" y="181" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.crimson + '">15.000 - 20.000 ms</text>' +

      '<text x="12" y="209" font-size="11.5" fill="' + C.teal + '" font-weight="700">SecAgg+ Unmask (D3)</text>' +
      '<rect x="230" y="195" width="8" height="22" rx="2" fill="' + C.teal + '"/>' +
      '<text x="248" y="210" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.teal + '">' + fmtVi(unmaskAll, 2) + ' - ' + fmtVi(unmaskDrop, 2) + ' ms (nhanh hơn &gt; 10.000 lần trên CPU)</text>' +
      '</svg>';

    el.innerHTML = svg;
  }

  function renderPqcOverhead(el, data) {
    if (!el) return;
    var c = (data && data.contract) || {};
    var pqc = (data && data.pqc_d8) || {};
    var sigBytes = c.ml_dsa_sig_bytes || 3309;
    var pkBytes = c.ml_dsa_pk_bytes || 1952;
    var modelBytes = c.param_vector_bytes || 177600;
    var ratioPct = (sigBytes / modelBytes) * 100;
    var keygen = pqc.keygen_ms || 14.45;
    var sign = pqc.sign_ms || 72.57;
    var verify = pqc.verify_ms || 12.71;

    var maxMs = 80;
    var wKey = Math.round((keygen / maxMs) * 260);
    var wSign = Math.round((sign / maxMs) * 260);
    var wVer = Math.round((verify / maxMs) * 260);

    var svg =
      '<svg class="svg-stage" viewBox="0 0 460 278" role="img" aria-label="Biểu đồ chi phí kích thước và thời gian CPU của ML-DSA-65">' +
      '<text x="8" y="20" font-family="Cambria, Times New Roman, serif" font-size="14" font-weight="700" fill="' + C.ink + '">Chi phí ML-DSA-65 thuần Python (dilithium-py)</text>' +

      '<text x="8" y="48" font-size="12" font-weight="700" fill="' + C.ink + '">Tỷ lệ chữ ký so với vector mô hình (byte)</text>' +
      '<rect x="8" y="58" width="444" height="24" rx="4" fill="' + C.paper + '" stroke="' + C.border + '"/>' +
      '<rect x="8" y="58" width="12" height="24" rx="3" fill="' + C.teal + '"/>' +
      '<text x="28" y="74" font-family="Consolas, monospace" font-size="11.5" fill="' + C.ink + '">Chữ ký ' + sigBytes.toLocaleString("vi-VN") + ' B (' + fmtVi(ratioPct, 2) + '%) trên 177.600 B mô hình</text>' +
      '<text x="8" y="99" font-family="Consolas, monospace" font-size="11" fill="' + C.muted + '">Khóa công khai: ' + pkBytes.toLocaleString("vi-VN") + ' B | Khóa bí mật: 4.032 B | NIST Level 3</text>' +

      '<line x1="8" y1="114" x2="452" y2="114" stroke="' + C.rule + '"/>' +
      '<text x="8" y="136" font-size="12" font-weight="700" fill="' + C.ink + '">Độ trễ thực đo trên CPU (Corpus D8, ms)</text>' +

      '<text x="8" y="164" font-size="11.5" font-weight="700" fill="' + C.ink + '">Verify (F3/F13)</text>' +
      '<rect x="122" y="150" width="' + wVer + '" height="20" rx="3" fill="' + C.teal + '"/>' +
      '<text x="' + (130 + wVer) + '" y="164" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">' + fmtVi(verify, 2) + ' ms</text>' +

      '<text x="8" y="196" font-size="11.5" font-weight="700" fill="' + C.ink + '">Keygen (F0)</text>' +
      '<rect x="122" y="182" width="' + wKey + '" height="20" rx="3" fill="' + C.border + '"/>' +
      '<text x="' + (130 + wKey) + '" y="196" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.ink + '">' + fmtVi(keygen, 2) + ' ms</text>' +

      '<text x="8" y="228" font-size="11.5" font-weight="700" fill="' + C.ink + '">Sign (F2/F13)</text>' +
      '<rect x="122" y="214" width="' + wSign + '" height="20" rx="3" fill="' + C.ochre + '"/>' +
      '<text x="' + (130 + wSign) + '" y="228" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.ochre + '">' + fmtVi(sign, 2) + ' ms</text>' +

      '<text x="8" y="260" font-size="11" fill="' + C.muted + '">Không cần biên dịch C/C++ (MSVC/GCC); chạy đồng nhất Windows/Linux/Docker.</text>' +
      '</svg>';

    el.innerHTML = svg;
  }

  function renderAblation(el, noteEl, data, filterKey, onReset) {
    if (!el) return;
    var scenarios = (data && data.ablation && data.ablation.scenarios) || [];
    var key = filterKey || "all";
    var visible = key === "all"
      ? scenarios
      : scenarios.filter(function (s) { return s.scenario_id === key; });

    if (!visible.length) {
      el.innerHTML =
        '<div class="empty-state">' +
        "<p style='margin:0; font-weight:700;'>Không tìm thấy kịch bản phù hợp với bộ lọc hiện tại.</p>" +
        '<button type="button" class="btn-secondary" id="ablation-empty-reset">Hiển thị lại cả 4 kịch bản</button>' +
        "</div>";
      var resetBtn = el.querySelector("#ablation-empty-reset");
      if (resetBtn && typeof onReset === "function") {
        resetBtn.addEventListener("click", onReset);
      }
      if (noteEl) noteEl.textContent = "";
      return;
    }

    var styles = {
      scenario_1: { color: "#4B5563", dash: "5 4", label: "S1 Plain FL (83,33%)" },
      scenario_2: { color: "#92400E", dash: "2 3", label: "S2 SecAgg+ Dropout (83,33%)" },
      scenario_3: { color: "#B91C1C", dash: "", label: "S3 Backdoor không phòng vệ (Acc 68,11% | ASR 100%)" },
      scenario_4: { color: "#0D665F", dash: "", label: "S4 Toàn kiến trúc đề xuất (Acc 84,29% | ASR 1,79%)" }
    };

    function buildChart(metric, title, xOffset, yMin, yMax) {
      var w = 440;
      var h = 195;
      var padL = 42;
      var padR = 16;
      var padT = 28;
      var padB = 28;
      var plotW = w - padL - padR;
      var plotH = h - padT - padB;

      function sx(roundId) {
        return xOffset + padL + ((roundId - 1) / 9) * plotW;
      }
      function sy(val) {
        var clamped = Math.max(yMin, Math.min(yMax, val));
        return padT + (1 - (clamped - yMin) / (yMax - yMin)) * plotH;
      }

      var out = '<text x="' + (xOffset + 12) + '" y="18" font-size="12.5" font-weight="700" fill="' + C.ink + '">' + title + "</text>";
      var ticks = metric === "clean_acc" ? [65, 75, 85, 90] : [0, 5, 50, 100];
      ticks.forEach(function (tv) {
        var y = sy(tv);
        var isThreshold = metric === "asr" && tv === 5;
        out += '<line x1="' + (xOffset + padL) + '" y1="' + y.toFixed(1) + '" x2="' + (xOffset + w - padR) + '" y2="' + y.toFixed(1) + '" stroke="' + (isThreshold ? C.ochre : C.rule) + '" stroke-dasharray="' + (isThreshold ? "4 3" : "") + '"/>';
        out += '<text x="' + (xOffset + padL - 6) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" font-family="Consolas, monospace" font-size="10" fill="' + (isThreshold ? C.ochre : C.muted) + '">' + tv + "%</text>";
      });

      for (var r = 1; r <= 10; r++) {
        var rx = sx(r);
        out += '<text x="' + rx.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="middle" font-family="Consolas, monospace" font-size="10" fill="' + C.muted + '">R' + r + "</text>";
      }

      visible.forEach(function (sc) {
        var st = styles[sc.scenario_id] || { color: C.ink, dash: "" };
        var pts = sc.rounds.map(function (rd) {
          return sx(rd.round_id).toFixed(1) + "," + sy(rd[metric]).toFixed(1);
        }).join(" ");
        var width = sc.scenario_id === "scenario_4" || sc.scenario_id === "scenario_3" ? "2.6" : "1.9";
        out += '<polyline fill="none" stroke="' + st.color + '" stroke-width="' + width + '" stroke-dasharray="' + st.dash + '" points="' + pts + '"/>';

        sc.rounds.forEach(function (rd) {
          var cx = sx(rd.round_id);
          var cy = sy(rd[metric]);
          var isReject = rd.decision && rd.decision.indexOf("REJECT") === 0;
          if (isReject) {
            out += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="5" fill="' + C.ochreTint + '" stroke="' + C.ochre + '" stroke-width="2"/>';
          } else if (rd.round_id === 10) {
            out += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="4" fill="' + st.color + '"/>';
          }
        });
      });

      return out;
    }

    var legendItems = visible.map(function (sc) {
      var st = styles[sc.scenario_id] || { color: C.ink, label: sc.scenario };
      return '<span style="display:inline-flex;align-items:center;gap:6px;font-size:0.82rem;font-weight:600;color:' + C.ink + ';"><span style="width:14px;height:3px;background:' + st.color + ';display:inline-block;"></span>' + esc(st.label) + "</span>";
    }).join("");

    var svg =
      '<svg class="svg-stage" viewBox="0 0 920 205" role="img" aria-label="Biểu đồ thực đo Clean Accuracy và Backdoor ASR qua 10 vòng của 4 kịch bản thực nghiệm">' +
      buildChart("clean_acc", "Độ chính xác Clean Accuracy (%) qua 10 vòng", 0, 65, 90) +
      buildChart("asr", "Tỷ lệ tấn công Backdoor ASR (%) qua 10 vòng (ngưỡng F12 = 5%)", 470, 0, 100) +
      "</svg>" +
      '<div style="display:flex;flex-wrap:wrap;gap:14px;padding-top:8px;border-top:1px solid ' + C.rule + ';align-items:center;">' +
      legendItems +
      '<span style="font-size:0.8rem;color:' + C.ochre + ';font-weight:700;">Vòng khoanh vàng ở S4: Vòng bị F12 (R2, R5, R8) và F10 (R10) bác bỏ.</span>' +
      "</div>";

    el.innerHTML = svg;

    if (noteEl) {
      var notes = {
        all: "Đối chiếu toàn cục: S1 và S2 cùng hội tụ 83,33% (SecAgg+ và Dropout không làm giảm độ chính xác). S3 sập ở vòng 10 (ASR 100%). S4 chặn đứng cả 4 lần tấn công (3 lần F12 + 1 lần F10), chốt Clean Acc 84,29% và ASR 1,79%.",
        scenario_1: "S1 (Plain FL): Đạt Clean Acc 83,33%, nhưng gradient bản rõ bị đảo ngược ảnh X-quang tới SSIM 0,9429.",
        scenario_2: "S2 (SecAgg+ & Dropout): Giữ đúng 83,33% giống hệt S1 dù TW Huế rớt mạng sau upload; DLG sập xuống SSIM 0,0107.",
        scenario_3: "S3 (SecAgg+ bị Backdoor, không phòng vệ): Server bị mù trước vector mã hóa nên vòng 10 bị TW Huế kéo Clean Acc sập còn 68,11% và ASR vọt lên 100,0%.",
        scenario_4: "S4 (Toàn kiến trúc đề xuất): F12 bác bỏ các vòng 2, 5, 8 (giữ trạng thái sạch), F10 bác bỏ vòng 10 do vượt trần chuẩn tổng 4,50 -> kết thúc với Clean Acc 84,29% và ASR chỉ 1,79%."
      };
      noteEl.textContent = notes[key] || notes.all;
    }
  }

  function renderAppendixLimits(el, data) {
    if (!el) return;
    var dlg = data && data.dlg_d6 && data.dlg_d6.summary;
    var tm = data && data.trimmed_mean && data.trimmed_mean.results;
    var items = [
      { label: "Plain FL (Init, InvertingGradients)", val: dlg ? dlg.A_plain_init_InvertingGradients.ssim_mean : 0.9429, color: C.crimson },
      { label: "Plain FL (Trained, InvertingGradients)", val: dlg ? dlg.B_plain_trained_InvertingGradients.ssim_mean : 0.9266, color: C.crimson },
      { label: "Tổng 3 bệnh viện sau Unmask (Case D)", val: dlg ? dlg.D_secagg_aggregate_of_3_InvertingGradients.ssim_mean : 0.4149, color: C.ochre },
      { label: "SecAgg+ Masked Upload (Case C)", val: dlg ? dlg.C_secagg_masked_upload_InvertingGradients.ssim_mean : 0.0107, color: C.teal }
    ];

    var bars = items.map(function (it, idx) {
      var y = 48 + idx * 42;
      var barW = Math.max(6, Math.round(it.val * 240));
      return (
        '<text x="8" y="' + (y + 13) + '" font-size="11.5" font-weight="600" fill="' + C.ink + '">' + esc(it.label) + "</text>" +
        '<rect x="248" y="' + y + '" width="' + barW + '" height="18" rx="3" fill="' + it.color + '"/>' +
        '<text x="' + (256 + barW) + '" y="' + (y + 13) + '" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + it.color + '">' + fmtVi(it.val, 4) + "</text>"
      );
    }).join("");

    var tmAcc = tm ? fmtVi(tm.trimmed_mean_backdoor.final_test_clean_acc, 2) : "88,94";
    var tmAsr = tm ? fmtVi(tm.trimmed_mean_backdoor.final_test_asr, 2) : "5,13";

    el.innerHTML =
      '<svg class="svg-stage" viewBox="0 0 560 228" role="img" aria-label="Biểu đồ đối chiếu SSIM giữa Plain FL, tổng 3 bệnh viện và SecAgg+ masked">' +
      '<text x="8" y="22" font-family="Cambria, Times New Roman, serif" font-size="14" font-weight="700" fill="' + C.ink + '">SSIM thực đo (Corpus D6): Minh bạch giới hạn cohort n = 3</text>' +
      bars +
      '<text x="8" y="218" font-size="11" fill="' + C.muted + '">Trimmed Mean trên Plain FL: Acc ' + tmAcc + '% | ASR ' + tmAsr + '% (không tương thích SecAgg+).</text>' +
      "</svg>";
  }

  function renderAuditTables(data) {
    var attacks = (data && data.pqc_d8 && data.pqc_d8.tamper_rollback && data.pqc_d8.tamper_rollback.attacks) || [];
    var blocked = data && data.pqc_d8 ? data.pqc_d8.tamper_rollback.blocked : 0;
    var total = data && data.pqc_d8 ? data.pqc_d8.tamper_rollback.total : 0;

    var summaryEl = document.getElementById("table-pqc-summary");
    if (summaryEl) {
      var manifestCount = attacks.filter(function (a) { return a.attack.indexOf("T") === 0 && a.blocked; }).length;
      var releaseCount = attacks.filter(function (a) { return a.attack.indexOf("R") === 0 && a.blocked; }).length;
      summaryEl.innerHTML =
        '<div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:10px;">' +
        '<h3 style="margin:0;font-size:1rem;">Kiểm chứng Control Plane (Corpus D8)</h3>' +
        '<span class="status-chip is-pass">CHẶN ' + blocked + "/" + total + " (100%)</span>" +
        "</div>" +
        '<table class="folio-table">' +
        "<thead><tr><th>Nhóm tấn công</th><th>Kịch bản đã thử</th><th>Kết quả</th></tr></thead>" +
        "<tbody>" +
        '<tr><td><strong>T1-T5: RoundManifest (F2/F3)</strong></td><td>Sửa C (1,5 -&gt; 100), tráo hash mô hình, lật 1 bit chữ ký, khóa lạ, phát lại v2</td><td><span class="status-chip is-pass">' + manifestCount + "/5 BLOCKED</span></td></tr>" +
        '<tr><td><strong>R1-R4: ModelRelease (F13)</strong></td><td>Sửa 1 byte checkpoint, phát lại bản v2, rollback sau khi restart node, tái sử dụng chữ ký khác miền</td><td><span class="status-chip is-pass">' + releaseCount + "/4 BLOCKED</span></td></tr>" +
        "</tbody></table>" +
        '<p style="margin:10px 0 0;font-size:0.84rem;color:var(--ink-muted);">Nguồn: <span class="mono">tv2_tamper_rollback_attacks.json</span> (TV2 viết đòn tấn công đối soát chéo mô-đun PQC của TV3).</p>';
    }

    var d3El = document.getElementById("table-d3-cases");
    if (d3El) {
      renderHeVsSecAgg(d3El, data, "dropout_d3");
    }

    var fullEl = document.getElementById("table-pqc-full");
    if (fullEl) {
      var fullRows = attacks.map(function (a) {
        return (
          "<tr>" +
          '<td class="mono"><strong>' + esc(a.attack.split("_")[0]) + "</strong></td>" +
          "<td>" + esc(a.description) + "</td>" +
          '<td><span class="status-chip ' + (a.blocked ? "is-pass" : "is-fail") + '">' + (a.blocked ? "BLOCKED" : "PASS") + "</span></td>" +
          "</tr>"
        );
      }).join("");
      fullEl.innerHTML =
        '<h3 style="margin:0 0 8px;font-size:0.98rem;">Chi tiết 9/9 đòn tấn công ML-DSA-65 &amp; Rollback</h3>' +
        '<table class="folio-table"><thead><tr><th>Mã</th><th>Mô tả đòn tấn công</th><th>Trạng thái</th></tr></thead><tbody>' +
        fullRows +
        "</tbody></table>";
    }
  }

  global.SFLCharts = {
    renderHeVsSecAgg: renderHeVsSecAgg,
    renderPqcOverhead: renderPqcOverhead,
    renderAblation: renderAblation,
    renderAppendixLimits: renderAppendixLimits,
    renderAuditTables: renderAuditTables
  };
})(window);
