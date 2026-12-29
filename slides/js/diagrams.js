/* Interactive SVG Diagrams for Secure FL Defense Deck (slides/js/diagrams.js) */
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

  function wrapLines(text, maxChars) {
    var words = String(text || "").trim().split(/\s+/);
    var lines = [];
    var current = "";
    for (var i = 0; i < words.length; i++) {
      var next = current ? current + " " + words[i] : words[i];
      if (next.length > maxChars && current) {
        lines.push(current);
        current = words[i];
      } else {
        current = next;
      }
    }
    if (current) lines.push(current);
    return lines;
  }

  function renderParadox(el, data, activeThreat) {
    if (!el) return;
    var dlg = data && data.dlg_d6 && data.dlg_d6.summary;
    var ssimPlain = dlg ? dlg.A_plain_init_InvertingGradients.ssim_mean.toFixed(4) : "0.9429";
    var ssimMasked = dlg ? dlg.C_secagg_masked_upload_InvertingGradients.ssim_mean.toFixed(4) : "0.0275";
    var s3 = data && data.ablation ? data.ablation.scenarios[2] : null;
    var asrS3 = s3 ? s3.final_test_asr.toFixed(1) + "%" : "100.0%";

    var active = activeThreat || "dlg";
    var c1 = active === "dlg" ? C.crimson : C.border;
    var c2 = active === "backdoor" ? C.crimson : C.ochre;
    var c3 = active === "pqc" ? C.crimson : C.teal;

    var noteMap = {
      dlg: "Đòn 1 (DLG/InvertingGradients): Không che gradient -> Server tò mò tái tạo rõ phổi (SSIM " + ssimPlain + "). Bật SecAgg+ ép xuống " + ssimMasked + ".",
      backdoor: "Đòn 2 (Nghịch lý): SecAgg+ làm mù vector từng bệnh viện -> Bộ lọc truyền thống tê liệt -> Backdoor TW Huế đẩy ASR lên " + asrS3 + " (S3).",
      pqc: "Đòn 3 (Control Plane): Kẻ tấn công mạng sửa ngưỡng C hoặc phát lại bản cũ để vô hiệu hóa phòng vệ -> Cần chữ ký hậu lượng tử ML-DSA-65 + bộ đếm đơn điệu."
    };

    var noteLines = wrapLines(noteMap[active], 72);

    var svg =
      '<svg class="svg-stage" viewBox="0 0 560 330" role="img" aria-label="Sơ đồ vòng Nghịch lý Mật mã giữa che mờ DLG và phát hiện Backdoor">' +
      '<defs>' +
      '<marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.ink + '"/></marker>' +
      '<marker id="arr-crim" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.crimson + '"/></marker>' +
      '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.teal + '"/></marker>' +
      '</defs>' +
      '<text x="16" y="24" font-family="Cambria, Times New Roman, serif" font-size="15" font-weight="700" fill="' + C.ink + '">Vòng luẩn quẩn Nghịch lý Mật mã trong Federated Learning</text>' +
      '<rect x="20" y="46" width="230" height="78" rx="6" fill="' + (active === "dlg" ? C.crimsonTint : C.paper) + '" stroke="' + c1 + '" stroke-width="' + (active === "dlg" ? "2.4" : "1.4") + '"/>' +
      '<text x="34" y="70" font-size="13" font-weight="700" fill="' + C.ink + '">1. Gửi Gradient bản rõ (Plain FL)</text>' +
      '<text x="34" y="90" font-size="11.5" fill="' + C.crimson + '" font-weight="700">Rò rỉ ảnh X-quang: SSIM ' + ssimPlain + '</text>' +
      '<text x="34" y="109" font-size="11" fill="' + C.muted + '">Server thấy từng vector nhưng lộ bệnh án</text>' +
      '<line x1="250" y1="85" x2="302" y2="85" stroke="' + C.teal + '" stroke-width="2" marker-end="url(#arr-teal)"/>' +
      '<text x="276" y="76" text-anchor="middle" font-size="10.5" font-weight="700" fill="' + C.teal + '">Che mặt nạ</text>' +
      '<rect x="310" y="46" width="230" height="78" rx="6" fill="' + C.tealTint + '" stroke="' + C.teal + '" stroke-width="1.8"/>' +
      '<text x="324" y="70" font-size="13" font-weight="700" fill="' + C.teal + '">2. Bật SecAgg+ (Che từng client)</text>' +
      '<text x="324" y="90" font-size="11.5" fill="' + C.teal + '" font-weight="700">Chặn DLG: SSIM sập còn ' + ssimMasked + '</text>' +
      '<text x="324" y="109" font-size="11" fill="' + C.ink + '">Upload biến thành nhiễu trắng 173,44 KB</text>' +
      '<line x1="425" y1="124" x2="425" y2="168" stroke="' + C.crimson + '" stroke-width="2" marker-end="url(#arr-crim)"/>' +
      '<text x="435" y="150" font-size="10.5" font-weight="700" fill="' + C.crimson + '">Hệ quả: Server bị mù</text>' +
      '<rect x="310" y="176" width="230" height="82" rx="6" fill="' + (active === "backdoor" ? C.crimsonTint : C.ochreTint) + '" stroke="' + c2 + '" stroke-width="' + (active === "backdoor" ? "2.4" : "1.8") + '"/>' +
      '<text x="324" y="200" font-size="13" font-weight="700" fill="' + C.ink + '">3. Backdoor lọt lưới (S3)</text>' +
      '<text x="324" y="220" font-size="11.5" fill="' + C.crimson + '" font-weight="700">ASR vọt ' + asrS3 + ' | Acc tụt 68,11%</text>' +
      '<text x="324" y="240" font-size="11" fill="' + C.ink + '">Krum &amp; Trimmed Mean không chạy được</text>' +
      '<line x1="310" y1="217" x2="258" y2="217" stroke="' + C.ink + '" stroke-width="2" marker-end="url(#arr-ink)"/>' +
      '<rect x="20" y="176" width="230" height="82" rx="6" fill="' + (active === "pqc" ? C.crimsonTint : C.sheet) + '" stroke="' + c3 + '" stroke-width="' + (active === "pqc" ? "2.4" : "1.8") + '"/>' +
      '<text x="34" y="200" font-size="13" font-weight="700" fill="' + C.teal + '">Lối thoát kiến trúc của nhóm</text>' +
      '<text x="34" y="220" font-size="11.5" fill="' + C.ink + '">SecAgg+ (Riêng tư) + F5/F10/F12 (Lọc)</text>' +
      '<text x="34" y="240" font-size="11.5" fill="' + C.ink + '">+ ML-DSA-65 (Chống Tamper/Rollback)</text>' +
      '<rect x="20" y="274" width="520" height="44" rx="4" fill="' + C.paper + '" stroke="' + C.rule + '" stroke-width="1"/>' +
      '<text x="32" y="294" font-size="11.5" font-weight="600" fill="' + C.ink + '">' + esc(noteLines[0] || "") + '</text>' +
      '<text x="32" y="310" font-size="11" fill="' + C.muted + '">' + esc(noteLines.slice(1).join(" ")) + '</text>' +
      '</svg>';

    el.innerHTML = svg;
  }

  function renderArchitecture(el, data, state) {
    if (!el) return;
    var pillar = (state && state.pillar) || "all";
    var step = (state && state.step) || 0;

    function op(groupPillar, groupStep) {
      if (step > 0) {
        return step === groupStep ? "1" : "0.22";
      }
      if (pillar === "all") return "1";
      return pillar === groupPillar ? "1" : "0.22";
    }

    var captions = {
      all: "Toàn bộ 15 luồng F0 đến F14 khép kín: TV1 phụ trách lõi mật mã SecAgg+ & Server, TV2 phụ trách dữ liệu MedMNIST/ToyCNN & kiểm thử tấn công, TV3 phụ trách phòng vệ đa tầng, PQC FIPS 204 & hạ tầng.",
      pillar1: "Trụ cột 1 (SecAgg+, TV1): Thỏa thuận khóa X25519, PRG AES-256-CTR phủ mặt nạ kép ở F6, cộng triệt tiêu tại F8, khôi phục Dropout bằng Shamir M521 ở F9 và xóa seed ở F14.",
      pillar2: "Trụ cột 2 (Phòng vệ đa tầng, TV2 + TV3): Cắt chuẩn L2 <= 1,50 tại bệnh viện (F5), kiểm tra chuẩn tổng <= 4,50 ở Server (F10) và cổng kiểm định độc lập 524 ảnh val (F12, bác bỏ nếu ASR > 5%).",
      pillar3: "Trụ cột 3 (PQC Control Plane, TV3): Khởi tạo khóa ML-DSA-65 (F0), ký RoundManifest (F2) để bệnh viện xác thực trước khi huấn luyện (F3), ký ModelRelease + bộ đếm đơn điệu chống Rollback (F13)."
    };

    var stepCaptions = [
      "",
      "Chặng 1/4 (F0 đến F3): Cấp phát khóa ML-DSA-65 & X25519, Orchestrator ký RoundManifest (chốt ngưỡng C=1,50 và hash mô hình), 3 bệnh viện xác thực chữ ký trước khi tải mô hình.",
      "Chặng 2/4 (F4 đến F7): Mỗi bệnh viện huấn luyện cục bộ ToyCNN (3 epochs), cắt chuẩn L2 <= 1,50 ở F5, phủ mặt nạ kép SecAgg+ + chia mảnh Shamir M521 ở F6 rồi gửi vector 173,44 KB lên ở F7.",
      "Chặng 3/4 (F8 đến F10): Orchestrator cộng vector làm triệt tiêu cặp mặt nạ đôi (F8), thu mảnh Shamir giải cứu nếu TW Huế rớt mạng (F9), sau đó kiểm tra chuẩn tổng <= 4,50 (F10) để bắt kẻ trốn clip.",
      "Chặng 4/4 (F11 đến F14): Tạo ứng viên w_{t+1} (F11), đưa qua Cổng kiểm định độc lập 524 ảnh val (F12, chặn Backdoor nếu ASR > 5%), ký phát hành ML-DSA-65 tăng bộ đếm đơn điệu (F13), ghi Evidence & xóa RAM (F14)."
    ];

    var activeCaption = step > 0 ? stepCaptions[step] : captions[pillar];

    var svg =
      '<svg class="svg-stage" viewBox="0 0 1120 365" role="img" aria-label="Sơ đồ kiến trúc 3 trụ cột và 15 luồng F0 đến F14">' +
      '<defs>' +
      '<marker id="arch-arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.teal + '"/></marker>' +
      '<marker id="arch-arr-ochre" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.ochre + '"/></marker>' +
      '<marker id="arch-arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.ink + '"/></marker>' +
      '</defs>' +

      /* Column Headers */
      '<rect x="14" y="12" width="320" height="338" rx="6" fill="' + C.paper + '" stroke="' + C.rule + '"/>' +
      '<text x="28" y="36" font-family="Cambria, Times New Roman, serif" font-size="14" font-weight="700" fill="' + C.ink + '">A. 3 Bệnh viện (Dữ liệu ở lại tại chỗ)</text>' +

      '<rect x="358" y="12" width="340" height="338" rx="6" fill="' + C.sheet + '" stroke="' + C.rule + '"/>' +
      '<text x="372" y="36" font-family="Cambria, Times New Roman, serif" font-size="14" font-weight="700" fill="' + C.ink + '">B. Kênh truyền &amp; Control Plane</text>' +

      '<rect x="722" y="12" width="384" height="338" rx="6" fill="' + C.paper + '" stroke="' + C.rule + '"/>' +
      '<text x="736" y="36" font-family="Cambria, Times New Roman, serif" font-size="14" font-weight="700" fill="' + C.ink + '">C. Orchestrator Bộ Y tế (Semi-honest)</text>' +

      /* Hospitals */
      '<rect x="28" y="50" width="292" height="58" rx="4" fill="' + C.sheet + '" stroke="' + C.teal + '" stroke-width="1.4"/>' +
      '<text x="40" y="72" font-size="12.5" font-weight="700" fill="' + C.ink + '">Bạch Mai (Hà Nội) + Chợ Rẫy (TP.HCM)</text>' +
      '<text x="40" y="92" font-family="Consolas, monospace" font-size="11" fill="' + C.teal + '">1.930 + 1.930 ảnh train (82%) | Trung thực</text>' +

      '<rect x="28" y="116" width="292" height="56" rx="4" fill="' + C.crimsonTint + '" stroke="' + C.crimson + '" stroke-width="1.4"/>' +
      '<text x="40" y="138" font-size="12.5" font-weight="700" fill="' + C.crimson + '">TW Huế (848 ảnh, 18%) - Node Đối kháng</text>' +
      '<text x="40" y="158" font-family="Consolas, monospace" font-size="11" fill="' + C.ink + '">Cấy Backdoor gamma=10 hoặc rớt mạng (Dropout)</text>' +

      /* Client pipeline boxes */
      '<g opacity="' + op("pillar3", 1) + '">' +
      '<rect x="28" y="186" width="292" height="44" rx="4" fill="' + C.tealTint + '" stroke="' + C.teal + '"/>' +
      '<text x="40" y="206" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F3] Verify ML-DSA-65 &amp; Monotonic v</text>' +
      '<text x="40" y="222" font-size="10.5" fill="' + C.ink + '">Từ chối nếu manifest bị sửa hoặc ép rollback</text>' +
      '</g>' +

      '<g opacity="' + op("pillar2", 2) + '">' +
      '<rect x="28" y="238" width="292" height="46" rx="4" fill="' + C.ochreTint + '" stroke="' + C.ochre + '"/>' +
      '<text x="40" y="258" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.ochre + '">[F4-F5] Train ToyCNN + L2 Clip &lt;= 1.50</text>' +
      '<text x="40" y="275" font-size="10.5" fill="' + C.ink + '">Chặn khuếch đại vector ngay tại bệnh viện</text>' +
      '</g>' +

      '<g opacity="' + op("pillar1", 2) + '">' +
      '<rect x="28" y="292" width="292" height="46" rx="4" fill="' + C.tealTint + '" stroke="' + C.teal + '"/>' +
      '<text x="40" y="312" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F6] Double-Masking + Shamir M521</text>' +
      '<text x="40" y="329" font-size="10.5" fill="' + C.ink + '">X25519 + AES-256-CTR | Chia mảnh (t=2, n=3)</text>' +
      '</g>' +

      /* Center Channel flows */
      '<g opacity="' + op("pillar3", 1) + '">' +
      '<rect x="374" y="54" width="308" height="62" rx="4" fill="' + C.tealTint + '" stroke="' + C.teal + '" stroke-width="1.5"/>' +
      '<text x="386" y="75" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F0-F2] Cấp khóa &amp; Ký RoundManifest</text>' +
      '<text x="386" y="94" font-size="11" fill="' + C.ink + '">ML-DSA-65 (PK 1.952 B, Sig 3.309 B)</text>' +
      '<text x="386" y="109" font-size="10.5" fill="' + C.muted + '">Ràng buộc round_id, model_hash, clipping C=1,50</text>' +
      '<line x1="374" y1="85" x2="326" y2="200" stroke="' + C.teal + '" stroke-width="1.8" marker-end="url(#arch-arr-teal)"/>' +
      '</g>' +

      '<g opacity="' + op("pillar1", 2) + '">' +
      '<rect x="374" y="130" width="308" height="60" rx="4" fill="' + C.paper + '" stroke="' + C.teal + '" stroke-width="1.5"/>' +
      '<text x="386" y="152" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F7] Upload vector y_i đã phủ mặt nạ</text>' +
      '<text x="386" y="171" font-size="11" fill="' + C.ink + '">Đúng 173,44 KB/node (không dãn nở bản mã)</text>' +
      '<text x="386" y="185" font-size="10.5" fill="' + C.muted + '">Server chỉ thấy nhiễu (DLG SSIM 0,0275)</text>' +
      '<line x1="320" y1="312" x2="372" y2="164" stroke="' + C.teal + '" stroke-width="1.8" marker-end="url(#arch-arr-teal)"/>' +
      '<line x1="682" y1="160" x2="732" y2="85" stroke="' + C.teal + '" stroke-width="1.8" marker-end="url(#arch-arr-teal)"/>' +
      '</g>' +

      '<g opacity="' + op("pillar1", 3) + '">' +
      '<rect x="374" y="204" width="308" height="58" rx="4" fill="' + C.paper + '" stroke="' + C.teal + '" stroke-width="1.4"/>' +
      '<text x="386" y="225" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F9] Giải cứu Dropout (Shamir t=2, n=3)</text>' +
      '<text x="386" y="244" font-size="11" fill="' + C.ink + '">2 node sống gửi mảnh khóa (M521, 256-bit)</text>' +
      '<text x="386" y="257" font-size="10.5" fill="' + C.muted + '">Unmask thực đo 0,82 đến 1,28 ms trên CPU</text>' +
      '<line x1="682" y1="232" x2="732" y2="112" stroke="' + C.teal + '" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arch-arr-teal)"/>' +
      '</g>' +

      '<g opacity="' + op("pillar3", 4) + '">' +
      '<rect x="374" y="276" width="308" height="62" rx="4" fill="' + C.tealTint + '" stroke="' + C.teal + '" stroke-width="1.5"/>' +
      '<text x="386" y="297" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F13] Phát hành ModelRelease ký PQC</text>' +
      '<text x="386" y="316" font-size="11" fill="' + C.ink + '">Tăng version_monotonic + tách miền chữ ký</text>' +
      '<text x="386" y="331" font-size="10.5" fill="' + C.muted + '">Chặn 9/9 đòn Tamper, Replay &amp; Rollback</text>' +
      '<line x1="736" y1="298" x2="684" y2="306" stroke="' + C.teal + '" stroke-width="1.8" marker-end="url(#arch-arr-teal)"/>' +
      '</g>' +

      /* Server pipeline */
      '<g opacity="' + op("pillar1", 3) + '">' +
      '<rect x="736" y="54" width="356" height="66" rx="4" fill="' + C.sheet + '" stroke="' + C.teal + '" stroke-width="1.5"/>' +
      '<text x="748" y="76" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F8-F9] Cộng triệt tiêu &amp; Unmask tổng</text>' +
      '<text x="748" y="95" font-size="11" fill="' + C.ink + '">Cặp PRG(s_ij) tự khử về 0; thu tổng Delta_agg</text>' +
      '<text x="748" y="111" font-size="10.5" fill="' + C.muted + '">Sai số decode 1,49e-8; fail-closed nếu &lt; t=2</text>' +
      '</g>' +

      '<g opacity="' + op("pillar2", 3) + '">' +
      '<rect x="736" y="130" width="356" height="62" rx="4" fill="' + C.ochreTint + '" stroke="' + C.ochre + '" stroke-width="1.5"/>' +
      '<text x="748" y="151" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.ochre + '">[F10] Aggregate Norm Check &lt;= 4.50</text>' +
      '<text x="748" y="170" font-size="11" fill="' + C.ink + '">Kiểm tra ||Delta_agg||_2 &lt;= |U| * C = 3 * 1,50</text>' +
      '<text x="748" y="185" font-size="10.5" fill="' + C.ink + '">Bắt ngay kẻ trốn F5 (chặn vòng 10 ở S4)</text>' +
      '</g>' +

      '<g opacity="' + op("pillar2", 4) + '">' +
      '<rect x="736" y="202" width="356" height="68" rx="4" fill="' + C.ochreTint + '" stroke="' + C.ochre + '" stroke-width="1.5"/>' +
      '<text x="748" y="223" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.ochre + '">[F11-F12] Held-out Validation Gate</text>' +
      '<text x="748" y="242" font-size="11" fill="' + C.ink + '">Đánh giá w_{t+1} trên 524 ảnh val tách riêng</text>' +
      '<text x="748" y="259" font-size="10.5" fill="' + C.ink + '">Bác bỏ &amp; giữ w_t nếu ASR &gt; 5% (chặn 3 vòng S4)</text>' +
      '</g>' +

      '<g opacity="' + op("pillar3", 4) + '">' +
      '<rect x="736" y="280" width="356" height="58" rx="4" fill="' + C.tealTint + '" stroke="' + C.teal + '" stroke-width="1.5"/>' +
      '<text x="748" y="301" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F13-F14] Ký phát hành, Evidence &amp; Zeroize</text>' +
      '<text x="748" y="320" font-size="11" fill="' + C.ink + '">Lưu JSON Corpus D1-D8, xóa sạch seed trong RAM</text>' +
      '</g>' +
      '</svg>' +
      '<div class="arch-caption-bar"><span>' + esc(activeCaption) + '</span></div>';

    el.innerHTML = svg;
  }

  function renderFunnel(el, data, scenarioKey) {
    if (!el) return;
    var mode = scenarioKey || "skip_clip";
    var isSkip = mode === "skip_clip";

    var f5Status = isSkip ? "BỊ BỎ QUA (BYZANTINE)" : "ĐI QUA (CHUẨN <= 1,50)";
    var f5Color = isSkip ? C.ochre : C.muted;
    var f5Bg = isSkip ? C.ochreTint : C.paper;

    var f10Status = isSkip ? "CHẶN ĐỨNG TẠI F10" : "ĐI QUA (TỔNG <= 4,50)";
    var f10Color = isSkip ? C.teal : C.muted;
    var f10Bg = isSkip ? C.tealTint : C.paper;

    var f12Status = isSkip ? "KHÔNG CẦN KÍCH HOẠT" : "CHẶN ĐỨNG TẠI F12";
    var f12Color = isSkip ? C.muted : C.teal;
    var f12Bg = isSkip ? C.paper : C.tealTint;

    var outcomeTitle = isSkip
      ? "Kết quả S4 Vòng 10: REJECT_F10 (Giữ nguyên mô hình sạch)"
      : "Kết quả S4 Vòng 2, 5, 8: REJECT_F12 (ASR cuối đè xuống 1,79%)";
    var outcomeSub = isSkip
      ? "Khi TW Huế bỏ qua F5 và phóng đại gamma = 10, tổng sau unmask vượt trần 3 x 1,50 = 4,50 nên F10 từ chối ngay trước khi cập nhật w_{t+1}."
      : "Ngay cả khi TW Huế tuân thủ chuẩn nhỏ để lọt qua F5 và F10, ứng viên w_{t+1} có ASR > 5% trên 524 ảnh val độc lập nên F12 bác bỏ và rollback về w_t.";

    var svg =
      '<svg class="svg-stage" viewBox="0 0 1040 250" role="img" aria-label="Sơ đồ phễu 3 lớp phòng vệ F5, F10, F12">' +
      '<defs>' +
      '<marker id="f-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="' + C.border + '"/></marker>' +
      '</defs>' +
      /* Input attacker */
      '<rect x="12" y="34" width="184" height="118" rx="6" fill="' + C.crimsonTint + '" stroke="' + C.crimson + '" stroke-width="1.8"/>' +
      '<text x="24" y="60" font-size="13" font-weight="700" fill="' + C.crimson + '">Đòn tấn công TW Huế</text>' +
      '<text x="24" y="82" font-size="11.5" fill="' + C.ink + '">' + (isSkip ? "Cấy trigger 3x3 + bỏ clip" : "Cấy trigger 3x3 + cắt clip") + '</text>' +
      '<text x="24" y="102" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.crimson + '">' + (isSkip ? "scale gamma = 10" : "||Delta_3||_2 <= 1,50") + '</text>' +
      '<text x="24" y="128" font-size="10.5" fill="' + C.muted + '">Bọc mặt nạ SecAgg+ (Server mù)</text>' +

      '<line x1="196" y1="93" x2="230" y2="93" stroke="' + C.border + '" stroke-width="2" marker-end="url(#f-arr)"/>' +

      /* Gate 1: F5 */
      '<rect x="236" y="24" width="232" height="138" rx="6" fill="' + f5Bg + '" stroke="' + f5Color + '" stroke-width="1.8"/>' +
      '<text x="250" y="48" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.teal + '">LỚP 1 [F5] CLIENT</text>' +
      '<text x="250" y="70" font-size="13.5" font-weight="700" fill="' + C.ink + '">Local L2 Clipping</text>' +
      '<text x="250" y="92" font-family="Consolas, monospace" font-size="12" fill="' + C.ink + '">||Delta_i||_2 &lt;= 1,50</text>' +
      '<text x="250" y="114" font-size="11" fill="' + C.muted + '">Triệt tiêu phóng đại tại nguồn</text>' +
      '<text x="250" y="144" font-family="Consolas, monospace" font-size="11" font-weight="700" fill="' + f5Color + '">' + f5Status + '</text>' +

      '<line x1="468" y1="93" x2="502" y2="93" stroke="' + C.border + '" stroke-width="2" marker-end="url(#f-arr)"/>' +

      /* Gate 2: F10 */
      '<rect x="508" y="24" width="232" height="138" rx="6" fill="' + f10Bg + '" stroke="' + f10Color + '" stroke-width="' + (isSkip ? "2.5" : "1.6") + '"/>' +
      '<text x="522" y="48" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.teal + '">LỚP 2 [F10] SERVER</text>' +
      '<text x="522" y="70" font-size="13.5" font-weight="700" fill="' + C.ink + '">Aggregate Norm Check</text>' +
      '<text x="522" y="92" font-family="Consolas, monospace" font-size="12" fill="' + C.ink + '">||Delta_agg||_2 &lt;= 4,50</text>' +
      '<text x="522" y="114" font-size="11" fill="' + C.muted + '">Chỉ soi tổng sau unmask, giữ riêng tư</text>' +
      '<text x="522" y="144" font-family="Consolas, monospace" font-size="11" font-weight="700" fill="' + f10Color + '">' + f10Status + '</text>' +

      '<line x1="740" y1="93" x2="774" y2="93" stroke="' + C.border + '" stroke-width="2" marker-end="url(#f-arr)"/>' +

      /* Gate 3: F12 */
      '<rect x="780" y="24" width="248" height="138" rx="6" fill="' + f12Bg + '" stroke="' + f12Color + '" stroke-width="' + (!isSkip ? "2.5" : "1.6") + '"/>' +
      '<text x="794" y="48" font-family="Consolas, monospace" font-size="12" font-weight="700" fill="' + C.teal + '">LỚP 3 [F12] RELEASE GATE</text>' +
      '<text x="794" y="70" font-size="13.5" font-weight="700" fill="' + C.ink + '">Held-out Validation Gate</text>' +
      '<text x="794" y="92" font-family="Consolas, monospace" font-size="12" fill="' + C.ink + '">ASR &lt;= 5% (524 ảnh val)</text>' +
      '<text x="794" y="114" font-size="11" fill="' + C.muted + '">Tập val độc lập, không chia cho client</text>' +
      '<text x="794" y="144" font-family="Consolas, monospace" font-size="11" font-weight="700" fill="' + f12Color + '">' + f12Status + '</text>' +

      /* Outcome banner */
      '<rect x="12" y="180" width="1016" height="58" rx="6" fill="' + C.tealTint + '" stroke="' + C.teal + '" stroke-width="1.6"/>' +
      '<text x="28" y="204" font-size="13" font-weight="700" fill="' + C.teal + '">' + esc(outcomeTitle) + '</text>' +
      '<text x="28" y="225" font-size="11.5" fill="' + C.ink + '">' + esc(outcomeSub) + '</text>' +
      '</svg>';

    el.innerHTML = svg;
  }

  function renderPqcFlow(el, data, attackKey) {
    if (!el) return;
    var attacks = data && data.pqc_d8 && data.pqc_d8.tamper_rollback
      ? data.pqc_d8.tamper_rollback.attacks
      : [];
    var chosen = null;
    for (var i = 0; i < attacks.length; i++) {
      if (attacks[i].attack === attackKey) {
        chosen = attacks[i];
        break;
      }
    }
    if (!chosen && attacks.length > 0) chosen = attacks[0];

    var isManifest = chosen && chosen.attack.indexOf("T") === 0;
    var checkLayer = isManifest ? "F3: Xác thực RoundManifest (ML-DSA-65)" : "F13: Xác thực ModelRelease + Monotonic Counter";
    var descMap = {
      T1_tamper_clipping_bound: "Kẻ tấn công sửa ngưỡng cắt C từ 1,50 lên 100 sau khi Server đã ký -> chữ ký ML-DSA-65 không khớp.",
      T3_bitflip_signature: "Lật đúng 1 bit trên chữ ký 3.309 byte -> hàm verify ML-DSA-65 bác bỏ ngay lập tức.",
      R3_rollback_after_restart: "Phát lại bản v2 hợp lệ sau khi bệnh viện khởi động lại (đang ở v3) -> bộ đếm đơn điệu lưu đĩa chặn đứng.",
      R4_domain_separation: "Lấy chữ ký hợp lệ của RoundManifest giả mạo làm ModelRelease -> tách miền (domain separation) từ chối."
    };
    var explanation = chosen ? (descMap[chosen.attack] || chosen.description) : "Không có dữ liệu kiểm thử PQC.";
    var reasonText = chosen ? chosen.reason : "";

    var expLines = wrapLines(explanation, 68);
    var reasonShort = reasonText.length > 72 ? reasonText.slice(0, 69) + "..." : reasonText;

    var svg =
      '<svg class="svg-stage" viewBox="0 0 560 218" role="img" aria-label="Sơ đồ xác thực ML-DSA-65 và chống Rollback tại F2, F3 và F13" style="margin-top:12px;">' +
      '<rect x="8" y="10" width="256" height="82" rx="6" fill="' + (isManifest ? C.tealTint : C.paper) + '" stroke="' + (isManifest ? C.teal : C.rule) + '" stroke-width="' + (isManifest ? "2.2" : "1.4") + '"/>' +
      '<text x="20" y="33" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F2 -&gt; F3] RoundManifest</text>' +
      '<text x="20" y="53" font-size="11.5" fill="' + C.ink + '">Ký: round_id + model_hash + C=1,50</text>' +
      '<text x="20" y="72" font-size="11" fill="' + C.muted + '">Bệnh viện xác thực trước khi train F4</text>' +

      '<rect x="296" y="10" width="256" height="82" rx="6" fill="' + (!isManifest ? C.tealTint : C.paper) + '" stroke="' + (!isManifest ? C.teal : C.rule) + '" stroke-width="' + (!isManifest ? "2.2" : "1.4") + '"/>' +
      '<text x="308" y="33" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.teal + '">[F13] ModelRelease (SP 800-193)</text>' +
      '<text x="308" y="53" font-size="11.5" fill="' + C.ink + '">Ký: checkpoint SHA-256 + version_v</text>' +
      '<text x="308" y="72" font-size="11" fill="' + C.muted + '">Tách miền &amp; bộ đếm đơn điệu bền đĩa</text>' +

      '<rect x="8" y="108" width="544" height="100" rx="6" fill="' + C.crimsonTint + '" stroke="' + C.crimson + '" stroke-width="1.6"/>' +
      '<text x="22" y="130" font-family="Consolas, monospace" font-size="11.5" font-weight="700" fill="' + C.crimson + '">CHẶN THÀNH CÔNG | ' + esc(checkLayer) + '</text>' +
      '<text x="22" y="152" font-size="11.5" fill="' + C.ink + '">' + esc(expLines[0] || "") + '</text>' +
      '<text x="22" y="169" font-size="11.5" fill="' + C.ink + '">' + esc(expLines.slice(1).join(" ")) + '</text>' +
      '<text x="22" y="194" font-family="Consolas, monospace" font-size="10.5" fill="' + C.muted + '">Log thực đo: ' + esc(reasonShort) + '</text>' +
      '</svg>';

    el.innerHTML = svg;
  }

  global.SFLDiagrams = {
    renderParadox: renderParadox,
    renderArchitecture: renderArchitecture,
    renderFunnel: renderFunnel,
    renderPqcFlow: renderPqcFlow
  };
})(window);
