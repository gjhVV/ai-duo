(() => {
  "use strict";

  const state = {
    snapshot: null,
    selectedTicker: null,
    exitSnapshot: null,
    selectedExitTicker: null,
    customExitHoldings: [],
    lookupSnapshot: null,
    lookupQuery: "",
    lookupStatusFilter: "ALL",
    lookupSort: "market_cap",
    lookupReboundOnly: false,
    selectedLookupTicker: null,
    mlSnapshot: null,
    healthReport: null,
    pullbackSnapshot: null,
    t0PatternSnapshot: null,
    peakExitSnapshot: null,
    pullbackQuery: "",
    pullbackTierFilter: "ALL",
    pullbackReboundOnly: false,
    selectedPullbackTicker: null,
    search: "",
    market: "ALL",
    grade: "ALL",
    reboundOnly: false,
    twinOnly: false,
    sortBy: "total_score",
    activeTab: "radar",
  };

  const CUSTOM_EXIT_STORAGE_KEY = "k_bottom_radar_custom_exit_v1";
  const ROUND_TRIP_COST_PCT = 0.35;
  const EXIT_PRESETS = {
    smallcap: { stop_loss_pct: -10.0, take_profit_1_pct: 20.0, take_profit_2_pct: 45.0, trailing_stop_pct: -13.0 },
    standard: { stop_loss_pct: -8.0, take_profit_1_pct: 18.0, take_profit_2_pct: 35.0, trailing_stop_pct: -10.0 },
  };

  const els = {
    modeBanner: document.getElementById("mode-banner"),
    modeTag: document.getElementById("mode-tag"),
    modeMessage: document.getElementById("mode-message"),
    healthPill: document.getElementById("health-pill"),
    modeMeta: document.getElementById("mode-meta"),
    statMarketDate: document.getElementById("stat-market-date"),
    statPassedStage1: document.getElementById("stat-passed-stage1"),
    statFinalCount: document.getElementById("stat-final-count"),
    funnelGrid: document.getElementById("funnel-grid"),
    searchInput: document.getElementById("search-input"),
    marketFilter: document.getElementById("market-filter"),
    gradeFilter: document.getElementById("grade-filter"),
    reboundOnlyToggle: document.getElementById("rebound-only-toggle"),
    twinOnlyToggle: document.getElementById("twin-only-toggle"),
    sortSelect: document.getElementById("sort-select"),
    resultCounter: document.getElementById("result-counter"),
    radarLookupBridge: document.getElementById("radar-lookup-bridge"),
    sectorDiversityBar: document.getElementById("sector-diversity-bar"),
    candidatesTbody: document.getElementById("candidates-tbody"),
    inspectorPanel: document.getElementById("inspector-panel"),
    pullbackTabCount: document.getElementById("pullback-tab-count"),
    pullbackStatusBar: document.getElementById("pullback-status-bar"),
    pullbackSearchInput: document.getElementById("pullback-search-input"),
    pullbackTierFilter: document.getElementById("pullback-tier-filter"),
    pullbackReboundOnlyToggle: document.getElementById("pullback-rebound-only-toggle"),
    pullbackResultCounter: document.getElementById("pullback-result-counter"),
    pullbackSectorBar: document.getElementById("pullback-sector-bar"),
    pullbackTbody: document.getElementById("pullback-tbody"),
    pullbackInspector: document.getElementById("pullback-inspector"),
    lookupTabCount: document.getElementById("lookup-tab-count"),
    lookupStatusBar: document.getElementById("lookup-status-bar"),
    lookupQueryInput: document.getElementById("lookup-query-input"),
    lookupStatusFilter: document.getElementById("lookup-status-filter"),
    lookupSortSelect: document.getElementById("lookup-sort-select"),
    lookupReboundOnlyToggle: document.getElementById("lookup-rebound-only-toggle"),
    lookupResultCounter: document.getElementById("lookup-result-counter"),
    lookupTbody: document.getElementById("lookup-tbody"),
    lookupInspector: document.getElementById("lookup-inspector"),
    exitTabBadge: document.getElementById("exit-tab-badge"),
    exitModeBar: document.getElementById("exit-mode-bar"),
    exitAnalyzerForm: document.getElementById("exit-analyzer-form"),
    exitQueryInput: document.getElementById("exit-query-input"),
    exitStockDatalist: document.getElementById("exit-stock-datalist"),
    exitBuyPriceInput: document.getElementById("exit-buy-price-input"),
    exitBuyDateInput: document.getElementById("exit-buy-date-input"),
    exitPresetSelect: document.getElementById("exit-preset-select"),
    exitCopyWatchlistBtn: document.getElementById("exit-copy-watchlist-btn"),
    exitAnalyzerFeedback: document.getElementById("exit-analyzer-feedback"),
    exitKpis: document.getElementById("exit-kpis"),
    exitTbody: document.getElementById("exit-tbody"),
    exitInspector: document.getElementById("exit-inspector"),
    peakLabBar: document.getElementById("peak-lab-bar"),
    peakStrategiesTbody: document.getElementById("peak-strategies-tbody"),
    peakRadarCountPill: document.getElementById("peak-radar-count-pill"),
    peakRadarTbody: document.getElementById("peak-radar-tbody"),
    peakMetricsTbody: document.getElementById("peak-metrics-tbody"),
    peakCasesTbody: document.getElementById("peak-cases-tbody"),
    mlStatusBar: document.getElementById("ml-status-bar"),
    mlKpis: document.getElementById("ml-kpis"),
    mlFeaturesTitle: document.getElementById("ml-features-title"),
    mlValidationSubtitle: document.getElementById("ml-validation-subtitle"),
    mlAucPill: document.getElementById("ml-auc-pill"),
    mlBrierPill: document.getElementById("ml-brier-pill"),
    mlFeaturesTbody: document.getElementById("ml-features-tbody"),
    mlPredictionsPanel: document.getElementById("ml-predictions-panel"),
    researchJournalTbody: document.getElementById("research-journal-tbody"),
    t0StatusBar: document.getElementById("t0-status-bar"),
    t0MatchedCountPill: document.getElementById("t0-matched-count-pill"),
    t0MatchedTbody: document.getElementById("t0-matched-tbody"),
    t0PhaseTbody: document.getElementById("t0-phase-tbody"),
    t0BacktestPeriodsTbody: document.getElementById("t0-backtest-periods-tbody"),
    t0WinnersTbody: document.getElementById("t0-winners-tbody"),
    backtestKpis: document.getElementById("backtest-kpis"),
    retroSubtitle: document.getElementById("retro-subtitle"),
    calibratedWeightsPill: document.getElementById("calibrated-weights-pill"),
    retroTbody: document.getElementById("retro-tbody"),
    footerSources: document.getElementById("footer-sources"),
    tabCaption: document.getElementById("tab-caption"),
  };

  function normalizeSearch(value) {
    return String(value ?? "").trim().toLowerCase().replace(/\s+/g, "");
  }

  function matchesQuery(fields, rawQuery) {
    const q = String(rawQuery ?? "").trim().toLowerCase();
    const qCompact = normalizeSearch(rawQuery);
    if (!qCompact) return true;
    const joined = fields.join(" ").toLowerCase();
    return joined.includes(q) || normalizeSearch(joined).includes(qCompact);
  }

  function renderReboundBadge(item, withChips = false) {
    if (item?.rebound_confirmed === undefined || item?.rebound_confirmed === null) {
      return "";
    }
    const signals = Array.isArray(item.rebound_signals) ? item.rebound_signals : [];
    const title = signals.length ? signals.join(" · ") : "20일선 회복·거래량 기준봉·추세 전환 대기";
    const badge = item.rebound_confirmed
      ? `<span class="rebound-badge is-confirmed" title="${escapeHtml(title)}">🔥 반등확인</span>`
      : `<span class="rebound-badge is-waiting" title="${escapeHtml(title)}">⏳ 반등대기</span>`;
    if (!withChips) return badge;
    const chipsHtml = signals.length
      ? `<div class="rebound-signal-chips">${signals.map((sig) => `<span class="rebound-signal-chip">✓ ${escapeHtml(sig)}</span>`).join("")}</div>`
      : "";
    return `${badge}${chipsHtml}`;
  }

  function formatEarningsStatusLabel(item) {
    const raw = String(item?.fundamentals?.turnaround_label || "").trim();
    if (raw && raw !== "자료 부족") return raw;
    const quarters = Array.isArray(item?.quarterly_trend) ? item.quarterly_trend : [];
    const confirmed = quarters.filter((q) => !q.is_consensus && q.op_profit_eok != null);
    const series = confirmed.length >= 2 ? confirmed : quarters.filter((q) => q.op_profit_eok != null);
    if (series.length >= 2) {
      const prev = Number(series[series.length - 2].op_profit_eok);
      const curr = Number(series[series.length - 1].op_profit_eok);
      const margin = series[series.length - 1].op_margin_pct;
      const marginTxt = margin != null ? ` · 영익률 ${Number(margin).toFixed(1)}%` : "";
      if (curr > 0 && prev <= 0) return `분기 영업이익 흑자전환${marginTxt}`;
      if (curr > 0 && prev > 0) {
        if (curr > prev) {
          const qoq = ((curr - prev) / Math.abs(prev)) * 100;
          return `분기 영업이익 성장 (+${qoq.toFixed(1)}% QoQ${marginTxt})`;
        }
        return `분기 흑자 유지${marginTxt}`;
      }
      if (curr < 0 && prev > 0) return `분기 영업이익 적자전환 주의`;
      return `분기 영업적자 지속 주의`;
    }
    const opm = item?.fundamentals?.op_margin_pct;
    if (opm != null && Number.isFinite(Number(opm))) {
      const val = Number(opm);
      return val > 0 ? `연간 흑자 유지 (영익률 ${val.toFixed(1)}%)` : `연간 영업적자 (영익률 ${val.toFixed(1)}%)`;
    }
    return "실적 데이터 미제공";
  }

  function renderQuarterlyTrendSection(quarters) {
    const rows = Array.isArray(quarters) ? quarters : [];
    if (!rows.length) {
      return `
        <div class="section-block">
          <div class="section-kicker"><span>최근 4분기 실적 추이</span><span class="mono">분기 실적</span></div>
          <div style="font-size:12px; color:var(--muted);">최근 4분기 세부 표가 아직 수집되지 않았습니다. 오른쪽 '네이버 증권 ↗'에서 확인해 주세요.</div>
        </div>
      `;
    }
    const body = rows
      .map((q) => {
        const rev = q.revenue_eok != null ? `${formatInt(Math.round(Number(q.revenue_eok)))}억` : "-";
        const opVal = q.op_profit_eok != null ? Number(q.op_profit_eok) : null;
        const opCls = opVal != null ? (opVal > 0 ? "is-up" : opVal < 0 ? "is-down" : "") : "";
        const opTxt = opVal != null ? `${opVal >= 0 ? "+" : ""}${formatInt(Math.round(opVal))}억` : "-";
        const opmVal = q.op_margin_pct != null ? Number(q.op_margin_pct) : null;
        const opmTxt = opmVal != null ? `${opmVal.toFixed(1)}%` : "-";
        const label = `${escapeHtml(q.period || "-")}${q.is_consensus ? " (E)" : ""}`;
        return `
          <tr>
            <td>${label}</td>
            <td>${rev}</td>
            <td class="${opCls}">${opTxt}</td>
            <td class="${opCls}">${opmTxt}</td>
          </tr>
        `;
      })
      .join("");
    return `
      <div class="section-block">
        <div class="section-kicker">
          <span>최근 4분기 실적 추이</span>
          <span class="mono">매출 · 영업이익 · 영익률</span>
        </div>
        <table class="quarterly-table" aria-label="최근 4분기 실적 추이">
          <thead>
            <tr>
              <th>분기</th>
              <th>매출액</th>
              <th>영업이익</th>
              <th>영익률</th>
            </tr>
          </thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    `;
  }

  function renderDisclosuresSection(disclosures, ticker, name) {
    const items = Array.isArray(disclosures) ? disclosures : [];
    const dartSearchUrl = `https://dart.fss.or.kr/dsab007/main.do?textCrpNm=${encodeURIComponent(name || ticker || "")}`;
    if (!items.length) {
      return `
        <div class="section-block">
          <div class="section-kicker">
            <span>최근 OpenDART 공시</span>
            <a class="naver-link" style="font-size:11px; padding:2px 7px;" href="${dartSearchUrl}" target="_blank" rel="noopener noreferrer">DART 전체보기 ↗</a>
          </div>
          <div style="font-size:12px; color:var(--muted);">최근 수집된 주요 공시가 없습니다. 진입 전 DART 전체보기에서 최신 공시를 확인하세요.</div>
        </div>
      `;
    }
    const tagMap = {
      catalyst: { label: "촉매", cls: "is-catalyst" },
      overhang: { label: "오버행", cls: "is-overhang" },
      general: { label: "공시", cls: "is-general" },
    };
    const listHtml = items
      .map((d) => {
        const tag = tagMap[d.category] || tagMap.general;
        const titleHtml = d.url
          ? `<a class="disclosure-link" href="${escapeHtml(d.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(d.title)} ↗</a>`
          : `<span class="disclosure-link">${escapeHtml(d.title)}</span>`;
        return `
          <li class="disclosure-item">
            <span class="disclosure-tag ${tag.cls}">${tag.label}</span>
            ${titleHtml}
            <span class="disclosure-date">${escapeHtml(d.date || "")}</span>
          </li>
        `;
      })
      .join("");
    return `
      <div class="section-block">
        <div class="section-kicker">
          <span>최근 OpenDART 공시 (${items.length}건)</span>
          <a class="naver-link" style="font-size:11px; padding:2px 7px;" href="${dartSearchUrl}" target="_blank" rel="noopener noreferrer">DART 전체보기 ↗</a>
        </div>
        <ul class="disclosure-list">${listHtml}</ul>
      </div>
    `;
  }

  function renderInvestDisciplineBox() {
    return `
      <div class="invest-discipline-box">
        <strong>📋 실전 매수 전 반드시 지킬 3가지 원칙</strong>
        <ol>
          <li><strong>손익비·손절 준수</strong>: 승률 35~40% 손익비 구조 — 진입 즉시 <code>매도 시그널(Exit)</code>에 등록해 <code>-8~10%</code> 손절·<code>+12%</code> 본전보호·분할익절 준수</li>
          <li><strong>소액 분산 테스트</strong>: 초기 1~3개월은 시드의 10~20%, 종목당 3~5%씩 4~5종목 분산하며 실전 원장 성적 확인</li>
          <li><strong>2분 최종 확인</strong>: 위 <strong>최근 4분기 실적 흐름</strong>과 <strong>OpenDART 공시 원문(수주 규모·유증/CB 여부)</strong>·뉴스 악재 확인 후 진입</li>
        </ol>
      </div>
    `;
  }

  function buildMiniSparklineSvg(closes, ma20 = 0) {
    const nums = Array.isArray(closes)
      ? closes
          .map((v) => Number(v && typeof v === "object" ? v.close : v))
          .filter((v) => Number.isFinite(v) && v > 0)
      : [];
    if (nums.length < 2) {
      return `<span class="mini-spark-empty">—</span>`;
    }
    const w = 86;
    const h = 28;
    const padX = 2;
    const padY = 3;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const maVal = Number(ma20) > 0 ? Number(ma20) : 0;
    const all = maVal > 0 ? [...nums, maVal] : nums;
    const minP = Math.min(...all);
    const maxP = Math.max(...all);
    const span = Math.max(maxP - minP, 1);
    const xOf = (i) => padX + (i / Math.max(nums.length - 1, 1)) * plotW;
    const yOf = (v) => padY + plotH - ((v - minP) / span) * plotH;
    const path = nums.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const first = nums[0];
    const last = nums[nums.length - 1];
    const stroke = last > first ? "#c63428" : last < first ? "#1b5ca8" : "#626c7a";
    const fill = last > first ? "rgba(198,52,40,0.10)" : last < first ? "rgba(27,92,168,0.10)" : "rgba(98,108,122,0.08)";
    const areaPath = `${path} L${xOf(nums.length - 1).toFixed(1)},${(h - padY).toFixed(1)} L${xOf(0).toFixed(1)},${(h - padY).toFixed(1)} Z`;
    const maLine =
      maVal > 0
        ? `<line x1="${padX}" y1="${yOf(maVal).toFixed(1)}" x2="${w - padX}" y2="${yOf(maVal).toFixed(1)}" stroke="#94a3b8" stroke-dasharray="2 2" stroke-width="0.9" />`
        : "";
    return `
      <svg class="mini-spark-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="최근 20거래일 미니 차트">
        ${maLine}
        <path d="${areaPath}" fill="${fill}" />
        <path d="${path}" fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" />
        <circle cx="${xOf(nums.length - 1).toFixed(1)}" cy="${yOf(last).toFixed(1)}" r="2" fill="${stroke}" />
      </svg>
    `;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Number(n).toLocaleString("ko-KR");
  }

  function formatSignedPct(n, digits = 1) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    const num = Number(n);
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(digits)}%`;
  }

  function formatEok(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    const num = Number(n);
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toLocaleString("ko-KR", { maximumFractionDigits: 0 })}억`;
  }

  async function loadSnapshot() {
    const urls = [
      "./data/radar_snapshot.json",
      "../data/radar_snapshot.json",
      "./data/radar_snapshot.sample.json",
      "../data/radar_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && Array.isArray(data.candidates)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    throw new Error("스냅샷 JSON 파일을 불러올 수 없습니다.");
  }

  async function loadExitSnapshot() {
    const urls = [
      "./data/exit_snapshot.json",
      "../data/exit_snapshot.json",
      "./data/exit_snapshot.sample.json",
      "../data/exit_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && Array.isArray(data.positions)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadMLSnapshot() {
    const urls = [
      "./data/ml_snapshot.json",
      "../data/ml_snapshot.json",
      "./data/ml_snapshot.sample.json",
      "../data/ml_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.meta && Array.isArray(data.feature_importances)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadLookupSnapshot() {
    const urls = [
      "./data/stock_lookup.json",
      "../data/stock_lookup.json",
      "./data/stock_lookup.sample.json",
      "../data/stock_lookup.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.meta && Array.isArray(data.stocks)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadPipelineHealth() {
    const urls = [
      "./data/pipeline_health.json",
      "../data/pipeline_health.json",
      "./data/pipeline_health.sample.json",
      "../data/pipeline_health.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.overall_status && Array.isArray(data.files)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadPullbackSnapshot() {
    const urls = [
      "./data/pullback_snapshot.json",
      "../data/pullback_snapshot.json",
      "./data/pullback_snapshot.sample.json",
      "../data/pullback_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.meta && Array.isArray(data.candidates)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadT0PatternSnapshot() {
    const urls = [
      "./data/t0_pattern_snapshot.json",
      "../data/t0_pattern_snapshot.json",
      "./data/t0_pattern_snapshot.sample.json",
      "../data/t0_pattern_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.meta && Array.isArray(data.phase_metrics)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  async function loadPeakExitSnapshot() {
    const urls = [
      "./data/peak_exit_snapshot.json",
      "../data/peak_exit_snapshot.json",
      "./data/peak_exit_snapshot.sample.json",
      "../data/peak_exit_snapshot.sample.json",
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && data.meta && Array.isArray(data.strategy_backtests)) {
            return { data, loadedFrom: url };
          }
        }
      } catch (_) {
        // Fallback to next URL
      }
    }
    return null;
  }

  function renderHealthPill(health) {
    if (!els.healthPill) return;
    if (!health || !health.overall_status) {
      els.healthPill.hidden = true;
      return;
    }
    const status = String(health.overall_status).toUpperCase();
    const alerts = Array.isArray(health.alerts) ? health.alerts : [];
    const files = Array.isArray(health.files) ? health.files : [];
    const okCount = files.filter((f) => f.status === "OK").length;
    const statusMap = {
      OK: { cls: "is-ok", text: `🟢 시스템 정상 (${okCount}/${files.length})` },
      WARN: { cls: "is-warn", text: `🟡 점검 ${Math.max(1, alerts.length)}건` },
      ERROR: { cls: "is-error", text: `🔴 오류 ${Math.max(1, alerts.length)}건` },
    };
    const info = statusMap[status] || statusMap.WARN;
    const fileLines = files.map((f) => {
      const icon = f.status === "OK" ? "✓" : f.status === "WARN" ? "!" : "✕";
      const rec = f.record_count != null ? ` (${formatInt(f.record_count)}건)` : "";
      const note = f.note ? ` — ${f.note}` : "";
      return `${icon} ${f.label || f.name}${rec}${note}`;
    });
    const alertLines = alerts.length ? ["", "[경고]", ...alerts.map((a) => `• ${a}`)] : [];
    const tooltip = [health.summary || "파이프라인 상태 점검", ...fileLines, ...alertLines].join("\n");

    els.healthPill.className = `health-pill ${info.cls}`;
    els.healthPill.textContent = info.text;
    els.healthPill.title = tooltip;
    els.healthPill.hidden = false;
  }

  function renderHeaderAndBanner(snapshot) {
    const { meta } = snapshot;
    const isLive = meta.data_mode === "live";

    els.modeBanner.classList.toggle("is-live", isLive);
    els.modeTag.textContent = isLive ? "LIVE SNAPSHOT" : "SAMPLE PREVIEW";
    const regimeMap = {
      BULL: { label: "🟢 상승장", cls: "is-bull" },
      NEUTRAL: { label: "🟡 횡보장", cls: "is-neutral" },
      BEAR: { label: "🔴 하락장 방어", cls: "is-bear" },
    };
    const regimeInfo = meta.market_regime ? regimeMap[meta.market_regime] : null;
    const cutoffText =
      meta.market_regime === "BEAR" && meta.effective_min_score != null
        ? ` · 컷오프 ${Number(meta.effective_min_score).toFixed(0)}점`
        : "";
    const regimeHtml = regimeInfo
      ? `<span class="regime-badge ${regimeInfo.cls}">${regimeInfo.label}${escapeHtml(cutoffText)}</span>`
      : "";
    els.modeMessage.innerHTML = isLive
      ? `실데이터 스냅샷이 연결되었습니다. (${escapeHtml(meta.market_date)} 기준)${regimeHtml}`
      : `현재 UI·계약 검증용 샘플 스냅샷(data/radar_snapshot.sample.json)을 표시 중입니다. Codex 백엔드 실행 시 실데이터로 자동 전환됩니다.${regimeHtml}`;
    els.modeMeta.textContent = `schema v${snapshot.schema_version}`;

    els.statMarketDate.textContent = meta.market_date;
    els.statPassedStage1.textContent = `${formatInt(meta.passed_stage1_count)} / ${formatInt(meta.universe_count)}`;
    els.statFinalCount.textContent = `Top ${meta.final_candidate_count}`;
    els.footerSources.textContent = `Sources: ${(meta.data_sources || []).join(" · ")}`;
  }

  function renderSectorDiversityBar(candidates) {
    if (!els.sectorDiversityBar) return;
    if (!Array.isArray(candidates) || candidates.length === 0) {
      els.sectorDiversityBar.hidden = true;
      return;
    }
    const counts = new Map();
    candidates.forEach((c) => {
      const sec = c.sector || "업종 미분류";
      counts.set(sec, (counts.get(sec) || 0) + 1);
    });
    const entries = [...counts.entries()].sort((a, b) => b[1] - a[1]);
    const currentSearch = state.search.trim();
    els.sectorDiversityBar.hidden = false;
    els.sectorDiversityBar.innerHTML = [
      `<button type="button" class="sector-chip ${currentSearch === "" ? "is-active" : ""}" data-sector-chip="">전체 업종 (${candidates.length})</button>`,
      ...entries.map(
        ([sector, count]) =>
          `<button type="button" class="sector-chip ${currentSearch === sector ? "is-active" : ""}" data-sector-chip="${escapeHtml(sector)}">${escapeHtml(sector)} ${count}</button>`
      ),
    ].join("");
  }

  function renderFunnel(snapshot) {
    const items = snapshot.funnel_stats || [];
    const totalUniverse = items[0]?.count || snapshot.meta.universe_count || 1;

    els.funnelGrid.innerHTML = items
      .map((item, idx) => {
        const pct = ((item.count / totalUniverse) * 100).toFixed(idx === 0 ? 0 : 1);
        const isFinal = idx === items.length - 1;
        return `
          <div class="funnel-card ${isFinal ? "is-final" : ""}">
            <div class="funnel-top">
              <span class="funnel-label">${escapeHtml(item.label)}</span>
              <span class="funnel-ratio">${pct}%</span>
            </div>
            <div class="funnel-count">${formatInt(item.count)}</div>
            <div class="funnel-note">${escapeHtml(item.note)}</div>
          </div>
        `;
      })
      .join("");
  }

  function getFilteredCandidates() {
    const list = (state.snapshot?.candidates || []).filter((c) => {
      if (state.market !== "ALL" && c.market !== state.market) return false;
      if (state.grade !== "ALL" && c.grade !== state.grade) return false;
      if (state.reboundOnly && c.rebound_confirmed !== true) return false;
      if (state.twinOnly && (c.flow_20d?.twin_buy_days || 0) < 5) return false;
      if (state.search.trim()) {
        if (
          !matchesQuery(
            [c.name, c.ticker, c.sector, c.sector_context?.leader_name || ""],
            state.search
          )
        ) {
          return false;
        }
      }
      return true;
    });

    const mlProbOf = (ticker) => {
      const pred = (state.mlSnapshot?.predictions || []).find((p) => p.ticker === ticker);
      return pred ? Number(pred.win_prob_60d_pct) : null;
    };

    const sorted = [...list];
    sorted.sort((a, b) => {
      if (state.sortBy === "hybrid") {
        const pa = mlProbOf(a.ticker);
        const pb = mlProbOf(b.ticker);
        const ha = pa !== null ? 0.6 * a.total_score + 0.4 * pa : a.total_score;
        const hb = pb !== null ? 0.6 * b.total_score + 0.4 * pb : b.total_score;
        return hb - ha;
      }
      if (state.sortBy === "ml_prob") {
        const pa = mlProbOf(a.ticker);
        const pb = mlProbOf(b.ticker);
        if (pa !== null && pb !== null && pb !== pa) return pb - pa;
        if (pb !== null && pa === null) return 1;
        if (pa !== null && pb === null) return -1;
        return b.total_score - a.total_score;
      }
      if (state.sortBy === "rs_20d") {
        const ra = a.relative_strength_20d_pct != null ? Number(a.relative_strength_20d_pct) : -999;
        const rb = b.relative_strength_20d_pct != null ? Number(b.relative_strength_20d_pct) : -999;
        if (rb !== ra) return rb - ra;
        return b.total_score - a.total_score;
      }
      if (state.sortBy === "smart_money") {
        return (b.flow_20d?.smart_money_mcap_pct || 0) - (a.flow_20d?.smart_money_mcap_pct || 0);
      }
      if (state.sortBy === "low_dist") {
        return (a.dist_from_52w_low_pct || 0) - (b.dist_from_52w_low_pct || 0);
      }
      if (state.sortBy === "catchup_gap") {
        return (b.sector_context?.catchup_gap_pct || 0) - (a.sector_context?.catchup_gap_pct || 0);
      }
      return b.total_score - a.total_score;
    });
    return sorted;
  }

  function calcPositionRatio(c) {
    // Approximate position between 52w low (0%) and 52w high (100%)
    const fromLow = Math.max(0, Number(c.dist_from_52w_low_pct) || 0);
    const fromHigh = Math.abs(Number(c.dist_from_52w_high_pct) || 0);
    const denom = fromLow + fromHigh;
    if (denom <= 0) return 20;
    return Math.max(6, Math.min(94, (fromLow / denom) * 100));
  }

  function openStockInLookup(ticker, queryText) {
    const lookupTabBtn = document.getElementById("tab-btn-lookup");
    state.lookupStatusFilter = "ALL";
    state.lookupQuery = queryText || ticker || "";
    state.selectedLookupTicker = ticker || null;
    if (els.lookupStatusFilter) els.lookupStatusFilter.value = "ALL";
    if (els.lookupQueryInput) els.lookupQueryInput.value = state.lookupQuery;
    if (lookupTabBtn) lookupTabBtn.click();
    renderLookupPanel();
  }

  function renderRadarLookupBridge(rawQuery, topMatchesCount) {
    if (!els.radarLookupBridge) return;
    const qCompact = normalizeSearch(rawQuery);
    const lookupStocks = state.lookupSnapshot?.stocks || [];
    if (!qCompact || !lookupStocks.length) {
      els.radarLookupBridge.hidden = true;
      els.radarLookupBridge.innerHTML = "";
      return;
    }
    const topTickers = new Set((state.snapshot?.candidates || []).map((c) => c.ticker));
    const hits = lookupStocks
      .filter((s) => !topTickers.has(s.ticker) && matchesQuery([s.name, s.ticker, s.sector], rawQuery))
      .sort((a, b) => {
        const aExact = normalizeSearch(a.name) === qCompact || normalizeSearch(a.ticker) === qCompact ? 0 : 1;
        const bExact = normalizeSearch(b.name) === qCompact || normalizeSearch(b.ticker) === qCompact ? 0 : 1;
        if (aExact !== bExact) return aExact - bExact;
        return (b.market_cap_eok || 0) - (a.market_cap_eok || 0);
      })
      .slice(0, 6);

    if (!hits.length) {
      if (topMatchesCount === 0) {
        els.radarLookupBridge.hidden = false;
        els.radarLookupBridge.innerHTML = `
          <span><strong>전 종목 검색</strong>에서도 '${escapeHtml(rawQuery.trim())}' 종목이 없습니다.</span>
          <a class="lookup-bridge-chip" href="https://github.com/gjhVV/ai-duo/actions/workflows/stock-inspect.yml" target="_blank" rel="noopener noreferrer">
            🔍 실시간 1종목 정밀 조회 ↗
          </a>
        `;
      } else {
        els.radarLookupBridge.hidden = true;
        els.radarLookupBridge.innerHTML = "";
      }
      return;
    }

    const chips = hits
      .map((s) => {
        const badge = lookupStatusBadge(s.selection_status);
        return `
          <button
            type="button"
            class="lookup-bridge-chip"
            data-bridge-ticker="${escapeHtml(s.ticker)}"
            data-bridge-name="${escapeHtml(s.name)}"
          >
            <span>${escapeHtml(s.name)}</span>
            <span class="mono">${escapeHtml(s.ticker)}</span>
            <span>${Number(s.total_score || 0).toFixed(1)}점 · ${escapeHtml(badge.label)}</span>
          </button>
        `;
      })
      .join("");
    els.radarLookupBridge.hidden = false;
    els.radarLookupBridge.innerHTML = `
      <strong>🔍 Top 20 밖 전 종목에서 발견 (클릭해 바로 진단):</strong>
      ${chips}
    `;
  }

  function renderCandidatesTable() {
    renderSectorDiversityBar(state.snapshot?.candidates || []);
    const filtered = getFilteredCandidates();
    renderRadarLookupBridge(state.search, filtered.length);
    els.resultCounter.textContent = `${filtered.length}개 종목 표시 중`;

    if (filtered.length === 0) {
      const hint = state.search.trim()
        ? "오늘 Top 20 후보에는 일치하는 종목이 없습니다. 위의 '🔍 Top 20 밖 전 종목에서 발견' 버튼을 눌러 바로 4단계 진단을 확인하세요."
        : "조건에 일치하는 후보 종목이 없습니다. 필터를 완화해 보세요.";
      els.candidatesTbody.innerHTML = `
        <tr>
          <td colspan="8" class="empty-state">${hint}</td>
        </tr>
      `;
      els.inspectorPanel.innerHTML = `<div class="empty-state">왼쪽 목록에서 종목을 선택해 주세요.</div>`;
      return;
    }

    const exists = filtered.some((c) => c.ticker === state.selectedTicker);
    if (!exists) {
      state.selectedTicker = filtered[0].ticker;
    }

    const mlStatus = state.mlSnapshot?.meta?.model_status || "SHADOW";
    const mlPredMap = new Map(
      (state.mlSnapshot?.predictions || []).map((p) => [p.ticker, p])
    );

    els.candidatesTbody.innerHTML = filtered
      .map((c) => {
        const isSelected = c.ticker === state.selectedTicker;
        const chgClass = c.change_1d_pct > 0 ? "is-up" : c.change_1d_pct < 0 ? "is-down" : "";
        const posPct = calcPositionRatio(c).toFixed(0);
        const mlPred = mlPredMap.get(c.ticker);
        const mlBadgeHtml = mlPred
          ? `<div><span class="ml-inline-badge ${mlStatus === "ACTIVE" ? "" : "is-shadow"}" title="AI 60거래일 상승 확률 (${escapeHtml(mlStatus)})">AI ${Number(mlPred.win_prob_60d_pct).toFixed(1)}%</span></div>`
          : "";
        const rsVal = c.relative_strength_20d_pct != null ? Number(c.relative_strength_20d_pct) : null;
        const rsHtml =
          rsVal !== null && Number.isFinite(rsVal)
            ? `<div class="rs-inline ${rsVal >= 0 ? "is-pos" : "is-neg"}" title="최근 20거래일 시장 지수 대비 초과수익률">RS ${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p</div>`
            : "";
        const miniCloses = Array.isArray(c.price_series) ? c.price_series.map((pt) => pt.close) : [];
        const miniMa20 = miniCloses.length >= 20
          ? miniCloses.slice(-20).reduce((acc, v) => acc + Number(v || 0), 0) / 20
          : 0;
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-ticker="${escapeHtml(c.ticker)}">
            <td class="rank-num">${c.rank}</td>
            <td>
              <div class="stock-title">
                <span>${escapeHtml(c.name)}</span>
                ${renderReboundBadge(c)}
              </div>
              <div class="stock-sub">
                <span class="market-badge">${escapeHtml(c.market)}</span>
                <span class="mono">${escapeHtml(c.ticker)}</span>
                <span>· ${escapeHtml(c.sector)}</span>
              </div>
            </td>
            <td class="mini-spark-cell">${buildMiniSparklineSvg(miniCloses, miniMa20)}</td>
            <td class="align-right">
              <div class="price-main">${formatInt(c.current_price)}</div>
              <div class="price-chg ${chgClass}">${formatSignedPct(c.change_1d_pct, 2)}</div>
              ${rsHtml}
            </td>
            <td class="range-cell">
              <div class="range-numbers">
                <span class="is-up">저 ${formatSignedPct(c.dist_from_52w_low_pct, 1)}</span>
                <span class="is-down">고 ${formatSignedPct(c.dist_from_52w_high_pct, 1)}</span>
              </div>
              <div class="range-track" title="52주 최저가~최고가 사이 현재 위치">
                <div class="range-fill" style="width: ${posPct}%"></div>
              </div>
            </td>
            <td class="align-right">
              <div class="flow-main">${formatSignedPct(c.flow_20d.smart_money_mcap_pct, 2)}</div>
              <div class="flow-sub">쌍끌이 ${c.flow_20d.twin_buy_days}일${c.flow_20d.divergence_detected ? " · 괴리" : ""}</div>
            </td>
            <td class="align-right">
              <div class="sector-gap">-${c.sector_context.catchup_gap_pct.toFixed(1)}%p</div>
              <div class="sector-leader-sub">vs ${escapeHtml(c.sector_context.leader_name)}</div>
            </td>
            <td class="align-right">
              <span class="score-pill">
                <span class="score-val">${c.total_score.toFixed(1)}</span>
                <span class="grade-badge grade-${escapeHtml(c.grade)}">${escapeHtml(c.grade)}</span>
              </span>
              ${mlBadgeHtml}
            </td>
          </tr>
        `;
      })
      .join("");

    const selected = filtered.find((c) => c.ticker === state.selectedTicker) || filtered[0];
    renderInspector(selected);
  }

  function buildDualChartSvg(series) {
    if (!Array.isArray(series) || series.length < 2) {
      return `<div class="empty-state">시계열 데이터가 부족합니다.</div>`;
    }

    const w = 420;
    const h = 158;
    const padL = 12;
    const padR = 12;
    const padT = 14;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const prices = series.map((p) => p.close);
    const flows = series.map((p) => p.cum_smart_flow_eok);

    const pMin = Math.min(...prices);
    const pMax = Math.max(...prices);
    const fMin = Math.min(...flows, 0);
    const fMax = Math.max(...flows, 1);

    const xOf = (i) => padL + (i / (series.length - 1)) * plotW;
    const yPrice = (v) => padT + plotH - ((v - pMin) / Math.max(pMax - pMin, 1)) * plotH;
    const yFlow = (v) => padT + plotH - ((v - fMin) / Math.max(fMax - fMin, 1)) * plotH;

    const pricePath = series
      .map((pt, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yPrice(pt.close).toFixed(1)}`)
      .join(" ");

    const flowPath = series
      .map((pt, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yFlow(pt.cum_smart_flow_eok).toFixed(1)}`)
      .join(" ");

    const zeroY = yFlow(0);
    const flowArea =
      `${flowPath} L${xOf(series.length - 1).toFixed(1)},${zeroY.toFixed(1)} ` +
      `L${xOf(0).toFixed(1)},${zeroY.toFixed(1)} Z`;

    const firstDate = series[0].date;
    const midDate = series[Math.floor(series.length / 2)].date;
    const lastDate = series[series.length - 1].date;
    const lastPt = series[series.length - 1];

    return `
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="최근 20거래일 주가 및 외인·기관 누적 수급 차트">
        <defs>
          <linearGradient id="flowGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#c63428" stop-opacity="0.22" />
            <stop offset="100%" stop-color="#c63428" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${w - padR}" y2="${zeroY.toFixed(1)}" stroke="#d9d5cb" stroke-dasharray="3 3" stroke-width="1" />
        <path d="${flowArea}" fill="url(#flowGrad)" />
        <path d="${flowPath}" fill="none" stroke="#c63428" stroke-width="2" stroke-linejoin="round" />
        <path d="${pricePath}" fill="none" stroke="#141923" stroke-width="2.2" stroke-linejoin="round" />
        <circle cx="${xOf(series.length - 1).toFixed(1)}" cy="${yPrice(lastPt.close).toFixed(1)}" r="3.5" fill="#141923" />
        <circle cx="${xOf(series.length - 1).toFixed(1)}" cy="${yFlow(lastPt.cum_smart_flow_eok).toFixed(1)}" r="3.5" fill="#c63428" />
        <text x="${padL}" y="${h - 6}" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(firstDate)}</text>
        <text x="${(w / 2).toFixed(0)}" y="${h - 6}" text-anchor="middle" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(midDate)}</text>
        <text x="${w - padR}" y="${h - 6}" text-anchor="end" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(lastDate)}</text>
      </svg>
    `;
  }

  function renderInspector(c) {
    if (!c) return;
    const cw = state.snapshot?.retrospective?.calibrated_weights || {};
    const max2 = Number(cw.stage2_price) > 0 ? Number(cw.stage2_price) : 30;
    const max3 = Number(cw.stage3_flow) > 0 ? Number(cw.stage3_flow) : 35;
    const max4 = Number(cw.stage4_catalyst) > 0 ? Number(cw.stage4_catalyst) : 35;
    const s2Pct = Math.min(100, (c.scores.stage2_price / max2) * 100).toFixed(0);
    const s3Pct = Math.min(100, (c.scores.stage3_flow / max3) * 100).toFixed(0);
    const s4Pct = Math.min(100, (c.scores.stage4_catalyst / max4) * 100).toFixed(0);

    const gateLabels = [
      ["normal_listing", "정상거래"],
      ["liquidity_ok", "유동성 통과"],
      ["financial_safe", "재무 안전"],
      ["debt_ok", "부채비율 통과"],
      ["overhang_safe", "오버행 안전"],
    ];

    const gateHtml = gateLabels
      .filter(([key]) => c.stage1_checks?.[key])
      .map(([, label]) => `<span class="gate-chip">✓ ${label}</span>`)
      .join("");

    const reasonsHtml = (c.evidence_reasons || [])
      .map((r) => `<li>${escapeHtml(r)}</li>`)
      .join("");

    const riskHtml =
      c.risk_notes && c.risk_notes.length > 0
        ? `
          <div class="risk-box">
            <strong>체크할 리스크</strong>
            ${c.risk_notes.map((r) => `<div>• ${escapeHtml(r)}</div>`).join("")}
          </div>
        `
        : "";

    els.inspectorPanel.innerHTML = `
      <div class="inspector-head">
        <div>
          <div class="inspector-title-row">
            <h2 class="inspector-name">${escapeHtml(c.name)}</h2>
            <span class="grade-badge grade-${escapeHtml(c.grade)}">${escapeHtml(c.grade)}</span>
            <span class="score-val">${c.total_score.toFixed(1)}점</span>
            ${renderReboundBadge(c)}
          </div>
          <div class="inspector-meta">
            <span class="mono">${escapeHtml(c.ticker)}</span>
            <span>${escapeHtml(c.market)}</span>
            <span>${escapeHtml(c.sector)}</span>
            <span>시총 ${formatInt(c.market_cap_eok)}억</span>
          </div>
          ${
            Array.isArray(c.rebound_signals) && c.rebound_signals.length
              ? `<div class="rebound-signal-chips">${c.rebound_signals.map((sig) => `<span class="rebound-signal-chip">✓ ${escapeHtml(sig)}</span>`).join("")}</div>`
              : ""
          }
        </div>
        <a class="naver-link" href="${escapeHtml(c.naver_url)}" target="_blank" rel="noopener noreferrer">
          네이버 증권 ↗
        </a>
      </div>

      <div class="section-block no-border" style="margin-top: 14px;">
        <div class="section-kicker">
          <span>단계별 점수 분해</span>
          <span class="mono">100점 만점</span>
        </div>
        <div class="score-bars">
          <div class="score-bar-row">
            <span>2단계 바닥·거래량</span>
            <div class="score-bar-track"><div class="score-bar-fill" style="width:${s2Pct}%"></div></div>
            <span class="score-bar-num">${c.scores.stage2_price.toFixed(1)} / ${max2.toFixed(1)}</span>
          </div>
          <div class="score-bar-row">
            <span>3단계 외인·기관 수급</span>
            <div class="score-bar-track"><div class="score-bar-fill is-flow" style="width:${s3Pct}%"></div></div>
            <span class="score-bar-num">${c.scores.stage3_flow.toFixed(1)} / ${max3.toFixed(1)}</span>
          </div>
          <div class="score-bar-row">
            <span>4단계 촉매·키맞추기</span>
            <div class="score-bar-track"><div class="score-bar-fill is-catalyst" style="width:${s4Pct}%"></div></div>
            <span class="score-bar-num">${c.scores.stage4_catalyst.toFixed(1)} / ${max4.toFixed(1)}</span>
          </div>
        </div>
        ${(() => {
          const pred = (state.mlSnapshot?.predictions || []).find((p) => p.ticker === c.ticker);
          if (!pred) return "";
          const modeLabel = state.mlSnapshot?.meta?.model_status === "ACTIVE" ? "AI 60일 상승 확률 (ACTIVE)" : "AI 60일 상승 확률 (SHADOW)";
          return `
            <div class="ml-prob-box">
              <div>
                <div class="ml-prob-title">${modeLabel}</div>
                <div class="ml-prob-drivers">${escapeHtml((pred.top_drivers || []).join(" · "))}</div>
              </div>
              <span class="ml-prob-val">${Number(pred.win_prob_60d_pct).toFixed(1)}%</span>
            </div>
          `;
        })()}
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>20거래일 주가 vs 외인·기관 누적 수급</span>
          <span class="mono">외인 ${formatEok(c.flow_20d.foreign_eok)} · 기관 ${formatEok(c.flow_20d.inst_eok)}</span>
        </div>
        <div class="chart-box">
          <div class="chart-legend">
            <div class="legend-items">
              <span class="legend-item"><span class="legend-swatch swatch-price"></span>종가 추이</span>
              <span class="legend-item"><span class="legend-swatch swatch-flow"></span>외인+기관 누적 순매수</span>
            </div>
            <span class="mono">거래량 ${c.volume_ratio_20d.toFixed(2)}x</span>
          </div>
          <div id="inspector-echarts-chart" class="echarts-box">${buildDualChartSvg(c.price_series)}</div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>1단계 지뢰 제거 통과 &amp; 핵심 지표</span>
        </div>
        <div class="gate-list">${gateHtml}</div>
        <div class="kv-grid" style="margin-top: 10px;">
          <div class="kv-cell"><span class="kv-label">PER / PBR</span><span class="kv-val">${c.fundamentals.per ?? "—"} / ${c.fundamentals.pbr ?? "—"}</span></div>
          <div class="kv-cell"><span class="kv-label">ROE / 영업이익률</span><span class="kv-val">${c.fundamentals.roe_pct ?? "—"}% / ${c.fundamentals.op_margin_pct ?? "—"}%</span></div>
          <div class="kv-cell"><span class="kv-label">부채비율</span><span class="kv-val">${c.fundamentals.debt_ratio_pct ?? "—"}%</span></div>
        </div>
      </div>

      ${renderQuarterlyTrendSection(c.quarterly_trend)}

      ${renderDisclosuresSection(c.recent_disclosures, c.ticker, c.name)}

      ${renderAIBriefSection(c.ai_brief)}

      <div class="section-block">
        <div class="section-kicker">
          <span>업종 52주 신고가 키맞추기 &amp; 실적</span>
        </div>
        <div class="sector-box">
          <strong>${escapeHtml(c.sector)}</strong> 대장주 <strong>${escapeHtml(c.sector_context.leader_name)}</strong>(${escapeHtml(c.sector_context.leader_ticker)})이 52주 최고가 대비
          <span class="mono"><strong>${formatSignedPct(c.sector_context.leader_dist_52w_high_pct, 1)}</strong></span> 수준인 반면, 본 종목은
          <span class="mono"><strong>${c.sector_context.catchup_gap_pct.toFixed(1)}%p</strong></span> 후발 할인 상태입니다.
          <div style="margin-top:4px; color: var(--pass); font-weight:600;">• ${escapeHtml(formatEarningsStatusLabel(c))}</div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>선정 핵심 근거</span></div>
        <ul class="evidence-list">${reasonsHtml}</ul>
        ${riskHtml}
        ${renderInvestDisciplineBox()}
      </div>
    `;
    mountInspectorEChart(c.price_series);
  }

  function mountInspectorEChart(series) {
    const el = document.getElementById("inspector-echarts-chart");
    if (!el || typeof window.echarts === "undefined" || !Array.isArray(series) || series.length < 2) {
      return;
    }
    const existing = window.echarts.getInstanceByDom(el);
    if (existing) existing.dispose();
    const chart = window.echarts.init(el);
    chart.setOption({
      animationDuration: 280,
      tooltip: { trigger: "axis" },
      grid: { left: 48, right: 48, top: 14, bottom: 24 },
      xAxis: {
        type: "category",
        data: series.map((p) => p.date),
        axisLabel: { fontSize: 10, color: "#64748b" },
      },
      yAxis: [
        {
          type: "value",
          scale: true,
          axisLabel: { fontSize: 10, color: "#64748b", formatter: (v) => `${Math.round(v).toLocaleString()}` },
          splitLine: { lineStyle: { color: "#eef2f6" } },
        },
        {
          type: "value",
          scale: true,
          axisLabel: { fontSize: 10, color: "#0f766e", formatter: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(0)}억` },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "종가",
          type: "line",
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#1d4ed8" },
          itemStyle: { color: "#1d4ed8" },
          data: series.map((p) => p.close),
        },
        {
          name: "누적수급(억)",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 1.8, type: "dashed", color: "#0f766e" },
          itemStyle: { color: "#0f766e" },
          areaStyle: { color: "rgba(15,118,110,0.08)" },
          data: series.map((p) => Number(p.cum_smart_flow_eok || 0)),
        },
      ],
    });
  }

  function renderAIBriefSection(brief) {
    if (!brief || typeof brief !== "object") return "";
    const bulls = (brief.bull_points || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("");
    const bears = (brief.bear_points || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("");
    const news = (brief.news_summary || []).map((x) => `<div>• ${escapeHtml(x)}</div>`).join("");
    return `
      <div class="section-block">
        <div class="section-kicker">
          <span>🤖 AI Bull vs Bear 반론 · 요약</span>
          <span class="mono">${escapeHtml(brief.model_name || "gemini")}</span>
        </div>
        <div class="ai-brief-grid">
          <div class="ai-brief-col is-bull"><strong>매수 찬성 (Bull)</strong><ul>${bulls}</ul></div>
          <div class="ai-brief-col is-bear"><strong>핵심 반론 (Bear)</strong><ul>${bears}</ul></div>
        </div>
        ${news ? `<div class="ai-brief-news">${news}</div>` : ""}
        ${brief.action_plan ? `<div class="ai-brief-plan">실행 전략: ${escapeHtml(brief.action_plan)}</div>` : ""}
      </div>
    `;
  }

  function renderRetrospective(snapshot, t0Snap) {
    const { retrospective: retro, backtest: fallbackBt } = snapshot;
    const t0Bt = t0Snap?.backtest;
    const useT0Bt = Boolean(t0Bt && Number(t0Bt.total_picks || 0) > 0);
    const bt = useT0Bt
      ? {
          hit_rate_20d_pct: Number(t0Bt.hit_rate_20d_pct || 0),
          hit_rate_60d_pct: Number(t0Bt.hit_rate_60d_pct || 0),
          avg_return_60d_pct: Number(t0Bt.avg_return_60d_pct || 0),
          kospi_benchmark_60d_pct: Number(t0Bt.kospi_benchmark_60d_pct || 0),
          max_drawdown_pct: Number(t0Bt.max_drawdown_pct || 0),
          sample_picks: Number(t0Bt.total_picks || 0),
          lookback_label: t0Bt.lookback_label || "무누수 T0 워크포워드 검증",
          alpha_60d_pct: Number(t0Bt.alpha_60d_pct || 0),
        }
      : fallbackBt;

    const winnerCount = t0Snap?.meta?.winner_count ?? retro.winner_count;
    const controlCount = t0Snap?.meta?.control_count ?? retro.control_count;

    if (els.t0StatusBar) {
      if (t0Snap?.meta) {
        const isLive = t0Snap.meta.data_mode === "live";
        const modeTxt = isLive ? "LIVE T0 패턴 분석 · 백테스트" : "SAMPLE T0 미리보기";
        els.t0StatusBar.innerHTML = `<span><strong>${modeTxt}</strong> (${escapeHtml(t0Snap.meta.market_date || "-")}) — 52주 신고가 성공군 <strong>${formatInt(winnerCount)}</strong>종목 vs 저가 대조군 <strong>${formatInt(controlCount)}</strong>종목의 저점 전후(T-20~+20D) 패턴을 검증·백테스트해 저가권 ${formatInt(t0Snap.meta.low_zone_scanned_count || 0)}종목 중 <strong>Top ${formatInt(t0Snap.meta.matched_candidate_count || 0)}</strong>을 추출했습니다.</span><span class="mono">T0 schema v${escapeHtml(t0Snap.schema_version || "1.0.0")}</span>`;
      } else {
        els.t0StatusBar.innerHTML = `<span>52주 신고가 성공군 vs 대조군 역추적 검증 결과입니다.</span>`;
      }
    }

    const alphaSub =
      useT0Bt && Number.isFinite(bt.alpha_60d_pct)
        ? `KOSPI ${formatSignedPct(bt.kospi_benchmark_60d_pct, 1)} (Alpha ${formatSignedPct(bt.alpha_60d_pct, 1)}p)`
        : `동일 기간 KOSPI ${formatSignedPct(bt.kospi_benchmark_60d_pct, 1)}`;

    const kpis = [
      {
        label: "역추적 표본 (성공 vs 대조)",
        value: `${winnerCount} vs ${controlCount}`,
        sub: retro.window_label,
        cls: "",
      },
      {
        label: "20거래일 승률",
        value: `${bt.hit_rate_20d_pct.toFixed(1)}%`,
        sub: `누적 ${bt.sample_picks}개 검증 종목`,
        cls: "is-pass",
      },
      {
        label: "60거래일 승률",
        value: `${bt.hit_rate_60d_pct.toFixed(1)}%`,
        sub: bt.lookback_label,
        cls: "is-pass",
      },
      {
        label: "60거래일 평균 수익률",
        value: formatSignedPct(bt.avg_return_60d_pct, 1),
        sub: alphaSub,
        cls: bt.avg_return_60d_pct >= 0 ? "is-up" : "is-down",
      },
      {
        label: "최대 낙폭 (MDD)",
        value: `${bt.max_drawdown_pct.toFixed(1)}%`,
        sub: "과거 무누수 시뮬레이션",
        cls: "is-down",
      },
    ];

    els.backtestKpis.innerHTML = kpis
      .map(
        (k) => `
          <div class="kpi-card">
            <div class="kpi-label">${escapeHtml(k.label)}</div>
            <div class="kpi-value ${k.cls}">${escapeHtml(k.value)}</div>
            <div class="kpi-sub">${escapeHtml(k.sub)}</div>
          </div>
        `
      )
      .join("");

    // 1) Matched low-price candidates discovered by validated T0 launch pattern
    const matched = t0Snap?.matched_low_candidates || [];
    if (els.t0MatchedCountPill) {
      els.t0MatchedCountPill.textContent = `저가 매칭 Top ${matched.length}`;
    }
    if (els.t0MatchedTbody) {
      els.t0MatchedTbody.innerHTML = matched.length
        ? matched
            .map((c) => {
              const chgCls = c.change_1d_pct > 0 ? "is-up" : c.change_1d_pct < 0 ? "is-down" : "";
              const rsVal = c.relative_strength_20d_pct != null ? Number(c.relative_strength_20d_pct) : null;
              const rsHtml =
                rsVal !== null && Number.isFinite(rsVal)
                  ? `<div class="rs-inline ${rsVal >= 0 ? "is-pos" : "is-neg"}">RS ${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p</div>`
                  : "";
              const dryTxt =
                c.vol_dryup_10_60_ratio != null ? `응축 ${Number(c.vol_dryup_10_60_ratio).toFixed(2)}x` : "—";
              const sigChips = (c.matched_signals || [])
                .slice(0, 3)
                .map((s) => `<span class="t0-sig-chip">✓ ${escapeHtml(s)}</span>`)
                .join("");
              const simTxt = (c.similar_winners || []).length
                ? `<div class="flow-sub" style="margin-top:4px;">유사 선행주: ${escapeHtml(c.similar_winners.join(" · "))}</div>`
                : "";
              return `
                <tr data-t0-ticker="${escapeHtml(c.ticker)}" data-t0-name="${escapeHtml(c.name)}" style="cursor:pointer;" title="클릭하면 🔍 종목 조회·진단으로 이동합니다">
                  <td class="rank-cell">${c.rank}</td>
                  <td>
                    <div class="stock-title"><span>${escapeHtml(c.name)}</span>${renderReboundBadge(c)}</div>
                    <div class="stock-sub">
                      <span class="market-badge">${escapeHtml(c.market)}</span>
                      <span class="mono">${escapeHtml(c.ticker)}</span>
                      <span>· ${escapeHtml(c.sector)}</span>
                    </div>
                  </td>
                  <td class="mini-spark-cell">${buildMiniSparklineSvg(c.price_series)}</td>
                  <td class="align-right">
                    <div class="price-main">${formatInt(c.current_price)}원</div>
                    <div class="price-chg ${chgCls}">${formatSignedPct(c.change_1d_pct, 2)}</div>
                    ${rsHtml}
                  </td>
                  <td class="align-right mono" style="font-size:12px;">
                    <div class="is-up">저 +${Number(c.dist_from_52w_low_pct).toFixed(1)}%</div>
                    <div class="is-down">고 ${Number(c.dist_from_52w_high_pct).toFixed(1)}%</div>
                  </td>
                  <td class="align-right">
                    <div class="flow-main">${formatSignedPct(c.flow_20d_mcap_pct || 0, 2)}</div>
                    <div class="flow-sub">${escapeHtml(dryTxt)}</div>
                  </td>
                  <td style="max-width: 280px;">
                    <div class="t0-sig-list">${sigChips}</div>
                    ${simTxt}
                  </td>
                  <td class="align-right">
                    <span class="score-pill">
                      <span class="score-val">${Number(c.t0_match_score).toFixed(1)}</span>
                      <span class="grade-badge grade-${escapeHtml(c.grade)}">${escapeHtml(c.grade)}</span>
                    </span>
                  </td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="8" class="empty-state">T0 이륙 패턴 매칭 데이터를 기다리는 중입니다.</td></tr>`;
    }

    // 2) T0 Pre-low vs Launch phase metrics
    const metrics = t0Snap?.phase_metrics || [];
    if (els.t0PhaseTbody) {
      els.t0PhaseTbody.innerHTML = metrics.length
        ? metrics
            .map((m) => {
              const phaseLabel = m.phase === "pre_t0" ? "저점 직전 (T-20~-1)" : "이륙 초입 (T0~+20D)";
              const diffSign = m.diff > 0 ? "+" : "";
              const diffCls = m.direction === "higher" ? (m.diff > 0 ? "is-up" : "") : m.direction === "lower" ? (m.diff < 0 ? "is-pass" : "") : "";
              return `
                <tr>
                  <td><span class="phase-chip phase-${escapeHtml(m.phase)}">${phaseLabel}</span></td>
                  <td style="font-weight:700;">${escapeHtml(m.label)}</td>
                  <td class="align-right mono" style="font-weight:700;">${Number(m.winner_median).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td class="align-right mono" style="color:var(--muted);">${Number(m.control_median).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td class="align-right mono ${diffCls}" style="font-weight:700;">${diffSign}${Number(m.diff).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td style="font-size:12.5px; color:var(--ink-secondary); max-width:360px;">${escapeHtml(m.insight)}</td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="6" class="empty-state">T0 구간별 분석 데이터가 아직 없습니다.</td></tr>`;
    }

    // 3) Per-period leakage-safe walk-forward backtest table
    const periods = t0Snap?.backtest?.periods || [];
    if (els.t0BacktestPeriodsTbody) {
      els.t0BacktestPeriodsTbody.innerHTML = periods.length
        ? periods
            .map((p) => {
              const alphaCls = p.alpha_60d_pct >= 0 ? "is-up" : "is-down";
              const bestTxt = p.best_pick_name
                ? `${escapeHtml(p.best_pick_name)} <span class="mono is-up">(${formatSignedPct(p.best_pick_return_60d_pct || 0, 1)})</span>`
                : "—";
              return `
                <tr>
                  <td class="mono" style="font-weight:700;">${escapeHtml(p.anchor_date)}</td>
                  <td class="align-right mono">${p.pick_count}개</td>
                  <td class="align-right mono">${Number(p.hit_rate_20d_pct).toFixed(1)}% / ${formatSignedPct(p.avg_return_20d_pct, 1)}</td>
                  <td class="align-right mono" style="font-weight:700;">${Number(p.hit_rate_60d_pct).toFixed(1)}% / ${formatSignedPct(p.avg_return_60d_pct, 1)}</td>
                  <td class="align-right mono">${formatSignedPct(p.kospi_return_60d_pct, 1)}</td>
                  <td class="align-right mono ${alphaCls}" style="font-weight:700;">${formatSignedPct(p.alpha_60d_pct, 1)}p</td>
                  <td>${bestTxt}</td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="7" class="empty-state">과거 시점별 백테스트 검증 결과를 준비 중입니다.</td></tr>`;
    }

    // 4) Real 52w-high winner case studies
    const winners = t0Snap?.winner_cases || [];
    if (els.t0WinnersTbody) {
      els.t0WinnersTbody.innerHTML = winners.length
        ? winners
            .map((w) => {
              const ret60 =
                w.return_60d_from_t0_pct != null ? formatSignedPct(w.return_60d_from_t0_pct, 1) : "집계중";
              const d20 = w.days_to_ma20 != null ? `${w.days_to_ma20}일` : "—";
              const sigs = (w.launch_signals || [])
                .map((s) => `<span class="t0-sig-chip">${escapeHtml(s)}</span>`)
                .join("");
              return `
                <tr>
                  <td>
                    <div class="stock-title">
                      <a href="${escapeHtml(w.naver_url)}" target="_blank" rel="noopener noreferrer" style="color:inherit; text-decoration:none;">${escapeHtml(w.name)} ↗</a>
                    </div>
                    <div class="stock-sub">
                      <span class="market-badge">${escapeHtml(w.market)}</span>
                      <span class="mono">${escapeHtml(w.ticker)}</span>
                      <span>· ${escapeHtml(w.sector)}</span>
                    </div>
                  </td>
                  <td class="align-right mono">
                    <div>${escapeHtml(w.t0_date)}</div>
                    <div class="flow-sub">${formatInt(w.t0_price)}원</div>
                  </td>
                  <td class="align-right mono">
                    <div style="font-weight:700;">${formatInt(w.current_price)}원</div>
                    <div class="flow-sub is-up">+${Number(w.gain_from_t0_pct).toFixed(1)}%</div>
                  </td>
                  <td class="align-right mono is-up" style="font-weight:700;">${ret60}</td>
                  <td class="align-right mono">
                    <div>20선 ${d20}</div>
                    <div class="flow-sub">수급 ${formatSignedPct(w.launch_smart_flow_mcap_pct || 0, 2)}</div>
                  </td>
                  <td><div class="t0-sig-list">${sigs}</div></td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="6" class="empty-state">실제 52주 신고가 선행 사례를 수집 중입니다.</td></tr>`;
    }

    els.retroSubtitle.textContent = `${retro.period_label} · ${retro.window_label}`;
    const cw = retro.calibrated_weights;
    els.calibratedWeightsPill.textContent = `보정 가중치: 2단계 ${cw.stage2_price} / 3단계 ${cw.stage3_flow} / 4단계 ${cw.stage4_catalyst}`;

    els.retroTbody.innerHTML = (retro.signals || [])
      .map((s) => {
        const deltaStr = s.weight_delta > 0 ? `+${s.weight_delta.toFixed(1)}` : s.weight_delta.toFixed(1);
        const deltaClass = s.weight_delta > 0 ? "is-up" : s.weight_delta < 0 ? "is-down" : "";
        return `
          <tr>
            <td>
              <div style="font-weight:700;">${escapeHtml(s.name)}</div>
              <div class="stock-sub mono">${escapeHtml(s.id)} · ${escapeHtml(s.stage.toUpperCase())}</div>
            </td>
            <td>
              <div class="compare-bars">
                <div class="compare-line">
                  <span class="is-up" style="font-weight:600;">성공군</span>
                  <div class="bar-bg"><div class="bar-winner" style="width:${s.winner_rate_pct}%"></div></div>
                  <span class="mono align-right">${s.winner_rate_pct.toFixed(1)}%</span>
                </div>
                <div class="compare-line">
                  <span style="color:var(--muted);">대조군</span>
                  <div class="bar-bg"><div class="bar-control" style="width:${s.control_rate_pct}%"></div></div>
                  <span class="mono align-right">${s.control_rate_pct.toFixed(1)}%</span>
                </div>
              </div>
            </td>
            <td class="align-right">
              <span class="lift-badge ${s.lift >= 2.5 ? "is-strong" : ""}">${s.lift.toFixed(2)}x</span>
            </td>
            <td class="align-right mono ${deltaClass}" style="font-weight:600;">${deltaStr}pt</td>
            <td style="font-size:12.5px; color: var(--ink-secondary); max-width: 360px;">${escapeHtml(s.insight)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function buildExitChartSvg(position) {
    const series = position.price_series || [];
    if (series.length < 2) {
      return `<div class="empty-state">시계열 데이터가 부족합니다.</div>`;
    }
    const w = 420;
    const h = 158;
    const padL = 12;
    const padR = 12;
    const padT = 14;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const allPrices = [
      ...series.map((p) => Number(p.close)),
      ...series.map((p) => Number(p.ma20)).filter((v) => v > 0),
      Number(position.avg_buy_price),
      Number(position.suggested_stop_price),
    ].filter((v) => Number.isFinite(v) && v > 0);

    const minP = Math.min(...allPrices) * 0.985;
    const maxP = Math.max(...allPrices) * 1.015;
    const xOf = (i) => padL + (i / (series.length - 1)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minP) / Math.max(maxP - minP, 1)) * plotH;

    const closePath = series
      .map((pt, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(pt.close).toFixed(1)}`)
      .join(" ");
    const maPoints = series
      .map((pt, i) => (pt.ma20 > 0 ? `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(pt.ma20).toFixed(1)}` : ""))
      .filter(Boolean)
      .join(" ");

    const buyY = yOf(position.avg_buy_price).toFixed(1);
    const stopY = yOf(position.suggested_stop_price).toFixed(1);
    const lastPt = series[series.length - 1];
    const firstDate = series[0].date;
    const midDate = series[Math.floor(series.length / 2)].date;
    const lastDate = lastPt.date;

    return `
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="보유 종목 20거래일 종가, 20일선, 매수가, 방어 손절가 차트">
        <line x1="${padL}" y1="${buyY}" x2="${w - padR}" y2="${buyY}" stroke="#117456" stroke-dasharray="4 3" stroke-width="1.3" />
        <line x1="${padL}" y1="${stopY}" x2="${w - padR}" y2="${stopY}" stroke="#c63428" stroke-dasharray="3 3" stroke-width="1.3" />
        ${maPoints ? `<path d="${maPoints}" fill="none" stroke="#1b5ca8" stroke-width="1.6" stroke-dasharray="4 2" />` : ""}
        <path d="${closePath}" fill="none" stroke="#141923" stroke-width="2.2" stroke-linejoin="round" />
        <circle cx="${xOf(series.length - 1).toFixed(1)}" cy="${yOf(lastPt.close).toFixed(1)}" r="3.5" fill="#141923" />
        <text x="${padL}" y="${h - 6}" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(firstDate)}</text>
        <text x="${(w / 2).toFixed(0)}" y="${h - 6}" text-anchor="middle" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(midDate)}</text>
        <text x="${w - padR}" y="${h - 6}" text-anchor="end" font-size="10.5" fill="#626c7a" font-family="IBM Plex Mono, monospace">${escapeHtml(lastDate)}</text>
      </svg>
    `;
  }

  function renderExitInspector(p) {
    if (!p) {
      els.exitInspector.innerHTML = `<div class="empty-state">왼쪽 목록에서 보유 종목을 선택해 주세요.</div>`;
      return;
    }
    const retClass = p.return_pct > 0 ? "is-up" : p.return_pct < 0 ? "is-down" : "";
    const statusText = {
      EXIT_ALERT: "🔴 청산·방어 경보",
      TAKE_PROFIT: "🟡 분할 익절 구간",
      HOLD: "🟢 보유 유지",
    }[p.status] || p.status;

    const signalDefs = [
      ["stop_loss_hit", "절대 손절 이탈", "alert"],
      ["trailing_stop_hit", "트레일링 스탑 이탈", "alert"],
      ["below_ma20", "20일선 이탈 (-2%/2일)", "alert"],
      ["flow_reversal", "외인·기관 수급 반전", "alert"],
      ["climax_volume", "고점 거래량 폭증 음봉", "alert"],
      ["overhang_alert", "유증·CB 오버행 공시", "alert"],
      ["zombie_stagnant", "20일 좀비 횡보 (<+3%)", "alert"],
      ["time_stop_hit", "시간 손절 도달", "alert"],
      ["take_profit_1_hit", "1차 분할 익절", "profit"],
      ["take_profit_2_hit", "2차 분할 익절", "profit"],
      ["overheated_ma20", "단기 과열 (MA20 +25%↑)", "profit"],
    ];

    const signalHtml = signalDefs
      .map(([key, label, kind]) => {
        const active = Boolean(p.signals?.[key]);
        const cls = active ? (kind === "alert" ? "is-alert" : "is-profit") : "is-ok";
        const prefix = active ? (kind === "alert" ? "!" : "★") : "✓";
        return `<span class="signal-pill ${cls}">${prefix} ${label}</span>`;
      })
      .join("");

    const reasonsHtml = (p.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    const netRet =
      p.net_return_pct != null && Number.isFinite(Number(p.net_return_pct))
        ? Number(p.net_return_pct)
        : Number(p.return_pct || 0) - ROUND_TRIP_COST_PCT;
    const netRetClass = netRet > 0 ? "is-up" : netRet < 0 ? "is-down" : "";
    const atrInfo =
      p.atr_20d_pct != null && Number.isFinite(Number(p.atr_20d_pct))
        ? `ATR ${Number(p.atr_20d_pct).toFixed(1)}% · 동적 ${p.dynamic_trailing_stop_pct != null ? `${Number(p.dynamic_trailing_stop_pct).toFixed(1)}%` : "—"}`
        : "ATR 계산 대기";

    els.exitInspector.innerHTML = `
      <div class="inspector-head">
        <div>
          <div class="inspector-title-row">
            <h2 class="inspector-name">${escapeHtml(p.name)}</h2>
            <span class="status-chip status-${escapeHtml(p.status)}">${statusText}</span>
          </div>
          <div class="inspector-meta">
            <span class="mono">${escapeHtml(p.ticker)}</span>
            <span>${escapeHtml(p.market)} · ${escapeHtml(p.sector)}</span>
            <span>보유 ${p.holding_trading_days}거래일 (${escapeHtml(p.buy_date)})</span>
          </div>
        </div>
        <a class="naver-link" href="${escapeHtml(p.naver_url)}" target="_blank" rel="noopener noreferrer">
          네이버 증권 ↗
        </a>
      </div>

      <div class="section-block no-border" style="margin-top: 14px;">
        <div class="section-kicker">
          <span>권고 액션</span>
          <span class="mono" style="font-size:13px;">
            <strong class="${retClass}" style="font-size:14px;">${formatSignedPct(p.return_pct, 2)}</strong>
            <span class="${netRetClass}" style="font-size:11.5px; opacity:0.88; margin-left:6px;" title="수수료·세금·슬리피지 왕복 0.35% 차감">(순 ${formatSignedPct(netRet, 2)})</span>
          </span>
        </div>
        <div style="font-weight:700; font-size:14.5px; color: var(--ink);">${escapeHtml(p.action_label)}</div>
        <div class="kv-grid" style="margin-top: 10px;">
          <div class="kv-cell"><span class="kv-label">평균 매수가</span><span class="kv-val">${formatInt(p.avg_buy_price)}원</span></div>
          <div class="kv-cell"><span class="kv-label">현재가 (20일선)</span><span class="kv-val">${formatInt(p.current_price)} (${formatInt(Math.round(p.ma20))})</span></div>
          <div class="kv-cell"><span class="kv-label">자동 방어 손절가</span><span class="kv-val is-up">${formatInt(p.suggested_stop_price)}원</span></div>
        </div>
        <div class="stock-sub mono" style="margin-top: 6px;">${escapeHtml(atrInfo)} · 왕복비용 0.35% 반영</div>
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>종가 · 20일선 · 매수가 · 방어 손절가</span>
          <span class="mono">고점 대비 ${formatSignedPct(p.drawdown_from_peak_pct, 1)}</span>
        </div>
        <div class="chart-box">
          <div class="chart-legend">
            <div class="legend-items">
              <span class="legend-item"><span class="legend-swatch swatch-price"></span>종가</span>
              <span class="legend-item"><span class="legend-swatch swatch-ma20"></span>20일선</span>
              <span class="legend-item"><span class="legend-swatch swatch-buy"></span>매수가</span>
              <span class="legend-item"><span class="legend-swatch swatch-stop"></span>손절가</span>
            </div>
            <span class="mono">5D ${formatEok(p.flow_5d_eok)}</span>
          </div>
          ${buildExitChartSvg(p)}
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>매도 시그널 점검 (11개 항목)</span></div>
        <div class="signal-grid">${signalHtml}</div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>판정 근거</span></div>
        <ul class="evidence-list">${reasonsHtml}</ul>
        ${p.notes ? `<div class="risk-box" style="background: var(--surface-subtle); color: var(--ink-secondary); border: 1px solid var(--border);"><strong>내 매수 메모</strong><div>${escapeHtml(p.notes)}</div></div>` : ""}
      </div>
    `;
  }

  function loadCustomExitHoldings() {
    try {
      const raw = localStorage.getItem(CUSTOM_EXIT_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveCustomExitHoldings(items) {
    try {
      localStorage.setItem(CUSTOM_EXIT_STORAGE_KEY, JSON.stringify(items));
    } catch (_) {
      // Ignore storage quota errors
    }
  }

  function buildKnownStockCatalog() {
    const map = new Map();
    (state.snapshot?.candidates || []).forEach((c) => {
      map.set(c.ticker, { source: "radar", data: c });
    });
    (state.exitSnapshot?.positions || []).forEach((p) => {
      if (!map.has(p.ticker)) {
        map.set(p.ticker, { source: "exit", data: p });
      }
    });
    (state.lookupSnapshot?.stocks || []).forEach((s) => {
      if (!map.has(s.ticker)) {
        map.set(s.ticker, { source: "lookup", data: s });
      }
    });
    return map;
  }

  function findKnownStockByQuery(query) {
    const q = String(query || "").trim();
    if (!q) return null;
    const codeMatch = q.match(/(?<![A-Za-z0-9])([A-Za-z0-9]{6})(?![A-Za-z0-9])/);
    const catalog = buildKnownStockCatalog();
    if (codeMatch && /\d/.test(codeMatch[1])) {
      const code = codeMatch[1].toUpperCase();
      if (catalog.has(code)) {
        return catalog.get(code);
      }
    }
    const qCompact = normalizeSearch(q);
    for (const entry of catalog.values()) {
      if (normalizeSearch(entry.data.name) === qCompact || normalizeSearch(entry.data.ticker) === qCompact) {
        return entry;
      }
    }
    for (const entry of catalog.values()) {
      if (matchesQuery([entry.data.name, entry.data.ticker], q)) {
        return entry;
      }
    }
    return null;
  }

  function populateExitDatalist() {
    if (!els.exitStockDatalist) return;
    const catalog = buildKnownStockCatalog();
    els.exitStockDatalist.innerHTML = [...catalog.values()]
      .slice(0, 2000)
      .map(({ data }) => `<option value="${escapeHtml(data.name)} (${escapeHtml(data.ticker)})"></option>`)
      .join("");
  }

  function evaluateCustomHolding(holding) {
    const preset = EXIT_PRESETS[holding.preset] || EXIT_PRESETS.smallcap;
    const stopLossPct = Number(holding.stop_loss_pct ?? preset.stop_loss_pct);
    const tp1Pct = Number(holding.take_profit_1_pct ?? preset.take_profit_1_pct);
    const tp2Pct = Number(holding.take_profit_2_pct ?? preset.take_profit_2_pct);
    const baseTrailingPct = Number(holding.trailing_stop_pct ?? preset.trailing_stop_pct);
    const regime = state.snapshot?.meta?.market_regime || state.exitSnapshot?.meta?.market_regime || null;
    const effectiveTrailingPct = regime === "BEAR" ? Math.min(-3.0, baseTrailingPct + 2.0) : baseTrailingPct;
    const avgBuy = Math.max(1, Math.round(Number(holding.avg_buy_price) || 1));
    const buyDate = holding.buy_date || state.snapshot?.meta?.market_date || new Date().toISOString().slice(0, 10);
    const known = findKnownStockByQuery(holding.ticker || holding.name);
    const marketDate = state.snapshot?.meta?.market_date || new Date().toISOString().slice(0, 10);
    const daysElapsed = Math.max(
      0,
      Math.round((new Date(marketDate) - new Date(buyDate)) / (1000 * 60 * 60 * 24) * (5 / 7))
    );

    if (!known) {
      const cleanTicker = (String(holding.ticker || "").match(/\d{6}/) || ["000000"])[0];
      const stopPrice = Math.max(1, Math.round(avgBuy * (1 + stopLossPct / 100)));
      return {
        ticker: cleanTicker,
        name: holding.name || cleanTicker,
        market: "KOSPI",
        sector: "전 종목 정밀 분석 대기",
        avg_buy_price: avgBuy,
        buy_date: buyDate,
        shares: 0,
        holding_trading_days: daysElapsed,
        current_price: avgBuy,
        change_1d_pct: 0,
        return_pct: 0,
        peak_price_since_buy: avgBuy,
        drawdown_from_peak_pct: 0,
        dist_from_52w_high_pct: -20,
        ma20: avgBuy,
        volume_ratio_20d: 1,
        flow_5d_eok: 0,
        flow_20d_eok: 0,
        suggested_stop_price: stopPrice,
        status: "HOLD",
        action_label: "🔎 정밀 분석 대기 (watchlist.json 등록 권장)",
        signals: {
          stop_loss_hit: false,
          trailing_stop_hit: false,
          below_ma20: false,
          flow_reversal: false,
          climax_volume: false,
          overhang_alert: false,
          time_stop_hit: false,
          take_profit_1_hit: false,
          take_profit_2_hit: false,
          overheated_ma20: false,
        },
        reasons: [
          "일일 스냅샷 인덱스에 없는 초소형·저유동성 종목입니다. 상단 '전 종목 정밀 분석 ↗' 또는 'watchlist.json 복사'로 실시간 네이버 시세·수급·OpenDART 공시를 조회하세요.",
          `설정된 기준: 손절 ${stopLossPct}% (${formatInt(stopPrice)}원) · 1차 익절 +${tp1Pct}% · 2차 익절 +${tp2Pct}%`,
        ],
        notes: holding.notes || `사용자 추가 (${holding.preset === "standard" ? "중대형주" : "옵션 C 스몰캡"} 프리셋)`,
        naver_url: `https://stock.naver.com/domestic/stock/${cleanTicker}/price`,
        price_series: [{ date: buyDate.slice(5), close: avgBuy, ma20: avgBuy }],
        _isCustom: true,
        _customId: holding.id,
      };
    }

    const d = known.data;
    const currentPrice = Number(d.current_price);
    const rawSeries = Array.isArray(d.price_series)
      ? d.price_series
      : Array.isArray(d.recent_closes)
        ? d.recent_closes.map((close, idx, arr) => ({
            date: `D-${arr.length - 1 - idx}`,
            close: Number(close),
          }))
        : [];
    const closes = rawSeries.map((pt) => Number(pt.close)).filter((v) => v > 0);
    const ma20 =
      Number(d.ma20) > 0
        ? Number(d.ma20)
        : closes.length
          ? closes.reduce((a, b) => a + b, 0) / closes.length
          : currentPrice;
    const prevClose = closes.length >= 2 ? closes[closes.length - 2] : currentPrice;
    const peakPrice = Math.max(avgBuy, currentPrice, ...(closes.slice(-Math.max(1, daysElapsed + 1))));
    const returnPct = ((currentPrice / avgBuy) - 1) * 100;
    const peakReturnPct = ((peakPrice / avgBuy) - 1) * 100;
    const drawdownPct = peakPrice > 0 ? Math.min(0, ((currentPrice / peakPrice) - 1) * 100) : 0;
    const distHighPct = Number(d.dist_from_52w_high_pct ?? -20);
    const volRatio = Number(d.volume_ratio_20d ?? 1);
    const chg1d = Number(d.change_1d_pct ?? 0);
    const flow20Eok =
      known.source === "exit"
        ? Number(d.flow_20d_eok || 0)
        : Number(d.flow_20d?.foreign_eok || 0) + Number(d.flow_20d?.inst_eok || 0);
    let flow5Eok =
      known.source === "exit"
        ? Number(d.flow_5d_eok || 0)
        : known.source === "lookup"
          ? Number(d.smart_money_5d_eok || 0)
          : 0;
    if (known.source === "radar" && rawSeries.length >= 6) {
      flow5Eok =
        Number(rawSeries[rawSeries.length - 1].cum_smart_flow_eok || 0) -
        Number(rawSeries[rawSeries.length - 6].cum_smart_flow_eok || 0);
    }

    const stopLossHit = returnPct <= stopLossPct;
    const trailingStopHit = peakReturnPct >= 10.0 && drawdownPct <= effectiveTrailingPct;
    const belowMa20 =
      ma20 > 0 && (currentPrice <= ma20 * 0.98 || (currentPrice < ma20 && prevClose < ma20));
    const mcap = Number(d.market_cap_eok || 0);
    const flow5McapPct = mcap > 0 ? (flow5Eok / mcap) * 100 : 0;
    const flowReversal = flow5Eok < 0 && flow5McapPct <= -0.3;
    const climaxVolume = volRatio >= 3.0 && chg1d <= -2.0;
    const overhangAlert = known.source === "exit" ? Boolean(d.signals?.overhang_alert) : false;
    const zombieStagnant = daysElapsed >= 20 && returnPct < 3.0;
    const timeStopHit = daysElapsed >= 25 && returnPct < 3.0 && flow20Eok <= 0;
    const tp1Hit = returnPct >= tp1Pct;
    const tp2Hit = returnPct >= tp2Pct || (returnPct >= 20.0 && distHighPct >= -8.0);
    const overheatedMa20 = ma20 > 0 && ((currentPrice / ma20) - 1) * 100 >= 25.0;
    const netReturnPct = returnPct - ROUND_TRIP_COST_PCT;

    let estAtrPct = d.atr_20d_pct != null ? Number(d.atr_20d_pct) : null;
    if (estAtrPct === null && closes.length >= 2 && currentPrice > 0) {
      let sumAbsDiff = 0;
      for (let i = 1; i < closes.length; i += 1) {
        sumAbsDiff += Math.abs(closes[i] - closes[i - 1]);
      }
      estAtrPct = Number(((sumAbsDiff / (closes.length - 1) / currentPrice) * 100).toFixed(2));
    }
    let dynTrailPct = d.dynamic_trailing_stop_pct != null ? Number(d.dynamic_trailing_stop_pct) : null;
    if (dynTrailPct === null && estAtrPct !== null) {
      const baseDyn = -Math.min(11.0, Math.max(4.0, estAtrPct * 2.5));
      dynTrailPct = Number((regime === "BEAR" ? Math.min(-3.0, baseDyn + 2.0) : baseDyn).toFixed(2));
    }

    const signals = {
      stop_loss_hit: stopLossHit,
      trailing_stop_hit: trailingStopHit,
      below_ma20: belowMa20,
      flow_reversal: flowReversal,
      climax_volume: climaxVolume,
      overhang_alert: overhangAlert,
      zombie_stagnant: zombieStagnant,
      time_stop_hit: timeStopHit,
      take_profit_1_hit: tp1Hit,
      take_profit_2_hit: tp2Hit,
      overheated_ma20: overheatedMa20,
    };

    const alertLabels = [
      ["stop_loss_hit", "절대 손절선 이탈"],
      ["trailing_stop_hit", "트레일링 스탑 이탈"],
      ["below_ma20", "20일선 이탈"],
      ["flow_reversal", "수급 반전"],
      ["climax_volume", "거래량 폭증 음봉"],
      ["overhang_alert", "오버행 공시"],
      ["zombie_stagnant", "20일 좀비 횡보"],
      ["time_stop_hit", "시간 손절"],
    ];
    const activeAlerts = alertLabels.filter(([k]) => signals[k]).map(([, lbl]) => lbl);

    let status = "HOLD";
    let actionLabel = "🟢 보유 유지";
    if (activeAlerts.length > 0) {
      status = "EXIT_ALERT";
      actionLabel = `🔴 ${activeAlerts.slice(0, 2).join(" · ")} 경보`;
    } else if (overheatedMa20) {
      status = "TAKE_PROFIT";
      actionLabel = "🟡 단기 과열 분할 익절 (MA20 +25%↑)";
    } else if (tp2Hit) {
      status = "TAKE_PROFIT";
      actionLabel = "🟡 2차 분할 익절 (30% 권장)";
    } else if (tp1Hit) {
      status = "TAKE_PROFIT";
      actionLabel = "🟡 1차 분할 익절 구간 (30% 권장)";
    }

    let stopPrice = Math.round(avgBuy * (1 + stopLossPct / 100));
    if (peakReturnPct >= 12.0 || returnPct >= 12.0) {
      stopPrice = Math.max(stopPrice, Math.round(avgBuy * 1.01));
    }
    if (returnPct >= tp1Pct) {
      stopPrice = Math.max(stopPrice, avgBuy);
    }
    if (peakReturnPct >= 10.0) {
      stopPrice = Math.max(
        stopPrice,
        Math.round(peakPrice * (1 + effectiveTrailingPct / 100)),
        Math.round(ma20)
      );
    }
    stopPrice = Math.max(1, stopPrice);

    const reasons = [];
    if (activeAlerts.length > 0) {
      reasons.push(`경보 사유: ${activeAlerts.join(", ")} 조건이 충족되어 리스크 축소를 점검하세요.`);
    }
    if (overheatedMa20) {
      const gap = (((currentPrice / ma20) - 1) * 100).toFixed(1);
      reasons.push(`20일선 대비 +${gap}% 단기 과열 구간으로 분할 익절을 권장합니다.`);
    }
    if (peakReturnPct >= 12.0) {
      reasons.push(`최고 수익률 +${peakReturnPct.toFixed(1)}% 달성으로 본전 보호(+1%, ${formatInt(Math.round(avgBuy * 1.01))}원)가 자동 적용되었습니다.`);
    }
    if (regime === "BEAR") {
      reasons.push(`하락장(BEAR) 국면이 반영되어 트레일링 폭이 ${effectiveTrailingPct.toFixed(1)}%로 자동 축소되었습니다.`);
    }
    if (reasons.length === 0) {
      reasons.push(`현재 수익률 ${formatSignedPct(returnPct, 2)} (순 ${formatSignedPct(netReturnPct, 2)}), 20일선 ${formatInt(Math.round(ma20))}원, 자동 방어 손절가 ${formatInt(stopPrice)}원으로 정상 보유 구간입니다.`);
    }

    const exitSeries = rawSeries.map((pt, idx) => {
      const slice = rawSeries.slice(0, idx + 1).map((x) => Number(x.close));
      const localMa = slice.reduce((a, b) => a + b, 0) / slice.length;
      return {
        date: pt.date,
        close: Math.round(Number(pt.close)),
        ma20: known.source === "exit" && Number(pt.ma20) > 0 ? Number(pt.ma20) : Math.round(localMa),
      };
    });

    return {
      ticker: d.ticker,
      name: d.name,
      market: d.market || "KOSPI",
      sector: d.sector || "업종 미분류",
      avg_buy_price: avgBuy,
      buy_date: buyDate,
      shares: 0,
      holding_trading_days: daysElapsed,
      current_price: Math.round(currentPrice),
      change_1d_pct: chg1d,
      return_pct: Number(returnPct.toFixed(2)),
      net_return_pct: Number(netReturnPct.toFixed(2)),
      atr_20d_pct: estAtrPct,
      dynamic_trailing_stop_pct: dynTrailPct,
      peak_price_since_buy: Math.round(peakPrice),
      drawdown_from_peak_pct: Number(drawdownPct.toFixed(2)),
      dist_from_52w_high_pct: distHighPct,
      ma20: Number(ma20.toFixed(2)),
      volume_ratio_20d: volRatio,
      flow_5d_eok: Number(flow5Eok.toFixed(2)),
      flow_20d_eok: Number(flow20Eok.toFixed(2)),
      suggested_stop_price: stopPrice,
      status,
      action_label: actionLabel,
      signals,
      reasons: reasons.slice(0, 4),
      notes: holding.notes || `즉시 분석 (${holding.preset === "standard" ? "중대형주" : "옵션 C 스몰캡"} 프리셋 · 브라우저 저장)`,
      naver_url: d.naver_url || `https://stock.naver.com/domestic/stock/${d.ticker}/price`,
      price_series: exitSeries.length ? exitSeries : [{ date: buyDate.slice(5), close: Math.round(currentPrice), ma20: Math.round(ma20) }],
      _isCustom: true,
      _customId: holding.id,
    };
  }

  function renderExitMonitor(exitSnap) {
    populateExitDatalist();
    const customPositions = state.customExitHoldings.map(evaluateCustomHolding);
    const basePositions = exitSnap?.positions || [];
    const isLive = exitSnap?.meta?.data_mode === "live";
    const urgency = { EXIT_ALERT: 0, TAKE_PROFIT: 1, HOLD: 2 };
    const positions = [...customPositions, ...(isLive ? basePositions : customPositions.length ? [] : basePositions)].sort(
      (a, b) => (urgency[a.status] - urgency[b.status]) || (b.return_pct - a.return_pct)
    );

    const exitAlertCount = positions.filter((p) => p.status === "EXIT_ALERT").length;
    const takeProfitCount = positions.filter((p) => p.status === "TAKE_PROFIT").length;
    const holdCount = positions.filter((p) => p.status === "HOLD").length;
    const marketDate = exitSnap?.meta?.market_date || state.snapshot?.meta?.market_date || "-";

    if (exitAlertCount > 0) {
      els.exitTabBadge.textContent = String(exitAlertCount);
      els.exitTabBadge.hidden = false;
    } else {
      els.exitTabBadge.hidden = true;
    }

    if (customPositions.length > 0 && !isLive) {
      els.exitModeBar.innerHTML = `<span><strong>내 보유 종목 즉시 분석 모드</strong> (${escapeHtml(marketDate)} 스냅샷 기준 · ${customPositions.length}종목 저장됨) — 매일 자동 감시하려면 <code>watchlist.json 복사</code>로 저장소에 등록하세요.</span><span class="mono">Exit v3 · ATR/좀비</span>`;
    } else if (isLive) {
      els.exitModeBar.innerHTML = `<span><strong>LIVE 매도 레이더</strong> (${escapeHtml(marketDate)} 기준) — <code>data/watchlist.json</code> 보유 종목 자동 점검 결과입니다.</span><span class="mono">Sources: ${(exitSnap.meta.data_sources || []).join(" · ")}</span>`;
    } else {
      els.exitModeBar.innerHTML = `<span><strong>SAMPLE 미리보기</strong> — 아래 검색란에서 보유 종목을 입력하면 즉시 매도 시그널을 분석할 수 있습니다.</span><span class="mono">exit schema v${escapeHtml(exitSnap?.schema_version || "1.0.0")}</span>`;
    }

    const kpis = [
      { label: "전체 보유 종목", value: `${positions.length}개`, sub: `${marketDate} 종가 기준`, cls: "" },
      { label: "🔴 청산·방어 경보", value: `${exitAlertCount}개`, sub: "20일선·ATR·좀비·수급·오버행", cls: "is-up" },
      { label: "🟡 분할 익절 구간", value: `${takeProfitCount}개`, sub: "1·2차 익절 · MA20 +25% 과열", cls: "" },
      { label: "🟢 보유 유지", value: `${holdCount}개`, sub: "추세·수급 정상 유지", cls: "is-pass" },
    ];
    els.exitKpis.innerHTML = kpis
      .map(
        (k) => `
          <div class="kpi-card">
            <div class="kpi-label">${escapeHtml(k.label)}</div>
            <div class="kpi-value ${k.cls}">${escapeHtml(k.value)}</div>
            <div class="kpi-sub">${escapeHtml(k.sub)}</div>
          </div>
        `
      )
      .join("");

    if (!positions.length) {
      els.exitTbody.innerHTML = `<tr><td colspan="6" class="empty-state">위 검색란에서 보유 종목을 추가하거나 data/watchlist.json에 등록해 주세요.</td></tr>`;
      renderExitInspector(null);
      return;
    }

    const selectedKey = (p) => (p._isCustom ? `custom:${p._customId}` : p.ticker);
    if (!positions.some((p) => selectedKey(p) === state.selectedExitTicker || p.ticker === state.selectedExitTicker)) {
      state.selectedExitTicker = selectedKey(positions[0]);
    }

    const shortStatus = { EXIT_ALERT: "🔴 경보", TAKE_PROFIT: "🟡 익절", HOLD: "🟢 유지" };
    els.exitTbody.innerHTML = positions
      .map((p) => {
        const rowKey = selectedKey(p);
        const isSelected = rowKey === state.selectedExitTicker || p.ticker === state.selectedExitTicker;
        const retClass = p.return_pct > 0 ? "is-up" : p.return_pct < 0 ? "is-down" : "";
        const netRet =
          p.net_return_pct != null && Number.isFinite(Number(p.net_return_pct))
            ? Number(p.net_return_pct)
            : Number(p.return_pct || 0) - ROUND_TRIP_COST_PCT;
        const flow5Class = p.flow_5d_eok > 0 ? "is-up" : p.flow_5d_eok < 0 ? "is-down" : "";
        const removeBtn = p._isCustom
          ? `<button type="button" class="exit-remove-btn" data-remove-custom="${escapeHtml(p._customId)}" title="목록에서 제거">✕</button>`
          : "";
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-exit-ticker="${escapeHtml(rowKey)}">
            <td><span class="status-chip status-${escapeHtml(p.status)}">${shortStatus[p.status] || p.status}</span></td>
            <td>
              <div class="stock-title"><span>${escapeHtml(p.name)}</span>${removeBtn}</div>
              <div class="stock-sub">
                <span class="market-badge">${escapeHtml(p.market)}</span>
                <span class="mono">${escapeHtml(p.ticker)}</span>
                <span>· ${escapeHtml(p.sector)}</span>
              </div>
            </td>
            <td class="align-right">
              <div class="price-main">${formatInt(p.current_price)}원</div>
              <div class="flow-sub">매수 ${formatInt(p.avg_buy_price)}원</div>
            </td>
            <td class="align-right">
              <div class="price-main ${retClass}">${formatSignedPct(p.return_pct, 2)}</div>
              <div class="flow-sub">순 ${formatSignedPct(netRet, 2)} · 고점 ${formatSignedPct(p.drawdown_from_peak_pct, 1)}</div>
            </td>
            <td class="align-right">
              <div class="price-main ${flow5Class}">${formatEok(p.flow_5d_eok)}</div>
              <div class="flow-sub">20D ${formatEok(p.flow_20d_eok)}</div>
            </td>
            <td class="align-right">
              <div class="price-main">${formatInt(p.suggested_stop_price)}원</div>
              <div class="flow-sub">20일선 ${formatInt(Math.round(p.ma20))}</div>
            </td>
          </tr>
        `;
      })
      .join("");

    const selected =
      positions.find((p) => selectedKey(p) === state.selectedExitTicker || p.ticker === state.selectedExitTicker) ||
      positions[0];
    renderExitInspector(selected);
  }

  function renderPeakExitLab(peakSnap) {
    if (!els.peakLabBar) return;
    if (!peakSnap || !peakSnap.meta) {
      els.peakLabBar.innerHTML = `<span><strong>🎨 52주 고가 전후 검증 · 예술적 매도 백테스트 랩</strong> 데이터를 대기 중입니다.</span>`;
      return;
    }
    const meta = peakSnap.meta;
    const isLive = meta.data_mode === "live";
    const modeTxt = isLive ? "LIVE 52주 고가 분배 검증 · 예술적 매도 랩" : "SAMPLE 예술적 매도 백테스트 미리보기";
    els.peakLabBar.innerHTML = `<span><strong>${modeTxt}</strong> (${escapeHtml(meta.market_date || "-")}) — 52주 천장 하락군 <strong>${formatInt(meta.peaked_sample_count || 0)}</strong>종목 vs 추세 유지군 <strong>${formatInt(meta.continued_sample_count || 0)}</strong>종목 분석 · <strong>${formatInt(meta.backtest_trade_count || 0)}건</strong> 랠리 매도 백테스트 검증 완료</span><span class="mono">peak schema v${escapeHtml(peakSnap.schema_version || "1.0.0")}</span>`;

    // 1) 5-Strategy Backtest Comparison
    const strategies = peakSnap.strategy_backtests || [];
    if (els.peakStrategiesTbody) {
      els.peakStrategiesTbody.innerHTML = strategies.length
        ? strategies
            .map((s) => {
              const recBadge = s.is_recommended ? `<span class="rebound-badge is-confirmed" style="margin-left:6px;">★ 최적</span>` : "";
              const retCls = s.avg_net_return_pct >= 0 ? "is-up" : "is-down";
              return `
                <tr class="${s.is_recommended ? "is-recommended-row" : ""}">
                  <td style="font-weight:700;">${escapeHtml(s.label)}${recBadge}<div class="stock-sub mono">표본 ${s.trade_count}건</div></td>
                  <td class="align-right mono" style="font-weight:700;">${Number(s.win_rate_pct).toFixed(1)}%</td>
                  <td class="align-right mono ${retCls}" style="font-weight:700;">${formatSignedPct(s.avg_net_return_pct, 1)}</td>
                  <td class="align-right mono is-pass" style="font-weight:700;">${Number(s.avg_peak_capture_pct).toFixed(1)}%</td>
                  <td class="align-right mono is-up">${formatSignedPct(s.avoided_crash_pct, 1)}</td>
                  <td class="align-right mono"><div class="is-down">${Number(s.max_drawdown_pct).toFixed(1)}%</div><div class="flow-sub">${Number(s.avg_holding_days).toFixed(1)}일</div></td>
                  <td style="font-size:12.5px; color:var(--ink-secondary); max-width:260px;">${escapeHtml(s.verdict)}</td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="7" class="empty-state">매도 전략 백테스트 결과가 아직 없습니다.</td></tr>`;
    }

    // 2) Live Peak Risk Radar
    const radarItems = peakSnap.peak_radar_items || [];
    if (els.peakRadarCountPill) {
      els.peakRadarCountPill.textContent = `고점권 점검 ${radarItems.length}종목`;
    }
    const stageLabels = {
      EXIT_TOP_ALERT: "🔴 천장 경보",
      SPLIT_SELL_2: "🟠 2차 분할",
      SPLIT_SELL_1: "🟡 1차 익절",
      HOLD_TREND: "🟢 추세 유지",
    };
    if (els.peakRadarTbody) {
      els.peakRadarTbody.innerHTML = radarItems.length
        ? radarItems
            .map((item) => {
              const chgCls = item.change_1d_pct > 0 ? "is-up" : item.change_1d_pct < 0 ? "is-down" : "";
              const f5Cls = item.flow_5d_eok > 0 ? "is-up" : item.flow_5d_eok < 0 ? "is-down" : "";
              const sigChips = (item.triggered_signals || [])
                .slice(0, 3)
                .map((s) => `<span class="t0-sig-chip">${escapeHtml(s)}</span>`)
                .join("");
              return `
                <tr data-peak-ticker="${escapeHtml(item.ticker)}" data-peak-name="${escapeHtml(item.name)}" style="cursor:pointer;" title="클릭하면 🔍 종목 조회·진단으로 이동합니다">
                  <td class="rank-cell">${item.rank}</td>
                  <td><span class="tier-chip peak-stage-${escapeHtml(item.sell_stage)}">${stageLabels[item.sell_stage] || escapeHtml(item.sell_stage)}</span></td>
                  <td>
                    <div class="stock-title"><span>${escapeHtml(item.name)}</span></div>
                    <div class="stock-sub">
                      <span class="market-badge">${escapeHtml(item.market)}</span>
                      <span class="mono">${escapeHtml(item.ticker)}</span>
                      <span>· ${escapeHtml(item.sector)}</span>
                    </div>
                  </td>
                  <td class="mini-spark-cell">${buildMiniSparklineSvg(item.price_series)}</td>
                  <td class="align-right">
                    <div class="price-main">${formatInt(item.current_price)}원 <span class="${chgCls}" style="font-size:11.5px;">(${formatSignedPct(item.change_1d_pct, 1)})</span></div>
                    <div class="flow-sub mono">고점 ${formatSignedPct(item.dist_from_52w_high_pct, 1)}</div>
                  </td>
                  <td class="align-right mono" style="font-size:12px;">
                    <div class="${item.ma20_gap_pct >= 20 ? "is-up" : ""}">MA20 ${formatSignedPct(item.ma20_gap_pct, 1)}</div>
                    <div class="flow-sub ${f5Cls}">5D ${formatEok(item.flow_5d_eok)}</div>
                  </td>
                  <td style="max-width:260px;">
                    <div class="t0-sig-list">${sigChips}</div>
                    <div class="flow-sub" style="margin-top:3px;">${escapeHtml(item.recommended_action)}</div>
                  </td>
                  <td class="align-right">
                    <span class="score-pill">
                      <span class="score-val">${Number(item.peak_risk_score).toFixed(0)}</span>
                      <span class="mono" style="font-size:11px; color:var(--muted);">/100</span>
                    </span>
                  </td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="8" class="empty-state">현재 52주 고점권 점검 대상 종목이 없습니다.</td></tr>`;
    }

    // 3) Pre-Peak vs Post-Peak 8 Distribution Metrics
    const metrics = peakSnap.peak_metrics || [];
    if (els.peakMetricsTbody) {
      els.peakMetricsTbody.innerHTML = metrics.length
        ? metrics
            .map((m) => {
              const phaseLabel = m.phase === "pre_peak" ? "고점 직전 (-10D~0)" : "천장 직후 (0~+20D)";
              const chipCls = m.phase === "pre_peak" ? "phase-launch" : "phase-pre_t0";
              const sign = m.diff > 0 ? "+" : "";
              return `
                <tr>
                  <td><span class="phase-chip ${chipCls}">${phaseLabel}</span></td>
                  <td style="font-weight:700;">${escapeHtml(m.label)}</td>
                  <td class="align-right mono is-up" style="font-weight:700;">${Number(m.peaked_median).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td class="align-right mono" style="color:var(--muted);">${Number(m.continued_median).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td class="align-right mono" style="font-weight:700;">${sign}${Number(m.diff).toFixed(2)}${escapeHtml(m.unit)}</td>
                  <td style="font-size:12.5px; color:var(--ink-secondary); max-width:340px;">${escapeHtml(m.insight)}</td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="6" class="empty-state">고점 전후 분배 지표 데이터가 아직 없습니다.</td></tr>`;
    }

    // 4) Real 52w Peak Case Studies
    const cases = peakSnap.peak_cases || [];
    if (els.peakCasesTbody) {
      els.peakCasesTbody.innerHTML = cases.length
        ? cases
            .map((c) => {
              const d20 = c.days_to_ma20_break != null ? `${c.days_to_ma20_break}일차 이탈` : "유지";
              const dd20 = c.drawdown_20d_pct != null ? `${Number(c.drawdown_20d_pct).toFixed(1)}%` : "—";
              const dd60 = c.drawdown_60d_pct != null ? `${Number(c.drawdown_60d_pct).toFixed(1)}%` : "—";
              const cap = c.artistic_exit_capture_pct != null ? `${Number(c.artistic_exit_capture_pct).toFixed(1)}%` : "—";
              const sigs = (c.top_signals || [])
                .map((s) => `<span class="t0-sig-chip">${escapeHtml(s)}</span>`)
                .join("");
              return `
                <tr>
                  <td>
                    <div class="stock-title">
                      <a href="${escapeHtml(c.naver_url)}" target="_blank" rel="noopener noreferrer" style="color:inherit; text-decoration:none;">${escapeHtml(c.name)} ↗</a>
                    </div>
                    <div class="stock-sub">
                      <span class="market-badge">${escapeHtml(c.market)}</span>
                      <span class="mono">${escapeHtml(c.ticker)}</span>
                      <span>· ${escapeHtml(c.sector)}</span>
                    </div>
                  </td>
                  <td class="align-right mono">
                    <div>${escapeHtml(c.peak_date)}</div>
                    <div class="flow-sub">${formatInt(c.peak_price)}원</div>
                  </td>
                  <td class="align-right mono">
                    <div class="is-up">MA20 ${formatSignedPct(c.ma20_gap_at_peak_pct, 1)}</div>
                    <div class="flow-sub">${d20}</div>
                  </td>
                  <td class="align-right mono is-down">
                    <div>20D ${dd20}</div>
                    <div class="flow-sub">60D ${dd60}</div>
                  </td>
                  <td class="align-right mono is-pass" style="font-weight:700;">${cap}</td>
                  <td><div class="t0-sig-list">${sigs}</div></td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="6" class="empty-state">실제 52주 고점 하락 전환 사례를 수집 중입니다.</td></tr>`;
    }
  }

  function renderMLPanel(mlSnap) {
    if (!mlSnap) {
      els.mlStatusBar.innerHTML = `<span>ML 자가학습 스냅샷이 아직 없습니다. 매일 추천 기록이 누적되면 자동으로 활성화됩니다.</span>`;
      els.mlFeaturesTbody.innerHTML = `<tr><td colspan="3" class="empty-state">학습된 팩터 데이터가 없습니다.</td></tr>`;
      els.mlPredictionsPanel.innerHTML = `<div class="empty-state">예측 결과가 없습니다.</div>`;
      return;
    }

    const { meta, ledger_stats: ls, validation: val, feature_importances: feats, predictions } = mlSnap;
    const isActive = meta.model_status === "ACTIVE";
    const statusChip = isActive
      ? `<span class="status-chip status-HOLD">ACTIVE CHAMPION</span>`
      : `<span class="status-chip status-TAKE_PROFIT">SHADOW MODE</span>`;

    els.mlStatusBar.innerHTML = `
      <span>${statusChip} <strong>${escapeHtml(meta.model_version)}</strong> — ${escapeHtml(meta.promotion_reason)}</span>
      <span class="mono">${escapeHtml(meta.promotion_verdict)} · ${escapeHtml(meta.market_date)}</span>
    `;

    const live20 = ls.live_hit_rate_20d_pct !== null && ls.live_hit_rate_20d_pct !== undefined
      ? `${Number(ls.live_hit_rate_20d_pct).toFixed(1)}% (${formatSignedPct(ls.live_avg_return_20d_pct, 1)})`
      : "채점 대기 중";
    const live60 = ls.live_hit_rate_60d_pct !== null && ls.live_hit_rate_60d_pct !== undefined
      ? `${Number(ls.live_hit_rate_60d_pct).toFixed(1)}% (${formatSignedPct(ls.live_avg_return_60d_pct, 1)})`
      : "채점 대기 중";

    const kpis = [
      {
        label: "누적 추천 원장 (Ledger)",
        value: `${formatInt(ls.total_logged_picks)}건`,
        sub: `20일 채점 ${ls.evaluated_20d_count} · 60일 채점 ${ls.evaluated_60d_count}`,
        cls: "",
      },
      {
        label: "실전 누적 20D / 60D 승률",
        value: live60 !== "채점 대기 중" ? `${Number(ls.live_hit_rate_60d_pct).toFixed(1)}%` : (ls.live_hit_rate_20d_pct != null ? `${Number(ls.live_hit_rate_20d_pct).toFixed(1)}%` : "대기"),
        sub: `20D ${live20}`,
        cls: "is-pass",
      },
      {
        label: "OOS 승률 (ML vs 규칙)",
        value: `${Number(val.ml_oos_hit_rate_60d_pct).toFixed(1)}% vs ${Number(val.rule_oos_hit_rate_60d_pct).toFixed(1)}%`,
        sub: `학습 ${val.train_samples}건 · 미학습 검증 ${val.oos_samples}건`,
        cls: val.ml_oos_hit_rate_60d_pct >= val.rule_oos_hit_rate_60d_pct ? "is-pass" : "",
      },
      {
        label: "OOS 60D 평균 수익률",
        value: `${formatSignedPct(val.ml_oos_avg_return_60d_pct, 1)} vs ${formatSignedPct(val.rule_oos_avg_return_60d_pct, 1)}`,
        sub: "Champion 승격 가드레일 비교",
        cls: val.ml_oos_avg_return_60d_pct >= val.rule_oos_avg_return_60d_pct ? "is-up" : "is-down",
      },
    ];
    els.mlKpis.innerHTML = kpis
      .map(
        (k) => `
          <div class="kpi-card">
            <div class="kpi-label">${escapeHtml(k.label)}</div>
            <div class="kpi-value ${k.cls}" style="font-size:19px;">${escapeHtml(k.value)}</div>
            <div class="kpi-sub">${escapeHtml(k.sub)}</div>
          </div>
        `
      )
      .join("");

    if (els.mlFeaturesTitle && Array.isArray(feats) && feats.length > 0) {
      els.mlFeaturesTitle.textContent = `학습된 핵심 팩터 영향도 (${feats.length}피처 L2 로지스틱 · 앙상블)`;
    }
    const blendText =
      val.ensemble_blend_weight != null && Number(val.ensemble_blend_weight) > 0
        ? ` · 앙상블(스텀프 ${Math.round(Number(val.ensemble_blend_weight) * 100)}%)`
        : "";
    els.mlValidationSubtitle.textContent = `학습 ${val.train_samples}건 → 시간순 미학습(OOS) ${val.oos_samples}건 검증${blendText} · 원장 기간 ${ls.first_logged_date || "—"} ~ ${ls.latest_logged_date || "—"}`;
    if (els.mlAucPill) {
      if (val.oos_auc != null && Number.isFinite(Number(val.oos_auc))) {
        const aucVal = Number(val.oos_auc);
        els.mlAucPill.textContent = `OOS AUC: ${aucVal.toFixed(3)}`;
        els.mlAucPill.classList.toggle("is-strong", aucVal >= 0.62);
        els.mlAucPill.title = "ROC-AUC (0.5=무작위, 0.60+ 유의미한 변별력)";
        els.mlAucPill.hidden = false;
      } else {
        els.mlAucPill.hidden = true;
      }
    }
    els.mlBrierPill.textContent = `Brier: ${Number(val.brier_score).toFixed(3)} (≤0.25 권장)`;

    const maxAbs = Math.max(0.1, ...(feats || []).map((f) => Math.abs(Number(f.weight) || 0)));
    els.mlFeaturesTbody.innerHTML = (feats || []).length
      ? feats
          .map((f) => {
            const w = Number(f.weight) || 0;
            const pct = Math.min(100, (Math.abs(w) / maxAbs) * 100).toFixed(0);
            const isPos = w >= 0;
            return `
              <tr>
                <td>
                  <div style="font-weight:700;">${escapeHtml(f.label)}</div>
                  <div class="stock-sub mono">${escapeHtml(f.feature)}</div>
                </td>
                <td>
                  <div class="ml-weight-bar-bg">
                    <div class="${isPos ? "ml-weight-pos" : "ml-weight-neg"}" style="width:${pct}%"></div>
                  </div>
                </td>
                <td class="align-right mono ${isPos ? "is-up" : "is-down"}" style="font-weight:700;">
                  ${w >= 0 ? "+" : ""}${w.toFixed(2)}
                </td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="3" class="empty-state">표본 누적 후 학습된 팩터 가중치가 표시됩니다.</td></tr>`;

    const preds = predictions || [];
    els.mlPredictionsPanel.innerHTML = `
      <div class="section-block no-border" style="margin-top:0;">
        <div class="section-kicker">
          <span>후보별 AI 60일 상승 확률 예측</span>
          <span class="mono">${preds.length}개 종목</span>
        </div>
        ${
          preds.length
            ? preds
                .map(
                  (p) => `
                    <div class="ml-prob-box">
                      <div>
                        <div class="ml-prob-title">${escapeHtml(p.name)} <span class="mono" style="color:var(--muted); font-weight:500;">${escapeHtml(p.ticker)}</span></div>
                        <div class="ml-prob-drivers">${escapeHtml((p.top_drivers || []).join(" · "))}</div>
                      </div>
                      <div style="text-align:right;">
                        <div class="ml-prob-val">${Number(p.win_prob_60d_pct).toFixed(1)}%</div>
                        <div class="flow-sub mono">${escapeHtml(p.confidence || "")}</div>
                      </div>
                    </div>
                  `
                )
                .join("")
            : `<div class="empty-state">현재 예측 대상 후보가 없습니다.</div>`
        }
      </div>
    `;
    renderResearchJournal();
  }

  async function renderResearchJournal() {
    if (!els.researchJournalTbody) return;
    let rows = [];
    for (const url of ["./data/research_snapshot.json", "../data/research_snapshot.json"]) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (data && Array.isArray(data.entries)) {
            rows = data.entries.slice(0, 10);
            break;
          }
        }
      } catch (_) {}
    }
    els.researchJournalTbody.innerHTML = rows.length
      ? rows
          .map(
            (r) => `
              <tr>
                <td><strong>${escapeHtml(r.market_date || "-")}</strong> <span class="stock-sub mono">${escapeHtml(r.cycle_type || "")}</span></td>
                <td>${escapeHtml(r.market_regime || "-")}</td>
                <td>${escapeHtml(r.ml_model_version || "-")} <span class="stock-sub mono">${escapeHtml(r.ml_status || "")}</span></td>
                <td class="align-right mono">${r.ml_oos_auc != null ? Number(r.ml_oos_auc).toFixed(3) : "-"} / ${r.ml_brier != null ? Number(r.ml_brier).toFixed(3) : "-"}</td>
                <td class="align-right mono">${r.t0_alpha_60d_pct != null ? formatSignedPct(r.t0_alpha_60d_pct, 1) : "-"}</td>
                <td class="align-right mono">${r.peak_artistic_net_pct != null ? formatSignedPct(r.peak_artistic_net_pct, 1) : "-"}</td>
              </tr>
            `
          )
          .join("")
      : `<tr><td colspan="6" class="empty-state">첫 장 마감/주말 연구 사이클 완료 후 자동 연구 일지가 누적됩니다.</td></tr>`;
  }

  function pullbackTierInfo(tier) {
    const map = {
      A_DOUBLE_PASS: { label: "🔥 A 더블패스", cls: "tier-A_DOUBLE_PASS" },
      B_TREND_READY: { label: "🟢 B 추세준비", cls: "tier-B_TREND_READY" },
      C_WATCH: { label: "👀 C 관찰", cls: "tier-C_WATCH" },
    };
    return map[tier] || { label: tier || "-", cls: "tier-C_WATCH" };
  }

  function renderPullbackInspector(c) {
    if (!els.pullbackInspector) return;
    if (!c) {
      els.pullbackInspector.innerHTML = `<div class="empty-state">왼쪽 목록에서 52주 신고가 눌림목 종목을 선택해 주세요.</div>`;
      return;
    }
    const chgClass = c.change_1d_pct > 0 ? "is-up" : c.change_1d_pct < 0 ? "is-down" : "";
    const tier = pullbackTierInfo(c.pullback_tier);
    const sc = c.scores || { trend_pullback: 0, flow_dryup: 0, catalyst_rebound: 0 };
    const f20 = c.flow_20d || { foreign_eok: 0, inst_eok: 0, smart_money_mcap_pct: 0, twin_buy_days: 0 };
    const fund = c.fundamentals || {};
    const dryupText = c.vol_dryup_10_60_ratio != null ? `${Number(c.vol_dryup_10_60_ratio).toFixed(2)}x` : "—";
    const rsVal = c.relative_strength_20d_pct != null ? Number(c.relative_strength_20d_pct) : null;
    const rsText = rsVal !== null && Number.isFinite(rsVal) ? `${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p` : "—";
    const reasonsHtml = (c.evidence_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    const riskHtml = (c.risk_notes || []).length
      ? `<div class="risk-box"><strong>체크할 리스크</strong>${c.risk_notes.map((r) => `<div>• ${escapeHtml(r)}</div>`).join("")}</div>`
      : "";

    els.pullbackInspector.innerHTML = `
      <div class="inspector-head">
        <div>
          <div class="inspector-title-row">
            <h2 class="inspector-name">${escapeHtml(c.name)}</h2>
            <span class="tier-chip ${tier.cls}">${escapeHtml(tier.label)}</span>
            <span class="grade-badge grade-${escapeHtml(c.grade)}">${escapeHtml(c.grade)}</span>
            ${renderReboundBadge(c)}
          </div>
          <div class="inspector-meta">
            <span class="mono">${escapeHtml(c.ticker)}</span>
            <span>${escapeHtml(c.market)} · ${escapeHtml(c.sector)}</span>
            <span>시총 ${formatInt(c.market_cap_eok)}억</span>
          </div>
        </div>
        <a class="naver-link" href="${escapeHtml(c.naver_url)}" target="_blank" rel="noopener noreferrer">
          네이버 증권 ↗
        </a>
      </div>

      <div class="section-block no-border" style="margin-top: 14px;">
        <div class="section-kicker">
          <span>현재가 · 눌림목 핵심 지표</span>
          <span class="mono ${chgClass}" style="font-size:13.5px; font-weight:700;">${formatInt(c.current_price)}원 (${formatSignedPct(c.change_1d_pct, 2)})</span>
        </div>
        <div class="kv-grid">
          <div class="kv-cell"><span class="kv-label">52주 고점 대비</span><span class="kv-val is-down">${formatSignedPct(c.dist_from_52w_high_pct, 1)}</span></div>
          <div class="kv-cell"><span class="kv-label">20일선 / 60일선</span><span class="kv-val">${formatInt(Math.round(c.ma20 || 0))} / ${formatInt(Math.round(c.ma60 || 0))}</span></div>
          <div class="kv-cell"><span class="kv-label">거래량 응축 (10D/60D)</span><span class="kv-val">${dryupText}</span></div>
          <div class="kv-cell"><span class="kv-label">20D 지수 상대강도</span><span class="kv-val">${rsText}</span></div>
          <div class="kv-cell"><span class="kv-label">20D 외인 / 기관</span><span class="kv-val">${formatEok(f20.foreign_eok)} / ${formatEok(f20.inst_eok)}</span></div>
          <div class="kv-cell"><span class="kv-label">5D 합산 / 시총비</span><span class="kv-val">${formatEok(c.smart_money_5d_eok || 0)} (${formatSignedPct(f20.smart_money_mcap_pct, 2)})</span></div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>Track B 3영역 눌림목 배점</span>
          <span class="mono" style="font-weight:700;">총 ${Number(c.total_score).toFixed(1)} / 100</span>
        </div>
        <div class="score-bars">
          <div class="score-row">
            <span>추세 · 눌림 위치 (35)</span>
            <div class="score-track"><div class="score-fill" style="width:${Math.min(100, (sc.trend_pullback / 35) * 100).toFixed(0)}%"></div></div>
            <span class="mono align-right">${Number(sc.trend_pullback).toFixed(1)}</span>
          </div>
          <div class="score-row">
            <span>수급 · 거래량 응축 (35)</span>
            <div class="score-track"><div class="score-fill" style="width:${Math.min(100, (sc.flow_dryup / 35) * 100).toFixed(0)}%"></div></div>
            <span class="mono align-right">${Number(sc.flow_dryup).toFixed(1)}</span>
          </div>
          <div class="score-row">
            <span>실적 · 반등 확인 (30)</span>
            <div class="score-track"><div class="score-fill" style="width:${Math.min(100, (sc.catalyst_rebound / 30) * 100).toFixed(0)}%"></div></div>
            <span class="mono align-right">${Number(sc.catalyst_rebound).toFixed(1)}</span>
          </div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>종가 · 누적 외인+기관 수급</span>
          <span class="mono">거래량 ${Number(c.volume_ratio_20d || 0).toFixed(2)}x</span>
        </div>
        <div class="chart-box">
          ${buildDualChartSvg(c.price_series)}
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>재무 건전성</span></div>
        <div class="kv-grid">
          <div class="kv-cell"><span class="kv-label">PER / PBR</span><span class="kv-val">${fund.per ?? "—"} / ${fund.pbr ?? "—"}</span></div>
          <div class="kv-cell"><span class="kv-label">ROE / 영업이익률</span><span class="kv-val">${fund.roe_pct ?? "—"}% / ${fund.op_margin_pct ?? "—"}%</span></div>
          <div class="kv-cell"><span class="kv-label">부채비율</span><span class="kv-val">${fund.debt_ratio_pct ?? "—"}%</span></div>
        </div>
        <div style="margin-top:6px; font-size:12.5px; color: var(--pass); font-weight:600;">• ${escapeHtml(formatEarningsStatusLabel(c))}</div>
      </div>

      ${renderQuarterlyTrendSection(c.quarterly_trend)}

      ${renderDisclosuresSection(c.recent_disclosures, c.ticker, c.name)}

      <div class="section-block">
        <div class="section-kicker"><span>눌림목 포착 근거</span></div>
        <ul class="evidence-list">${reasonsHtml}</ul>
        ${riskHtml}
        ${renderInvestDisciplineBox()}
      </div>
    `;
  }

  function renderPullbackPanel() {
    if (!els.pullbackTbody) return;
    const snap = state.pullbackSnapshot;
    const all = snap?.candidates || [];
    if (els.pullbackTabCount) {
      if (all.length > 0) {
        els.pullbackTabCount.textContent = String(all.length);
        els.pullbackTabCount.hidden = false;
      } else {
        els.pullbackTabCount.hidden = true;
      }
    }

    if (els.pullbackStatusBar) {
      if (!snap) {
        els.pullbackStatusBar.innerHTML = `<span><strong>Track B 52주 신고가 눌림목</strong> 스냅샷을 대기 중입니다.</span>`;
      } else {
        const isLive = snap.meta?.data_mode === "live";
        const modeLabel = isLive ? "LIVE Track B" : "SAMPLE 미리보기";
        const regimeTxt = snap.meta?.market_regime ? ` · 국면 ${snap.meta.market_regime}` : "";
        els.pullbackStatusBar.innerHTML = `<span><strong>${modeLabel}</strong> (${escapeHtml(snap.meta?.market_date || "-")}${escapeHtml(regimeTxt)}) — -20%~-5% 건전 눌림 + 60일선 지지 + 수급 · <strong>급락 음봉(-4%↓) 제외 · 업종당 최대 2종목</strong></span><span class="mono">조건 통과 ${formatInt(snap.meta?.pullback_qualified_count || all.length)} → Top ${all.length}</span>`;
      }
    }

    if (els.pullbackSectorBar) {
      if (!all.length) {
        els.pullbackSectorBar.hidden = true;
      } else {
        const counts = new Map();
        all.forEach((c) => {
          const sec = c.sector || "업종 미분류";
          counts.set(sec, (counts.get(sec) || 0) + 1);
        });
        const entries = [...counts.entries()].sort((a, b) => b[1] - a[1]);
        const curQ = state.pullbackQuery.trim();
        els.pullbackSectorBar.hidden = false;
        els.pullbackSectorBar.innerHTML = [
          `<button type="button" class="sector-chip ${curQ === "" ? "is-active" : ""}" data-pb-sector="">전체 업종 (${all.length})</button>`,
          ...entries.map(
            ([sector, count]) =>
              `<button type="button" class="sector-chip ${curQ === sector ? "is-active" : ""}" data-pb-sector="${escapeHtml(sector)}">${escapeHtml(sector)} ${count}</button>`
          ),
        ].join("");
      }
    }

    const filtered = all.filter((c) => {
      if (state.pullbackTierFilter !== "ALL" && c.pullback_tier !== state.pullbackTierFilter) return false;
      if (state.pullbackReboundOnly && c.rebound_confirmed !== true) return false;
      if (state.pullbackQuery.trim()) {
        if (!matchesQuery([c.name, c.ticker, c.sector], state.pullbackQuery)) return false;
      }
      return true;
    });

    if (els.pullbackResultCounter) {
      els.pullbackResultCounter.textContent = `${filtered.length}개 종목`;
    }

    if (!filtered.length) {
      els.pullbackTbody.innerHTML = `<tr><td colspan="8" class="empty-state">조건에 해당하는 52주 신고가 눌림목 후보가 없습니다.</td></tr>`;
      renderPullbackInspector(null);
      return;
    }

    if (!filtered.some((c) => c.ticker === state.selectedPullbackTicker)) {
      state.selectedPullbackTicker = filtered[0].ticker;
    }

    els.pullbackTbody.innerHTML = filtered
      .map((c) => {
        const isSelected = c.ticker === state.selectedPullbackTicker;
        const tier = pullbackTierInfo(c.pullback_tier);
        const chgClass = c.change_1d_pct > 0 ? "is-up" : c.change_1d_pct < 0 ? "is-down" : "";
        const chaseBadge =
          Number(c.change_1d_pct || 0) >= 8.0
            ? `<span class="rebound-badge is-waiting" title="당일 +8% 이상 단기 급등 추격 주의">⚠️ 추격주의</span>`
            : "";
        const rsVal = c.relative_strength_20d_pct != null ? Number(c.relative_strength_20d_pct) : null;
        const rsHtml =
          rsVal !== null && Number.isFinite(rsVal)
            ? `<div class="rs-inline ${rsVal >= 0 ? "is-pos" : "is-neg"}">RS ${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p</div>`
            : "";
        const ma20Gap = c.ma20 > 0 ? ((c.current_price / c.ma20) - 1) * 100 : 0;
        const dryTxt = c.vol_dryup_10_60_ratio != null ? `응축 ${Number(c.vol_dryup_10_60_ratio).toFixed(2)}x` : `쌍끌이 ${c.flow_20d?.twin_buy_days || 0}일`;
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-pullback-ticker="${escapeHtml(c.ticker)}">
            <td class="rank-cell">${c.rank}</td>
            <td><span class="tier-chip ${tier.cls}">${escapeHtml(tier.label)}</span></td>
            <td>
              <div class="stock-title"><span>${escapeHtml(c.name)}</span>${renderReboundBadge(c)}${chaseBadge}</div>
              <div class="stock-sub">
                <span class="market-badge">${escapeHtml(c.market)}</span>
                <span class="mono">${escapeHtml(c.ticker)}</span>
                <span>· ${escapeHtml(c.sector)}</span>
              </div>
            </td>
            <td class="mini-spark-cell">${buildMiniSparklineSvg(c.price_series, c.ma20)}</td>
            <td class="align-right">
              <div class="price-main">${formatInt(c.current_price)}원</div>
              <div class="price-chg ${chgClass}">${formatSignedPct(c.change_1d_pct, 2)}</div>
              ${rsHtml}
            </td>
            <td class="align-right mono" style="font-size:12px;">
              <div class="is-down">고 ${Number(c.dist_from_52w_high_pct).toFixed(1)}%</div>
              <div style="color:${ma20Gap >= 0 ? "var(--pass)" : "var(--muted)"};">20선 ${formatSignedPct(ma20Gap, 1)}</div>
            </td>
            <td class="align-right">
              <div class="flow-main">${formatSignedPct(c.flow_20d?.smart_money_mcap_pct || 0, 2)}</div>
              <div class="flow-sub">${escapeHtml(dryTxt)}</div>
            </td>
            <td class="align-right">
              <span class="score-pill">
                <span class="score-val">${Number(c.total_score).toFixed(1)}</span>
                <span class="grade-badge grade-${escapeHtml(c.grade)}">${escapeHtml(c.grade)}</span>
              </span>
            </td>
          </tr>
        `;
      })
      .join("");

    const selected = filtered.find((c) => c.ticker === state.selectedPullbackTicker) || filtered[0];
    renderPullbackInspector(selected);
  }

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        state.activeTab = target;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("is-active", panel.id === `panel-${target}`);
        });
        const captions = {
          radar: "종목을 클릭하면 오른쪽에서 바닥 수급 차트와 선정 근거를 확인할 수 있습니다.",
          pullback: "Track B — 52주 신고가 돌파 후 -20% ~ -5% 건전한 눌림목 + 60일선 지지 + 외인·기관 수급 주도주를 선별합니다.",
          lookup: "오늘 Top 20에 없는 궁금한 종목도 이름·코드로 검색해 4단계 점수·지뢰 여부·미선정 사유를 즉시 진단할 수 있습니다.",
          exit: "보유 종목의 🟢 유지 / 🟡 분할 익절 / 🔴 20일선·ATR·좀비·수급·오버행 경보를 매일 장 마감 후 자동 점검합니다.",
          retro: "52주 신고가 성공군과 저가 정체 대조군의 바닥 구간 차이를 비교한 변별력 지표입니다.",
          ml: "매일 추천 원장(picks_ledger.jsonl)을 누적·자동 채점해 16피처 L2 로지스틱·스텀프 앙상블 모델을 워크포워드 가드레일로 검증합니다.",
          strategy: "docs/SPEC.md에 정의된 4단계 필터 및 100점 배점 기준입니다.",
        };
        els.tabCaption.textContent = captions[target] || "";
      });
    });

    els.candidatesTbody.addEventListener("click", (e) => {
      const row = e.target.closest("tr[data-ticker]");
      if (!row) return;
      state.selectedTicker = row.dataset.ticker;
      renderCandidatesTable();
    });

    if (els.pullbackTbody) {
      els.pullbackTbody.addEventListener("click", (e) => {
        const row = e.target.closest("tr[data-pullback-ticker]");
        if (!row) return;
        state.selectedPullbackTicker = row.dataset.pullbackTicker;
        renderPullbackPanel();
      });
    }

    if (els.pullbackSectorBar) {
      els.pullbackSectorBar.addEventListener("click", (e) => {
        const chip = e.target.closest("button[data-pb-sector]");
        if (!chip) return;
        const sec = chip.dataset.pbSector || "";
        state.pullbackQuery = sec;
        if (els.pullbackSearchInput) els.pullbackSearchInput.value = sec;
        renderPullbackPanel();
      });
    }

    if (els.t0MatchedTbody) {
      els.t0MatchedTbody.addEventListener("click", (e) => {
        const row = e.target.closest("tr[data-t0-ticker]");
        if (!row) return;
        openStockInLookup(row.dataset.t0Ticker, row.dataset.t0Name || row.dataset.t0Ticker);
      });
    }

    if (els.peakRadarTbody) {
      els.peakRadarTbody.addEventListener("click", (e) => {
        const row = e.target.closest("tr[data-peak-ticker]");
        if (!row) return;
        openStockInLookup(row.dataset.peakTicker, row.dataset.peakName || row.dataset.peakTicker);
      });
    }

    if (els.pullbackSearchInput) {
      els.pullbackSearchInput.addEventListener("input", (e) => {
        state.pullbackQuery = e.target.value;
        renderPullbackPanel();
      });
    }

    if (els.pullbackTierFilter) {
      els.pullbackTierFilter.addEventListener("change", (e) => {
        state.pullbackTierFilter = e.target.value;
        renderPullbackPanel();
      });
    }

    if (els.pullbackReboundOnlyToggle) {
      els.pullbackReboundOnlyToggle.addEventListener("change", (e) => {
        state.pullbackReboundOnly = e.target.checked;
        renderPullbackPanel();
      });
    }

    els.exitTbody.addEventListener("click", (e) => {
      const removeBtn = e.target.closest("button[data-remove-custom]");
      if (removeBtn) {
        const targetId = removeBtn.dataset.removeCustom;
        state.customExitHoldings = state.customExitHoldings.filter((h) => h.id !== targetId);
        saveCustomExitHoldings(state.customExitHoldings);
        renderExitMonitor(state.exitSnapshot);
        return;
      }
      const row = e.target.closest("tr[data-exit-ticker]");
      if (!row) return;
      state.selectedExitTicker = row.dataset.exitTicker;
      renderExitMonitor(state.exitSnapshot);
    });

    if (els.exitQueryInput) {
      els.exitQueryInput.addEventListener("change", () => {
        const known = findKnownStockByQuery(els.exitQueryInput.value);
        if (known && els.exitBuyPriceInput && !els.exitBuyPriceInput.value) {
          els.exitBuyPriceInput.value = String(Math.round(Number(known.data.current_price) || 0));
        }
      });
    }

    if (els.exitAnalyzerForm) {
      els.exitAnalyzerForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const rawQuery = (els.exitQueryInput?.value || "").trim();
        const avgBuyPrice = Math.round(Number(els.exitBuyPriceInput?.value || 0));
        const buyDate = els.exitBuyDateInput?.value || state.snapshot?.meta?.market_date || new Date().toISOString().slice(0, 10);
        const presetKey = els.exitPresetSelect?.value || "smallcap";
        if (!rawQuery || !Number.isFinite(avgBuyPrice) || avgBuyPrice <= 0) return;

        const known = findKnownStockByQuery(rawQuery);
        const codeMatch = rawQuery.match(/\b(\d{6})\b/);
        const ticker = known ? known.data.ticker : (codeMatch ? codeMatch[1] : "");
        const name = known ? known.data.name : rawQuery.replace(/\(\d{6}\)/, "").trim();
        const preset = EXIT_PRESETS[presetKey] || EXIT_PRESETS.smallcap;
        const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
        const newHolding = {
          id,
          ticker,
          name: name || ticker,
          avg_buy_price: avgBuyPrice,
          buy_date: buyDate,
          preset: presetKey,
          ...preset,
        };
        state.customExitHoldings = [newHolding, ...state.customExitHoldings];
        saveCustomExitHoldings(state.customExitHoldings);
        state.selectedExitTicker = `custom:${id}`;
        renderExitMonitor(state.exitSnapshot);

        if (els.exitAnalyzerFeedback) {
          els.exitAnalyzerFeedback.hidden = false;
          els.exitAnalyzerFeedback.textContent = known
            ? `✅ ${name} (${ticker}) 매수가 ${formatInt(avgBuyPrice)}원 기준 Exit v2 매도 시그널 분석이 완료되었습니다.`
            : `ℹ️ ${name || ticker} 종목은 오늘 Top 20 바깥 종목이라 목록에 임시 등록했습니다. 상단 'watchlist.json 복사' 또는 '전 종목 정밀 분석 ↗'으로 실시간 시세·공시를 조회하세요.`;
        }
        els.exitQueryInput.value = "";
        els.exitBuyPriceInput.value = "";
      });
    }

    if (els.exitCopyWatchlistBtn) {
      els.exitCopyWatchlistBtn.addEventListener("click", async () => {
        const items = state.customExitHoldings
          .filter((h) => /^\d{6}$/.test(String(h.ticker || "")))
          .map((h) => ({
            ticker: h.ticker,
            name: h.name || "",
            avg_buy_price: h.avg_buy_price,
            buy_date: h.buy_date,
            shares: 0,
            stop_loss_pct: h.stop_loss_pct,
            take_profit_1_pct: h.take_profit_1_pct,
            take_profit_2_pct: h.take_profit_2_pct,
            trailing_stop_pct: h.trailing_stop_pct,
            notes: `${h.preset === "standard" ? "중대형주" : "옵션 C 스몰캡"} 프리셋`,
          }));
        const payload = JSON.stringify({ schema_version: "1.0.0", positions: items }, null, 2);
        try {
          await navigator.clipboard.writeText(payload);
          if (els.exitAnalyzerFeedback) {
            els.exitAnalyzerFeedback.hidden = false;
            els.exitAnalyzerFeedback.textContent =
              items.length > 0
                ? `📋 ${items.length}개 보유 종목의 data/watchlist.json을 클립보드에 복사했습니다. GitHub 저장소 data/watchlist.json에 붙여넣으면 매일 16:30 KST 자동 감시됩니다.`
                : "ℹ️ 먼저 6자리 종목코드가 포함된 보유 종목을 1개 이상 추가한 뒤 복사해 주세요.";
          }
        } catch (_) {
          if (els.exitAnalyzerFeedback) {
            els.exitAnalyzerFeedback.hidden = false;
            els.exitAnalyzerFeedback.textContent = `클립보드 복사가 제한되었습니다. 아래 JSON을 data/watchlist.json에 저장하세요: ${payload}`;
          }
        }
      });
    }

    els.searchInput.addEventListener("input", (e) => {
      state.search = e.target.value;
      renderCandidatesTable();
    });

    els.marketFilter.addEventListener("change", (e) => {
      state.market = e.target.value;
      renderCandidatesTable();
    });

    els.gradeFilter.addEventListener("change", (e) => {
      state.grade = e.target.value;
      renderCandidatesTable();
    });

    if (els.reboundOnlyToggle) {
      els.reboundOnlyToggle.addEventListener("change", (e) => {
        state.reboundOnly = e.target.checked;
        renderCandidatesTable();
      });
    }

    els.twinOnlyToggle.addEventListener("change", (e) => {
      state.twinOnly = e.target.checked;
      renderCandidatesTable();
    });

    els.sortSelect.addEventListener("change", (e) => {
      state.sortBy = e.target.value;
      renderCandidatesTable();
    });

    if (els.sectorDiversityBar) {
      els.sectorDiversityBar.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-sector-chip]");
        if (!btn) return;
        const sector = btn.dataset.sectorChip || "";
        state.search = state.search.trim() === sector ? "" : sector;
        els.searchInput.value = state.search;
        renderCandidatesTable();
      });
    }

    if (els.radarLookupBridge) {
      els.radarLookupBridge.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-bridge-ticker]");
        if (!btn) return;
        openStockInLookup(btn.dataset.bridgeTicker, btn.dataset.bridgeName || state.search.trim());
      });
    }

    if (els.searchInput) {
      els.searchInput.addEventListener("keydown", (e) => {
        if (e.key !== "Enter") return;
        if (getFilteredCandidates().length === 0 && els.radarLookupBridge) {
          const firstChip = els.radarLookupBridge.querySelector("button[data-bridge-ticker]");
          if (firstChip) {
            e.preventDefault();
            openStockInLookup(firstChip.dataset.bridgeTicker, firstChip.dataset.bridgeName || state.search.trim());
          }
        }
      });
    }

    if (els.lookupQueryInput) {
      els.lookupQueryInput.addEventListener("input", (e) => {
        state.lookupQuery = e.target.value;
        renderLookupPanel();
      });
    }

    if (els.lookupStatusFilter) {
      els.lookupStatusFilter.addEventListener("change", (e) => {
        state.lookupStatusFilter = e.target.value;
        renderLookupPanel();
      });
    }

    if (els.lookupSortSelect) {
      els.lookupSortSelect.addEventListener("change", (e) => {
        state.lookupSort = e.target.value;
        renderLookupPanel();
      });
    }

    if (els.lookupReboundOnlyToggle) {
      els.lookupReboundOnlyToggle.addEventListener("change", (e) => {
        state.lookupReboundOnly = e.target.checked;
        renderLookupPanel();
      });
    }

    if (els.lookupTbody) {
      els.lookupTbody.addEventListener("click", (e) => {
        const row = e.target.closest("tr[data-lookup-ticker]");
        if (!row) return;
        state.selectedLookupTicker = row.dataset.lookupTicker;
        renderLookupPanel();
      });
    }

    if (els.lookupInspector) {
      els.lookupInspector.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-send-exit-ticker]");
        if (!btn) return;
        const ticker = btn.dataset.sendExitTicker;
        const name = btn.dataset.sendExitName || "";
        const price = btn.dataset.sendExitPrice || "";
        const mcap = Number(btn.dataset.sendExitMcap || 0);
        const exitTabBtn = document.getElementById("tab-btn-exit");
        if (exitTabBtn) exitTabBtn.click();
        if (els.exitQueryInput) els.exitQueryInput.value = `${name} (${ticker})`;
        if (els.exitBuyPriceInput && price) els.exitBuyPriceInput.value = price;
        if (els.exitPresetSelect) {
          els.exitPresetSelect.value = mcap >= 3000 ? "standard" : "smallcap";
        }
        if (els.exitQueryInput) els.exitQueryInput.focus();
      });
    }
  }

  function buildLookupSparklineSvg(closes, ma20) {
    if (!Array.isArray(closes) || closes.length < 2) {
      return `<div class="empty-state">최근 20일 종가 데이터가 부족합니다.</div>`;
    }
    const w = 420;
    const h = 118;
    const padL = 10;
    const padR = 10;
    const padT = 12;
    const padB = 18;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const nums = closes.map(Number).filter((v) => v > 0);
    const all = ma20 > 0 ? [...nums, Number(ma20)] : nums;
    const minP = Math.min(...all) * 0.985;
    const maxP = Math.max(...all) * 1.015;
    const xOf = (i) => padL + (i / Math.max(nums.length - 1, 1)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minP) / Math.max(maxP - minP, 1)) * plotH;
    const path = nums.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const maLine =
      ma20 > 0
        ? `<line x1="${padL}" y1="${yOf(ma20).toFixed(1)}" x2="${w - padR}" y2="${yOf(ma20).toFixed(1)}" stroke="#1b5ca8" stroke-dasharray="4 3" stroke-width="1.4" />`
        : "";
    return `
      <svg class="chart-svg" style="height:118px;" viewBox="0 0 ${w} ${h}" role="img" aria-label="최근 20거래일 종가 추이 및 20일 이동평균선">
        ${maLine}
        <path d="${path}" fill="none" stroke="#141923" stroke-width="2.1" stroke-linejoin="round" />
        <circle cx="${xOf(nums.length - 1).toFixed(1)}" cy="${yOf(nums[nums.length - 1]).toFixed(1)}" r="3.5" fill="#141923" />
        <text x="${padL}" y="${h - 4}" font-size="10" fill="#626c7a" font-family="IBM Plex Mono, monospace">20일 전</text>
        <text x="${w - padR}" y="${h - 4}" text-anchor="end" font-size="10" fill="#626c7a" font-family="IBM Plex Mono, monospace">최근 종가</text>
      </svg>
    `;
  }

  function lookupStatusBadge(status) {
    const map = {
      TOP_CANDIDATE: { label: "✅ Top 20", cls: "status-HOLD", box: "is-top" },
      STAGE1_FAILED: { label: "🔴 1단계미달", cls: "status-EXIT_ALERT", box: "is-fail" },
      CUTOFF_LOW_HIGH: { label: "🟡 바닥권외", cls: "status-TAKE_PROFIT", box: "is-warn" },
      CUTOFF_RS: { label: "🟡 급락소외", cls: "status-TAKE_PROFIT", box: "is-warn" },
      CUTOFF_FLOW: { label: "🟡 수급미달", cls: "status-TAKE_PROFIT", box: "is-warn" },
      CUTOFF_SCORE: { label: "🟡 점수미달", cls: "status-TAKE_PROFIT", box: "is-warn" },
      SECTOR_CAPPED: { label: "🟡 업종캡", cls: "status-TAKE_PROFIT", box: "is-warn" },
      RANK_OUTSIDE_TOP20: { label: "🟡 20위밖", cls: "status-TAKE_PROFIT", box: "is-warn" },
    };
    return map[status] || { label: status || "-", cls: "status-TAKE_PROFIT", box: "is-warn" };
  }

  function renderLookupInspector(s) {
    if (!els.lookupInspector) return;
    if (!s) {
      els.lookupInspector.innerHTML = `<div class="empty-state">왼쪽 검색 결과에서 종목을 선택하면 4단계 종합 진단 카드가 표시됩니다.</div>`;
      return;
    }
    const badge = lookupStatusBadge(s.selection_status);
    const chgClass = s.change_1d_pct > 0 ? "is-up" : s.change_1d_pct < 0 ? "is-down" : "";
    const rsVal = s.relative_strength_20d_pct != null ? Number(s.relative_strength_20d_pct) : null;
    const s2 = Number(s.scores?.stage2_price || 0);
    const s3 = Number(s.scores?.stage3_flow || 0);
    const s4 = Number(s.scores?.stage4_catalyst || 0);
    const f = s.fundamentals || {};
    const hasChart = Array.isArray(s.recent_closes) && s.recent_closes.length >= 2;
    const hasDeepFlow =
      Boolean(s.stage1_passed) ||
      Number(s.total_score || 0) > 0 ||
      Number(s.flow_20d?.foreign_eok || 0) !== 0 ||
      Number(s.flow_20d?.inst_eok || 0) !== 0 ||
      f.pbr != null ||
      f.roe_pct != null;
    const isRefScore = !s.stage1_passed && hasDeepFlow;
    const reasonsHtml = (s.evidence_reasons || []).length
      ? (s.evidence_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("")
      : hasDeepFlow
        ? `<li>충족된 가점 근거가 적습니다.</li>`
        : `<li>경량 등록 항목으로 세부 근거는 '실시간 1종목 정밀 조회'에서 확인할 수 있습니다.</li>`;
    const riskList = [...(s.stage1_failed_reasons || []), ...(s.risk_notes || [])];
    const uniqueRisks = [...new Set(riskList)];
    const risksHtml = uniqueRisks.length
      ? `<div class="risk-box"><strong>주의 · 탈락 리스크</strong>${uniqueRisks.map((r) => `<div>• ${escapeHtml(r)}</div>`).join("")}</div>`
      : "";

    els.lookupInspector.innerHTML = `
      <div class="inspector-head">
        <div>
          <div class="inspector-title-row">
            <h2 class="inspector-name">${escapeHtml(s.name)}</h2>
            <span class="status-chip ${badge.cls}">${escapeHtml(badge.label)}</span>
            ${renderReboundBadge(s)}
          </div>
          <div class="inspector-meta">
            <span class="mono">${escapeHtml(s.ticker)}</span>
            <span>${escapeHtml(s.market)} · ${escapeHtml(s.sector)}</span>
            <span>시총 ${formatInt(s.market_cap_eok)}억</span>
          </div>
          ${
            Array.isArray(s.rebound_signals) && s.rebound_signals.length
              ? `<div class="rebound-signal-chips">${s.rebound_signals.map((sig) => `<span class="rebound-signal-chip">✓ ${escapeHtml(sig)}</span>`).join("")}</div>`
              : ""
          }
        </div>
        <a class="naver-link" href="${escapeHtml(s.naver_url)}" target="_blank" rel="noopener noreferrer">
          네이버 증권 ↗
        </a>
      </div>

      <div class="lookup-verdict ${badge.box}">
        <strong>진단 판정${s.rank ? ` (오늘 Top ${s.rank}위)` : ""}</strong><br />
        ${escapeHtml(s.selection_summary || "")}
      </div>

      <button
        type="button"
        class="btn-primary lookup-send-exit-btn"
        data-send-exit-ticker="${escapeHtml(s.ticker)}"
        data-send-exit-name="${escapeHtml(s.name)}"
        data-send-exit-price="${Math.round(Number(s.current_price) || 0)}"
        data-send-exit-mcap="${Math.round(Number(s.market_cap_eok) || 0)}"
      >
        📌 이 종목 보유 중 → 매도 시그널(Exit) 즉시 분석으로 보내기
      </button>
      ${
        !hasDeepFlow
          ? `<a class="btn-secondary lookup-live-inspect-btn" href="https://github.com/gjhVV/ai-duo/actions/workflows/stock-inspect.yml" target="_blank" rel="noopener noreferrer">🔍 이 종목 실시간 1종목 정밀 조회 (수급·재무·공시) ↗</a>`
          : ""
      }

      <div class="section-block" style="margin-top: 14px;">
        <div class="section-kicker">
          <span>4단계 점수 분해${isRefScore ? `<span class="ref-score-tag">참고 점수 · 1단계 탈락</span>` : !hasDeepFlow ? `<span class="ref-score-tag">경량 등록 · 미수집</span>` : ""}</span>
          <span class="mono" style="font-weight:700;">${hasDeepFlow ? `${Number(s.total_score || 0).toFixed(1)}점 (${escapeHtml(s.grade || "B")})` : "미수집"}</span>
        </div>
        <div class="score-bars">
          <div class="score-bar-row">
            <span>2단계 바닥·추세</span>
            <div class="score-bar-track"><div class="score-bar-fill${isRefScore ? " is-ref" : ""}" style="width:${Math.min(100, (s2 / 30) * 100).toFixed(0)}%"></div></div>
            <span class="score-bar-num">${hasDeepFlow ? `${s2.toFixed(1)} / 30` : "-"}</span>
          </div>
          <div class="score-bar-row">
            <span>3단계 외인·기관 수급</span>
            <div class="score-bar-track"><div class="score-bar-fill is-flow${isRefScore ? " is-ref" : ""}" style="width:${Math.min(100, (s3 / 35) * 100).toFixed(0)}%"></div></div>
            <span class="score-bar-num">${hasDeepFlow ? `${s3.toFixed(1)} / 35` : "-"}</span>
          </div>
          <div class="score-bar-row">
            <span>4단계 업종·실적·밸류</span>
            <div class="score-bar-track"><div class="score-bar-fill is-catalyst${isRefScore ? " is-ref" : ""}" style="width:${Math.min(100, (s4 / 35) * 100).toFixed(0)}%"></div></div>
            <span class="score-bar-num">${hasDeepFlow ? `${s4.toFixed(1)} / 35` : "-"}</span>
          </div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker">
          <span>핵심 지표</span>
          <span class="mono ${chgClass}">${formatInt(s.current_price)}원 (${formatSignedPct(s.change_1d_pct, 2)})</span>
        </div>
        <div class="kv-grid">
          <div class="kv-cell"><span class="kv-label">20D 지수대비 RS</span><span class="kv-val">${rsVal !== null ? `${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">52주 저 / 고점</span><span class="kv-val">${hasChart ? `+${Number(s.dist_from_52w_low_pct || 0).toFixed(1)}% / ${Number(s.dist_from_52w_high_pct || 0).toFixed(1)}%` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">20D 외인 / 기관</span><span class="kv-val">${hasDeepFlow ? `<span class="${Number(s.flow_20d?.foreign_eok || 0) > 0 ? "is-up" : Number(s.flow_20d?.foreign_eok || 0) < 0 ? "is-down" : ""}">${Number(s.flow_20d?.foreign_eok || 0) >= 0 ? "+" : ""}${Number(s.flow_20d?.foreign_eok || 0).toFixed(1)}억</span> / <span class="${Number(s.flow_20d?.inst_eok || 0) > 0 ? "is-up" : Number(s.flow_20d?.inst_eok || 0) < 0 ? "is-down" : ""}">${Number(s.flow_20d?.inst_eok || 0) >= 0 ? "+" : ""}${Number(s.flow_20d?.inst_eok || 0).toFixed(1)}억</span>` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">5D 합산 / 20D 시총비</span><span class="kv-val">${hasDeepFlow ? `<span class="${Number(s.smart_money_5d_eok || 0) > 0 ? "is-up" : Number(s.smart_money_5d_eok || 0) < 0 ? "is-down" : ""}">${Number(s.smart_money_5d_eok || 0) >= 0 ? "+" : ""}${Number(s.smart_money_5d_eok || 0).toFixed(1)}억</span> / ${formatSignedPct(s.flow_20d?.smart_money_mcap_pct || 0, 2)}` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">20D 거래대금 / 거래량</span><span class="kv-val">${hasChart ? `${Number(s.avg_value_20d_eok || 0).toFixed(1)}억 / ${Number(s.volume_ratio_20d || 0).toFixed(2)}x` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">업종 키맞추기</span><span class="kv-val">${hasDeepFlow ? `-${Number(s.sector_context?.catchup_gap_pct || 0).toFixed(1)}%p (${escapeHtml(s.sector_context?.leader_name || "-")})` : "미수집"}</span></div>
          <div class="kv-cell"><span class="kv-label">PBR / ROE</span><span class="kv-val">${f.pbr != null ? `${Number(f.pbr).toFixed(2)}x` : "-"} / ${f.roe_pct != null ? `${Number(f.roe_pct).toFixed(1)}%` : "-"}</span></div>
          <div class="kv-cell"><span class="kv-label">부채비율 / 영익률</span><span class="kv-val">${f.debt_ratio_pct != null ? `${Number(f.debt_ratio_pct).toFixed(0)}%` : "-"} / ${f.op_margin_pct != null ? `${Number(f.op_margin_pct).toFixed(1)}%` : "-"}</span></div>
          <div class="kv-cell"><span class="kv-label">PER / 실적상태</span><span class="kv-val">${f.per != null ? `${Number(f.per).toFixed(1)}x` : "-"} / ${escapeHtml(formatEarningsStatusLabel(s))}</span></div>
        </div>
      </div>

      ${Array.isArray(s.quarterly_trend) && s.quarterly_trend.length ? renderQuarterlyTrendSection(s.quarterly_trend) : ""}

      ${hasDeepFlow ? renderDisclosuresSection(s.recent_disclosures, s.ticker, s.name) : ""}

      <div class="section-block">
        <div class="section-kicker">
          <span>최근 20거래일 종가 &amp; 20일선</span>
          <span class="mono">${hasChart && Number(s.ma20 || 0) > 0 ? `MA20 ${formatInt(Math.round(Number(s.ma20)))}원` : "미수집"}</span>
        </div>
        <div class="chart-box">
          ${hasChart ? buildLookupSparklineSvg(s.recent_closes, s.ma20) : `<div class="empty-state">경량 등록 항목(ETF·우선주·미수집)입니다. 위 '실시간 1종목 정밀 조회'로 차트·수급·재무를 즉시 확인할 수 있습니다.</div>`}
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>세부 근거 및 리스크</span></div>
        <ul class="evidence-list">${reasonsHtml}</ul>
        ${risksHtml}
      </div>
    `;
  }

  function renderLookupPanel() {
    if (!els.lookupTbody || !els.lookupStatusBar) return;
    const snap = state.lookupSnapshot;
    if (!snap || !Array.isArray(snap.stocks)) {
      if (els.lookupTabCount) els.lookupTabCount.hidden = true;
      els.lookupStatusBar.innerHTML = `<span>전 종목 조회 인덱스(<code>data/stock_lookup.json</code>)를 불러오지 못했습니다.</span>`;
      els.lookupTbody.innerHTML = `<tr><td colspan="7" class="empty-state">조회 가능한 종목 데이터가 없습니다.</td></tr>`;
      renderLookupInspector(null);
      return;
    }

    const { meta, stocks } = snap;
    const isLive = meta.data_mode === "live";
    if (els.lookupTabCount) {
      els.lookupTabCount.hidden = false;
      els.lookupTabCount.textContent = formatInt(meta.total_stocks);
    }
    els.lookupStatusBar.innerHTML = isLive
      ? `<span><strong>LIVE 전 종목 즉시 진단</strong> (${escapeHtml(meta.market_date)} 기준 · 총 <strong>${formatInt(meta.total_stocks)}개</strong> 종목 인덱싱) — Top 20 바깥 종목도 공백 없이 이름·코드로 즉시 진단·정렬할 수 있습니다.</span><span class="mono">lookup v${escapeHtml(snap.schema_version)}</span>`
      : `<span><strong>SAMPLE 미리보기</strong> (${formatInt(meta.total_stocks)}개) — 다음 자동 실행 시 KOSPI·KOSDAQ 전 종목 실데이터 인덱스가 자동 연결됩니다.</span><span class="mono">lookup sample</span>`;

    const qCompact = normalizeSearch(state.lookupQuery);
    const filter = state.lookupStatusFilter;
    const sortBy = state.lookupSort || "market_cap";
    const matched = stocks.filter((s) => {
      if (filter === "TOP_CANDIDATE" && s.selection_status !== "TOP_CANDIDATE") return false;
      if (filter === "STAGE1_PASSED" && !s.stage1_passed) return false;
      if (filter === "STAGE1_FAILED" && s.stage1_passed) return false;
      if (state.lookupReboundOnly && s.rebound_confirmed !== true) return false;
      if (qCompact) {
        if (!matchesQuery([s.name, s.ticker, s.sector], state.lookupQuery)) return false;
      }
      return true;
    });

    const compareBySort = (a, b) => {
      if (sortBy === "total_score") {
        if (filter !== "STAGE1_FAILED" && Boolean(a.stage1_passed) !== Boolean(b.stage1_passed)) {
          return a.stage1_passed ? -1 : 1;
        }
        if ((b.total_score || 0) !== (a.total_score || 0)) return (b.total_score || 0) - (a.total_score || 0);
        return (b.market_cap_eok || 0) - (a.market_cap_eok || 0);
      }
      if (sortBy === "rs_20d") {
        const ra = a.relative_strength_20d_pct != null ? Number(a.relative_strength_20d_pct) : -999;
        const rb = b.relative_strength_20d_pct != null ? Number(b.relative_strength_20d_pct) : -999;
        if (rb !== ra) return rb - ra;
        return (b.total_score || 0) - (a.total_score || 0);
      }
      if (sortBy === "smart_money") {
        const fa = Number(a.flow_20d?.smart_money_mcap_pct ?? -999);
        const fb = Number(b.flow_20d?.smart_money_mcap_pct ?? -999);
        if (fb !== fa) return fb - fa;
        return (b.total_score || 0) - (a.total_score || 0);
      }
      if (sortBy === "low_dist") {
        const la = a.recent_closes?.length ? Number(a.dist_from_52w_low_pct ?? 9999) : 9999;
        const lb = b.recent_closes?.length ? Number(b.dist_from_52w_low_pct ?? 9999) : 9999;
        if (la !== lb) return la - lb;
        return (b.total_score || 0) - (a.total_score || 0);
      }
      return (b.market_cap_eok || 0) - (a.market_cap_eok || 0);
    };

    if (qCompact) {
      matched.sort((a, b) => {
        const aName = normalizeSearch(a.name);
        const bName = normalizeSearch(b.name);
        const aTicker = normalizeSearch(a.ticker);
        const bTicker = normalizeSearch(b.ticker);
        const aExact = aName === qCompact || aTicker === qCompact ? 0 : aName.startsWith(qCompact) ? 1 : 2;
        const bExact = bName === qCompact || bTicker === qCompact ? 0 : bName.startsWith(qCompact) ? 1 : 2;
        if (aExact !== bExact) return aExact - bExact;
        return compareBySort(a, b);
      });
    } else if (sortBy !== "market_cap") {
      matched.sort(compareBySort);
    }

    const visible = matched.slice(0, 80);
    if (els.lookupResultCounter) {
      els.lookupResultCounter.textContent =
        matched.length > visible.length
          ? `${formatInt(matched.length)}개 중 상위 ${visible.length}개 표시`
          : `${formatInt(matched.length)}개 종목`;
    }

    if (!visible.length) {
      els.lookupTbody.innerHTML = `<tr><td colspan="7" class="empty-state">검색어와 일치하는 종목이 없습니다. 신규상장·장중 최신 시세는 오른쪽 '실시간 1종목 정밀 조회 ↗'를 이용해 주세요.</td></tr>`;
      renderLookupInspector(null);
      return;
    }

    if (!visible.some((s) => s.ticker === state.selectedLookupTicker)) {
      state.selectedLookupTicker = visible[0].ticker;
    }

    els.lookupTbody.innerHTML = visible
      .map((s) => {
        const isSelected = s.ticker === state.selectedLookupTicker;
        const badge = lookupStatusBadge(s.selection_status);
        const chgClass = s.change_1d_pct > 0 ? "is-up" : s.change_1d_pct < 0 ? "is-down" : "";
        const rsVal = s.relative_strength_20d_pct != null ? Number(s.relative_strength_20d_pct) : null;
        const rsHtml =
          rsVal !== null && Number.isFinite(rsVal)
            ? `<div class="rs-inline ${rsVal >= 0 ? "is-pos" : "is-neg"}">RS ${rsVal >= 0 ? "+" : ""}${rsVal.toFixed(1)}%p</div>`
            : "";
        const rowHasChart = Array.isArray(s.recent_closes) && s.recent_closes.length >= 2;
        const rowHasDeep =
          s.stage1_passed ||
          Number(s.total_score || 0) > 0 ||
          Number(s.flow_20d?.foreign_eok || 0) !== 0 ||
          Number(s.flow_20d?.inst_eok || 0) !== 0 ||
          s.fundamentals?.pbr != null ||
          s.fundamentals?.roe_pct != null;
        const rowRef = !s.stage1_passed && rowHasDeep;
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-lookup-ticker="${escapeHtml(s.ticker)}">
            <td><span class="status-chip ${badge.cls}">${escapeHtml(badge.label)}</span></td>
            <td>
              <div class="stock-title"><span>${escapeHtml(s.name)}</span>${renderReboundBadge(s)}</div>
              <div class="stock-sub">
                <span class="market-badge">${escapeHtml(s.market)}</span>
                <span class="mono">${escapeHtml(s.ticker)}</span>
                <span>· ${escapeHtml(s.sector)}</span>
              </div>
            </td>
            <td class="mini-spark-cell">${buildMiniSparklineSvg(s.recent_closes, s.ma20)}</td>
            <td class="align-right">
              <div class="price-main">${formatInt(s.current_price)}원</div>
              <div class="price-chg ${chgClass}">${formatSignedPct(s.change_1d_pct, 2)}</div>
              ${rsHtml}
            </td>
            <td class="align-right mono" style="font-size:12px;">
              ${
                rowHasChart
                  ? `<div class="is-up">저 +${Number(s.dist_from_52w_low_pct || 0).toFixed(1)}%</div><div class="is-down">고 ${Number(s.dist_from_52w_high_pct || 0).toFixed(1)}%</div>`
                  : `<span style="color:var(--muted);">미수집</span>`
              }
            </td>
            <td class="align-right">
              ${
                rowHasDeep
                  ? `<div class="flow-main">${formatSignedPct(s.flow_20d?.smart_money_mcap_pct || 0, 2)}</div><div class="flow-sub">쌍끌이 ${s.flow_20d?.twin_buy_days || 0}일</div>`
                  : `<span style="color:var(--muted); font-size:12px;">미수집</span>`
              }
            </td>
            <td class="align-right">
              ${
                rowHasDeep
                  ? `<span class="score-pill"${rowRef ? ' title="1단계 지뢰 탈락 참고 점수"' : ""}><span class="score-val">${rowRef ? "참고 " : ""}${Number(s.total_score || 0).toFixed(1)}</span><span class="grade-badge grade-${escapeHtml(s.grade || "B")}">${escapeHtml(s.grade || "B")}</span></span>`
                  : `<span style="color:var(--muted); font-size:12px;">미수집</span>`
              }
            </td>
          </tr>
        `;
      })
      .join("");

    const selected = visible.find((s) => s.ticker === state.selectedLookupTicker) || visible[0];
    renderLookupInspector(selected);
  }

  async function init() {
    state.customExitHoldings = loadCustomExitHoldings();
    if (els.exitBuyDateInput && !els.exitBuyDateInput.value) {
      els.exitBuyDateInput.value = new Date().toISOString().slice(0, 10);
    }
    bindEvents();
    try {
      const [{ data }, exitLoaded, mlLoaded, lookupLoaded, healthLoaded, pullbackLoaded, t0Loaded, peakLoaded] = await Promise.all([
        loadSnapshot(),
        loadExitSnapshot(),
        loadMLSnapshot(),
        loadLookupSnapshot(),
        loadPipelineHealth(),
        loadPullbackSnapshot(),
        loadT0PatternSnapshot(),
        loadPeakExitSnapshot(),
      ]);
      state.snapshot = data;
      state.exitSnapshot = exitLoaded?.data || null;
      state.mlSnapshot = mlLoaded?.data || null;
      state.lookupSnapshot = lookupLoaded?.data || null;
      state.healthReport = healthLoaded?.data || null;
      state.pullbackSnapshot = pullbackLoaded?.data || null;
      state.t0PatternSnapshot = t0Loaded?.data || null;
      state.peakExitSnapshot = peakLoaded?.data || null;
      if (els.exitBuyDateInput && data?.meta?.market_date) {
        els.exitBuyDateInput.value = data.meta.market_date;
      }
      renderHeaderAndBanner(data);
      renderHealthPill(state.healthReport);
      renderFunnel(data);
      renderCandidatesTable();
      renderPullbackPanel();
      renderLookupPanel();
      renderRetrospective(data, state.t0PatternSnapshot);
      renderExitMonitor(state.exitSnapshot);
      renderPeakExitLab(state.peakExitSnapshot);
      renderMLPanel(state.mlSnapshot);
    } catch (err) {
      els.modeTag.textContent = "LOAD ERROR";
      els.modeMessage.textContent = err.message;
      els.candidatesTbody.innerHTML = `<tr><td colspan="8" class="empty-state">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  init();
})();
