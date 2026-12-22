(() => {
  "use strict";

  const state = {
    snapshot: null,
    selectedTicker: null,
    search: "",
    market: "ALL",
    grade: "ALL",
    twinOnly: false,
    sortBy: "total_score",
    activeTab: "radar",
  };

  const els = {
    modeBanner: document.getElementById("mode-banner"),
    modeTag: document.getElementById("mode-tag"),
    modeMessage: document.getElementById("mode-message"),
    modeMeta: document.getElementById("mode-meta"),
    statMarketDate: document.getElementById("stat-market-date"),
    statPassedStage1: document.getElementById("stat-passed-stage1"),
    statFinalCount: document.getElementById("stat-final-count"),
    funnelGrid: document.getElementById("funnel-grid"),
    searchInput: document.getElementById("search-input"),
    marketFilter: document.getElementById("market-filter"),
    gradeFilter: document.getElementById("grade-filter"),
    twinOnlyToggle: document.getElementById("twin-only-toggle"),
    sortSelect: document.getElementById("sort-select"),
    resultCounter: document.getElementById("result-counter"),
    candidatesTbody: document.getElementById("candidates-tbody"),
    inspectorPanel: document.getElementById("inspector-panel"),
    backtestKpis: document.getElementById("backtest-kpis"),
    retroSubtitle: document.getElementById("retro-subtitle"),
    calibratedWeightsPill: document.getElementById("calibrated-weights-pill"),
    retroTbody: document.getElementById("retro-tbody"),
    footerSources: document.getElementById("footer-sources"),
    tabCaption: document.getElementById("tab-caption"),
  };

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

  function renderHeaderAndBanner(snapshot) {
    const { meta } = snapshot;
    const isLive = meta.data_mode === "live";

    els.modeBanner.classList.toggle("is-live", isLive);
    els.modeTag.textContent = isLive ? "LIVE SNAPSHOT" : "SAMPLE PREVIEW";
    els.modeMessage.textContent = isLive
      ? `실데이터 스냅샷이 연결되었습니다. (${meta.market_date} 기준)`
      : "현재 UI·계약 검증용 샘플 스냅샷(data/radar_snapshot.sample.json)을 표시 중입니다. Codex 백엔드 실행 시 실데이터로 자동 전환됩니다.";
    els.modeMeta.textContent = `schema v${snapshot.schema_version}`;

    els.statMarketDate.textContent = meta.market_date;
    els.statPassedStage1.textContent = `${formatInt(meta.passed_stage1_count)} / ${formatInt(meta.universe_count)}`;
    els.statFinalCount.textContent = `Top ${meta.final_candidate_count}`;
    els.footerSources.textContent = `Sources: ${(meta.data_sources || []).join(" · ")}`;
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
      if (state.twinOnly && (c.flow_20d?.twin_buy_days || 0) < 5) return false;
      if (state.search.trim()) {
        const q = state.search.trim().toLowerCase();
        const hay = `${c.name} ${c.ticker} ${c.sector} ${c.sector_context?.leader_name || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const sorted = [...list];
    sorted.sort((a, b) => {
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

  function renderCandidatesTable() {
    const filtered = getFilteredCandidates();
    els.resultCounter.textContent = `${filtered.length}개 종목 표시 중`;

    if (filtered.length === 0) {
      els.candidatesTbody.innerHTML = `
        <tr>
          <td colspan="7" class="empty-state">조건에 일치하는 후보 종목이 없습니다. 필터를 완화해 보세요.</td>
        </tr>
      `;
      els.inspectorPanel.innerHTML = `<div class="empty-state">왼쪽 목록에서 종목을 선택해 주세요.</div>`;
      return;
    }

    const exists = filtered.some((c) => c.ticker === state.selectedTicker);
    if (!exists) {
      state.selectedTicker = filtered[0].ticker;
    }

    els.candidatesTbody.innerHTML = filtered
      .map((c) => {
        const isSelected = c.ticker === state.selectedTicker;
        const chgClass = c.change_1d_pct > 0 ? "is-up" : c.change_1d_pct < 0 ? "is-down" : "";
        const posPct = calcPositionRatio(c).toFixed(0);
        return `
          <tr class="${isSelected ? "is-selected" : ""}" data-ticker="${escapeHtml(c.ticker)}">
            <td class="rank-num">${c.rank}</td>
            <td>
              <div class="stock-title">
                <span>${escapeHtml(c.name)}</span>
              </div>
              <div class="stock-sub">
                <span class="market-badge">${escapeHtml(c.market)}</span>
                <span class="mono">${escapeHtml(c.ticker)}</span>
                <span>· ${escapeHtml(c.sector)}</span>
              </div>
            </td>
            <td class="align-right">
              <div class="price-main">${formatInt(c.current_price)}</div>
              <div class="price-chg ${chgClass}">${formatSignedPct(c.change_1d_pct, 2)}</div>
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
          </div>
          <div class="inspector-meta">
            <span class="mono">${escapeHtml(c.ticker)}</span>
            <span>${escapeHtml(c.market)}</span>
            <span>${escapeHtml(c.sector)}</span>
            <span>시총 ${formatInt(c.market_cap_eok)}억</span>
          </div>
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
          ${buildDualChartSvg(c.price_series)}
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

      <div class="section-block">
        <div class="section-kicker">
          <span>업종 52주 신고가 키맞추기 &amp; 실적</span>
        </div>
        <div class="sector-box">
          <strong>${escapeHtml(c.sector)}</strong> 대장주 <strong>${escapeHtml(c.sector_context.leader_name)}</strong>(${escapeHtml(c.sector_context.leader_ticker)})이 52주 최고가 대비
          <span class="mono"><strong>${formatSignedPct(c.sector_context.leader_dist_52w_high_pct, 1)}</strong></span> 수준인 반면, 본 종목은
          <span class="mono"><strong>${c.sector_context.catchup_gap_pct.toFixed(1)}%p</strong></span> 후발 할인 상태입니다.
          <div style="margin-top:4px; color: var(--pass); font-weight:600;">• ${escapeHtml(c.fundamentals.turnaround_label)}</div>
        </div>
      </div>

      <div class="section-block">
        <div class="section-kicker"><span>선정 핵심 근거</span></div>
        <ul class="evidence-list">${reasonsHtml}</ul>
        ${riskHtml}
      </div>
    `;
  }

  function renderRetrospective(snapshot) {
    const { retrospective: retro, backtest: bt } = snapshot;

    const kpis = [
      {
        label: "역추적 표본 (성공 vs 대조)",
        value: `${retro.winner_count} vs ${retro.control_count}`,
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
        sub: `동일 기간 KOSPI ${formatSignedPct(bt.kospi_benchmark_60d_pct, 1)}`,
        cls: "is-up",
      },
      {
        label: "최대 낙폭 (MDD)",
        value: `${bt.max_drawdown_pct.toFixed(1)}%`,
        sub: "과거 시뮬레이션 기준",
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
          retro: "52주 신고가 성공군과 저가 정체 대조군의 바닥 구간 차이를 비교한 변별력 지표입니다.",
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

    els.twinOnlyToggle.addEventListener("change", (e) => {
      state.twinOnly = e.target.checked;
      renderCandidatesTable();
    });

    els.sortSelect.addEventListener("change", (e) => {
      state.sortBy = e.target.value;
      renderCandidatesTable();
    });
  }

  async function init() {
    bindEvents();
    try {
      const { data } = await loadSnapshot();
      state.snapshot = data;
      renderHeaderAndBanner(data);
      renderFunnel(data);
      renderCandidatesTable();
      renderRetrospective(data);
    } catch (err) {
      els.modeTag.textContent = "LOAD ERROR";
      els.modeMessage.textContent = err.message;
      els.candidatesTbody.innerHTML = `<tr><td colspan="7" class="empty-state">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  init();
})();
