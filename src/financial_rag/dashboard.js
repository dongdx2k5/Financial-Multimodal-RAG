/* Local UI only: zero third-party runtime scripts; XSS-safe DOM rendering via textContent. */
(() => {
  const el = (id) => document.getElementById(id);
  const make = (tag, text = '', cls = '') => {
    const n = document.createElement(tag);
    if (text !== '') n.textContent = text;
    if (cls) n.className = cls;
    return n;
  };
  const fmtNum = (value, maxFrac = 2) =>
    new Intl.NumberFormat('vi-VN', { maximumFractionDigits: maxFrac }).format(value);

  function parseVietnameseNumberInput(raw) {
    const trimmed = String(raw ?? '').trim();
    if (!trimmed) return NaN;
    const negativeParen = trimmed.startsWith('(') && trimmed.endsWith(')');
    let cleaned = trimmed.replace(/^\(|\)$/g, '').replace(/\s+/g, '');
    if (!/^[-+]?\d[\d.,]*$/.test(cleaned)) return NaN;
    let sign = 1;
    if (cleaned.startsWith('-')) {
      sign = -1;
      cleaned = cleaned.slice(1);
    } else if (cleaned.startsWith('+')) {
      cleaned = cleaned.slice(1);
    }
    if (negativeParen) sign = -1;
    if (!cleaned) return NaN;
    if (cleaned.includes('.') && cleaned.includes(',')) {
      cleaned = cleaned.replace(/\./g, '').replace(',', '.');
    } else if ((cleaned.match(/\./g) || []).length > 1 || /^\d{1,3}(?:\.\d{3})+$/.test(cleaned)) {
      cleaned = cleaned.replace(/\./g, '');
    } else if ((cleaned.match(/,/g) || []).length > 1 || /^\d{1,3}(?:,\d{3})+$/.test(cleaned)) {
      cleaned = cleaned.replace(/,/g, '');
    } else {
      cleaned = cleaned.replace(',', '.');
    }
    const num = Number(cleaned);
    return Number.isFinite(num) ? sign * num : NaN;
  }

  const scopes = { separate: 'Báo cáo riêng', consolidated: 'Hợp nhất', unknown: 'Chưa rõ phạm vi' };
  const standards = { tt99: 'TT99', tt200: 'TT200', unknown: 'Chưa rõ chuẩn' };
  const qualities = {
    consistent: ['Khớp công thức', 'ok'],
    verified: ['Đã xác minh tay', 'ok'],
    needs_review: ['Cần kiểm tra', 'err'],
    ocr_unverified: ['OCR chưa xác minh', 'warn'],
    unverified: ['Chưa xác minh', 'neutral'],
  };

  const ALL_DOCS_VALUE = '__ALL__';
  let docs = [];
  let facts = [];
  let currentAnalysis = null;
  let colabReady = false;
  let userToggledUseColab = false;
  let viewerState = { docId: null, page: 1, maxPages: 1, chunkId: null, factId: null, zoom: 100 };
  let graphState = {
    nodes: [],
    edges: [],
    positions: {},
    bounds: null,
    hiddenKinds: new Set(),
    panX: 0,
    panY: 0,
    scale: 1,
    dragging: false,
    dragMoved: false,
    lastX: 0,
    lastY: 0,
    selected: null,
  };
  const chatHistoryByDoc = new Map();

  async function request(url, options) {
    const r = await fetch(url, options);
    const rawText = await r.text();
    let d = {};
    try {
      d = rawText ? JSON.parse(rawText) : {};
    } catch {
      d = { detail: rawText || `HTTP ${r.status}` };
    }
    if (!r.ok) {
      throw Error(typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail || d));
    }
    return d;
  }

  // ---- Tabs ----
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      el(`tab-${btn.dataset.tab}`).classList.add('active');
      if (btn.dataset.tab === 'graph' && el('docs').value && el('docs').value !== ALL_DOCS_VALUE && !graphState.nodes.length) {
        loadGraph();
      }
    });
  });

  // ---- PDF Split-Pane Viewer ----
  function openSourcePage(docId, page, chunkId = null, bbox = null, factId = null) {
    const doc = docs.find((d) => d.id === docId);
    const total = doc?.pages || (currentAnalysis?.metadata?.id === docId ? currentAnalysis?.metadata?.pages : null) || 999;
    viewerState.docId = docId;
    viewerState.page = Math.max(1, Number(page) || 1);
    viewerState.maxPages = total;
    viewerState.chunkId = chunkId;
    viewerState.factId = factId;

    const img = el('sourceImage');
    const isPdf = !doc || /\.pdf$/i.test(doc.name || '');
    if (!isPdf && doc) {
      img.hidden = true;
      el('viewerTitle').textContent = 'Tài liệu dạng văn bản (không phải PDF). Xem đoạn trích ở khung giữa.';
      el('pageIndicator').textContent = `Trang ${viewerState.page}`;
      return;
    }

    const params = new URLSearchParams();
    if (chunkId) params.set('chunk_id', chunkId);
    if (factId) params.set('fact_id', factId);
    const queryStr = params.toString();
    const query = queryStr ? `?${queryStr}` : '';
    el('viewerTitle').textContent = `Trang PDF ${viewerState.page} · ${
      bbox ? 'đang tô cam vùng bằng chứng' : 'xem trang gốc'
    }`;
    const docPages = doc?.pages || (currentAnalysis?.metadata?.id === docId ? currentAnalysis?.metadata?.pages : null);
    el('pageIndicator').textContent = docPages
      ? `Trang ${viewerState.page}/${docPages}`
      : `Trang ${viewerState.page}`;
    img.hidden = false;
    img.style.width = `${viewerState.zoom}%`;
    img.onerror = () => {
      img.hidden = true;
      el('viewerTitle').textContent = 'Không tải được ảnh trang PDF (tài liệu văn bản hoặc số trang ngoài phạm vi).';
    };
    img.src = `/documents/${encodeURIComponent(docId)}/pages/${viewerState.page}${query}`;
  }

  el('prevPage').onclick = () => {
    if (viewerState.docId && viewerState.page > 1) {
      openSourcePage(viewerState.docId, viewerState.page - 1, null, null, null);
    }
  };
  el('nextPage').onclick = () => {
    if (viewerState.docId && viewerState.page < viewerState.maxPages) {
      openSourcePage(viewerState.docId, viewerState.page + 1, null, null, null);
    }
  };
  el('zoomIn').onclick = () => {
    viewerState.zoom = Math.min(220, viewerState.zoom + 20);
    el('zoomLabel').textContent = `${viewerState.zoom}%`;
    el('sourceImage').style.width = `${viewerState.zoom}%`;
  };
  el('zoomOut').onclick = () => {
    viewerState.zoom = Math.max(60, viewerState.zoom - 20);
    el('zoomLabel').textContent = `${viewerState.zoom}%`;
    el('sourceImage').style.width = `${viewerState.zoom}%`;
  };

  function sourceButton(docId, page, chunkId, bbox, label = 'Xem nguồn', factId = null) {
    const b = make('button', label, 'secondary sm');
    b.type = 'button';
    b.onclick = () => openSourcePage(docId, page, chunkId, bbox, factId);
    return b;
  }

  // ---- Health & Jobs ----
  async function refreshHealth() {
    try {
      const h = await request('/health');
      const storageLabels = {
        postgres_pgvector: 'PostgreSQL',
        sqlite_fts5: 'SQLite FTS5',
      };
      const graphLabels = {
        neo4j: 'Neo4j',
        networkx: 'NetworkX',
      };
      const storageLabel = storageLabels[h.storage_backend] || h.storage_backend || 'SQLite FTS5';
      const graphLabel = graphLabels[h.graph_backend] || h.graph_backend;
      const engineLabel = graphLabel ? `${storageLabel} + ${graphLabel}` : storageLabel;
      el('engine').textContent = `${engineLabel} · ${h.chunks} chunk · ${h.nodes} node`;
      el('engine').className = 'pill ok';
      if (!userToggledUseColab && typeof h.llm_default_enabled === 'boolean') {
        el('useColab').checked = h.llm_default_enabled;
      }
    } catch (e) {
      el('engine').textContent = e.message;
      el('engine').className = 'pill warn';
    }

    try {
      const c = await request('/health/colab');
      colabReady = Boolean(c.ready);
      const pill = el('colabPill');
      if (c.ready) {
        pill.textContent = `Colab GPU: ${c.gpu?.name || 'Sẵn sàng'}`;
        pill.className = 'pill ok';
      } else if (c.configured) {
        pill.textContent = 'Colab GPU: Mất kết nối';
        pill.className = 'pill warn';
      } else {
        pill.textContent = 'Colab GPU: Chưa cấu hình (Chế độ cục bộ)';
        pill.className = 'pill';
      }
      el('colabPill').title = c.message || '';
    } catch {
      el('colabPill').textContent = 'Colab GPU: Không kiểm tra được';
      el('colabPill').className = 'pill warn';
    }

    try {
      const jobs = await request('/jobs');
      const box = el('jobsList');
      box.replaceChildren();
      const labels = { complete: 'Hoàn tất', running: 'Đang đọc', queued: 'Đang chờ', failed: 'Thất bại', interrupted: 'Gián đoạn' };
      if (!jobs.length) box.append(make('small', 'Chưa có lịch sử nạp nền.'));
      for (const job of jobs.slice(0, 6)) {
        const det = make('details');
        det.append(make('summary', `${labels[job.status] || job.status} · ${job.name}`));
        det.append(make('small', new Date(job.updated_at).toLocaleString('vi-VN')));
        det.append(make('p', job.error || `${job.completed_pages || 0}/${job.total_pages || '?'} trang`));
        box.append(det);
      }
    } catch {
      // Ignore background jobs error on init
    }
  }
  el('refreshHealth').onclick = refreshHealth;
  el('useColab').addEventListener('change', () => {
    userToggledUseColab = true;
  });

  // ---- Document list & selection ----
  function renderDocList(selectedId) {
    const list = el('docList');
    list.replaceChildren();
    el('docs').replaceChildren();
    el('cmpLeft').replaceChildren();
    el('cmpRight').replaceChildren();

    if (!docs.length) {
      list.append(make('small', 'Chưa có báo cáo. Hãy upload PDF/TXT ở trên.'));
      return;
    }

    if (docs.length >= 2) {
      el('docs').add(new Option(`Tất cả báo cáo (ALL · ${docs.length} DN)`, ALL_DOCS_VALUE));
      const allCard = make('div', '', `doc-item ${selectedId === ALL_DOCS_VALUE ? 'active' : ''}`);
      allCard.onclick = () => selectDocument(ALL_DOCS_VALUE);
      allCard.append(make('div', 'Tất cả báo cáo (ALL)', 'doc-item-title'));
      const allMeta = make('div', '', 'doc-item-meta');
      allMeta.append(make('span', `So sánh & xếp hạng ${docs.length} báo cáo`));
      allCard.append(allMeta);
      list.append(allCard);
    }

    for (const d of docs) {
      const label = `${d.ticker || 'BCTC'} ${d.year || ''} · ${d.name}`;
      el('docs').add(new Option(label, d.id));
      el('cmpLeft').add(new Option(label, d.id));
      el('cmpRight').add(new Option(label, d.id));

      const card = make('div', '', `doc-item ${d.id === selectedId ? 'active' : ''}`);
      card.onclick = () => selectDocument(d.id);
      card.append(make('div', d.name || d.id, 'doc-item-title'));

      const meta = make('div', '', 'doc-item-meta');
      meta.append(make('span', `${d.ticker || '-'} · ${d.year || '-'} · ${scopes[d.scope] || d.scope}`));
      const delBtn = make('button', 'Xóa', 'danger sm');
      delBtn.type = 'button';
      delBtn.onclick = async (ev) => {
        ev.stopPropagation();
        await request(`/documents/${encodeURIComponent(d.id)}`, { method: 'DELETE' });
        chatHistoryByDoc.delete(d.id);
        await refreshDocs();
        await refreshHealth();
      };
      meta.append(delBtn);
      card.append(meta);
      list.append(card);
    }

    if (selectedId) el('docs').value = selectedId;
    if (docs.length >= 2) {
      el('cmpLeft').value = docs[0].id;
      el('cmpRight').value = docs[1].id;
    }
  }

  async function selectDocument(id) {
    if (!id) return;
    el('docs').value = id;
    renderDocList(id);
    graphState = {
      ...graphState,
      nodes: [],
      edges: [],
      positions: {},
      bounds: null,
      hiddenKinds: new Set(),
      selected: null,
    };
    const filtersEl = el('graphFilters');
    if (filtersEl) filtersEl.replaceChildren();
    const graphDetailEl = el('graphDetail');
    if (graphDetailEl) graphDetailEl.replaceChildren();
    el('answer').textContent = '';
    el('mode').textContent = '';
    el('warnings').replaceChildren();
    el('vlmRecoverStatus').textContent = '';
    el('trace').hidden = true;
    el('evidence').replaceChildren();
    renderChatHistory(id);
    if (id === ALL_DOCS_VALUE) {
      el('reportInfo').textContent = `Chế độ ALL: đối chiếu toàn bộ ${docs.length} báo cáo đã nạp.`;
      el('original').removeAttribute('href');
      return;
    }
    await showReport();
    if (el('tab-graph')?.classList.contains('active')) {
      loadGraph().catch((e) => (el('graphInfo').textContent = e.message));
    }
  }

  async function refreshDocs(preferredId = null) {
    docs = await request('/documents');
    const selected = preferredId && docs.some((d) => d.id === preferredId)
      ? preferredId
      : docs.length
      ? docs.at(-1).id
      : '';
    renderDocList(selected);
    if (selected) {
      await showReport();
    } else {
      facts = [];
      currentAnalysis = null;
      viewerState = { ...viewerState, docId: null, page: 1, maxPages: 1, chunkId: null, factId: null };
      el('reportInfo').textContent = '';
      el('original').removeAttribute('href');
      el('summaryWarning').textContent = '';
      el('vlmRecoverStatus').textContent = '';
      el('facts').replaceChildren();
      el('tablesCount').textContent = '0 bảng';
      el('extractedTables').replaceChildren();
      el('kpiGrid').replaceChildren();
      el('kpiChart').replaceChildren();
      el('ratiosList').replaceChildren();
      el('quality').textContent = '';
      el('left').replaceChildren();
      el('right').replaceChildren();
      el('answer').textContent = '';
      el('mode').textContent = '';
      el('warnings').replaceChildren();
      el('trace').hidden = true;
      el('evidence').replaceChildren();
      el('chatHistory').replaceChildren();
      el('sourceImage').hidden = true;
      el('sourceImage').removeAttribute('src');
      el('pageIndicator').textContent = 'Trang -';
      el('viewerTitle').textContent =
        'Bấm trích dẫn [1] hoặc nút "Xem nguồn" để mở trang PDF và tô sáng vùng bằng chứng màu cam.';
      graphState = {
        ...graphState,
        nodes: [],
        edges: [],
        positions: {},
        bounds: null,
        hiddenKinds: new Set(),
        selected: null,
      };
      drawGraph();
      el('graphInfo').textContent = 'Chọn báo cáo và nhấn Tải đồ thị để khám phá nút và liên kết.';
      const filtersEl = el('graphFilters');
      if (filtersEl) filtersEl.replaceChildren();
      el('graphDetail').replaceChildren();
    }
  }

  // ---- Report Analysis, Overview, Charts & Facts Table ----
  function renderSvgChart(factList) {
    const svg = el('kpiChart');
    svg.replaceChildren();
    const ns = 'http://www.w3.org/2000/svg';
    const has280 = factList.some((f) => f.metric_code === '280');
    const picked = factList
      .filter(
        (f) =>
          ['10', '60', '280', '400'].includes(f.metric_code) ||
          (f.metric_code === '270' && !has280) ||
          f.statement === 'chart'
      )
      .slice(0, 8);
    if (!picked.length) {
      const txt = document.createElementNS(ns, 'text');
      txt.setAttribute('x', '20');
      txt.setAttribute('y', '110');
      txt.setAttribute('fill', '#64748b');
      txt.textContent = 'Chưa đủ số liệu chuẩn hoặc biểu đồ để vẽ.';
      svg.append(txt);
      return;
    }
    const maxVal = Math.max(...picked.map((f) => Math.abs(f.value)), 1);
    const barW = Math.min(54, Math.floor(560 / picked.length) - 12);
    picked.forEach((f, idx) => {
      const x = 44 + idx * (barW + 14);
      const h = Math.max(8, (Math.abs(f.value) / maxVal) * 145);
      const y = 175 - h;
      const rect = document.createElementNS(ns, 'rect');
      rect.setAttribute('x', String(x));
      rect.setAttribute('y', String(y));
      rect.setAttribute('width', String(barW));
      rect.setAttribute('height', String(h));
      rect.setAttribute('rx', '4');
      rect.setAttribute('fill', f.value < 0 ? '#dc2626' : '#0b6e75');
      const title = document.createElementNS(ns, 'title');
      title.textContent = `${f.metric} (${f.period_label || f.period}): ${fmtNum(f.value)} ${f.unit || ''}`;
      rect.append(title);
      svg.append(rect);

      const lbl = document.createElementNS(ns, 'text');
      lbl.setAttribute('x', String(x + barW / 2));
      lbl.setAttribute('y', '194');
      lbl.setAttribute('text-anchor', 'middle');
      lbl.setAttribute('font-size', '10');
      lbl.setAttribute('fill', '#334155');
      lbl.textContent = `${(f.metric_code || f.metric).slice(0, 8)} ${String(f.period_label || f.period || '').slice(-4)}`;
      svg.append(lbl);
    });
  }

  function renderFacts() {
    const q = el('filter').value.toLocaleLowerCase();
    const stmt = el('stmtFilter').value;
    const qual = el('qualityFilter').value;
    const tbody = el('facts');
    tbody.replaceChildren();
    const docId = el('docs').value;

    for (const f of facts) {
      if (stmt && f.statement !== stmt) continue;
      if (qual && f.quality !== qual) continue;
      if (q && !`${f.metric} ${f.metric_code || ''} ${f.period_label || f.period || ''}`.toLocaleLowerCase().includes(q)) {
        continue;
      }
      const tr = make('tr');
      tr.append(
        make('td', f.metric_code ? `${f.metric} [${f.metric_code}]` : f.metric),
        make('td', f.period_label || String(f.period || '?')),
        make('td', `${fmtNum(f.value, 4)} ${f.unit || ''}`),
      );
      const qTd = make('td');
      const [qLabel, qCls] = qualities[f.quality] || [f.quality, 'neutral'];
      qTd.append(make('span', qLabel, `badge ${qCls}`));
      if (f.suggested_value !== null && f.suggested_value !== undefined) {
        const sugLabel = `Đề xuất VLM: ${f.suggested_raw_value || fmtNum(f.suggested_value, 4)} ${f.unit || ''}`.trim();
        const sugBadge = make('div', sugLabel, 'badge sug');
        if (f.suggestion_note) sugBadge.title = f.suggestion_note;
        qTd.append(sugBadge);
      }
      tr.append(qTd);

      const actTd = make('td');
      const actRow = make('div', '', 'row');
      actRow.style.gap = '4px';
      actRow.append(sourceButton(docId, f.page, f.chunk_id, f.bbox, `Tr.${f.page}`, f.id));

      if (f.suggested_value !== null && f.suggested_value !== undefined) {
        const applyBtn = make('button', 'Áp dụng & Duyệt', 'apply-sug sm');
        applyBtn.type = 'button';
        applyBtn.onclick = async () => {
          await request(`/facts/${encodeURIComponent(f.id)}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              value: f.suggested_value,
              raw_value: f.suggested_raw_value || String(f.suggested_value),
              quality: 'verified',
              recognition_note: f.suggestion_note
                ? `Đã duyệt đề xuất VLM: ${f.suggestion_note}`
                : 'Đã đối chiếu PDF và áp dụng đề xuất VLM.',
            }),
          });
          await showReport();
        };
        actRow.append(applyBtn);
      }

      const verifyBtn = make('button', 'Xác minh', 'secondary sm');
      verifyBtn.type = 'button';
      verifyBtn.onclick = async () => {
        await request(`/facts/${encodeURIComponent(f.id)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ quality: 'verified' }),
        });
        await showReport();
      };

      const editBtn = make('button', 'Sửa', 'secondary sm');
      editBtn.type = 'button';
      editBtn.onclick = async () => {
        const nextStr = window.prompt(`Nhập giá trị số mới cho "${f.metric}" (${f.period_label || f.period}):`, f.raw_value || String(f.value));
        if (nextStr === null) return;
        const parsed = parseVietnameseNumberInput(nextStr);
        if (!Number.isFinite(parsed)) {
          window.alert('Giá trị không hợp lệ.');
          return;
        }
        await request(`/facts/${encodeURIComponent(f.id)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            value: parsed,
            raw_value: nextStr.trim(),
            quality: 'verified',
            recognition_note: 'Người dùng đã đối chiếu và chỉnh sửa thủ công.',
          }),
        });
        await showReport();
      };
      actRow.append(verifyBtn, editBtn);
      actTd.append(actRow);
      tr.append(actTd);
      tbody.append(tr);
    }
  }
  el('filter').oninput = renderFacts;
  el('stmtFilter').onchange = renderFacts;
  el('qualityFilter').onchange = renderFacts;

  el('recoverVlmBtn').onclick = async () => {
    const id = el('docs').value;
    if (!id || id === ALL_DOCS_VALUE) return;
    const btn = el('recoverVlmBtn');
    btn.disabled = true;
    el('vlmRecoverStatus').textContent = 'Đang gửi vùng dòng lỗi sang Colab VLM…';
    try {
      const r = await request(`/documents/${encodeURIComponent(id)}/recover-vlm`, { method: 'POST' });
      const warnText = (r.warnings || []).length ? ` (${r.warnings.join('; ')})` : '';
      el('vlmRecoverStatus').textContent = `Đã tạo ${r.suggestions_count || 0} đề xuất VLM${warnText}.`;
      await showReport();
    } catch (err) {
      el('vlmRecoverStatus').textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };

  async function showReport() {
    const id = el('docs').value;
    if (!id || id === ALL_DOCS_VALUE) return;
    const d = await request(`/documents/${encodeURIComponent(id)}/analysis`);
    if (el('docs').value !== id) return;
    currentAnalysis = d;
    facts = d.facts || [];
    const m = d.metadata || {};

    const stdLabel = standards[m.accounting_standard] || m.accounting_standard || '';
    el('reportInfo').textContent = `${scopes[m.scope] || 'Báo cáo'}${stdLabel ? ` · ${stdLabel}` : ''} · ${m.pages || '?'} trang · ${m.ocr_pages || 0} OCR · ${facts.length} fact`;
    el('original').href = `/documents/${encodeURIComponent(id)}/file`;
    el('exportLink').href = `/documents/${encodeURIComponent(id)}/export`;
    el('summaryWarning').textContent = d.summary?.warning || '';

    const grid = el('kpiGrid');
    grid.replaceChildren();
    for (const item of d.summary?.cards || []) {
      const card = make('div', '', 'kpi-card');
      card.append(make('div', item.metric, 'doc-item-title'), make('small', item.period || ''));
      card.append(
        make('div', item.value === null ? 'Cần kiểm tra' : `${fmtNum(item.value)} ${item.unit || ''}`, 'kpi-val')
      );
      if (item.comparison) {
        card.append(make('small', `${fmtNum(Number(item.comparison.value))}% so với ${item.comparison.period}`));
      }
      if (item.warning) card.append(make('div', item.warning, 'warn-box'));
      const f = facts.find((v) => v.id === item.fact_ids[0]);
      if (f) {
        const wrap = make('div', '', '');
        wrap.style.marginTop = '6px';
        wrap.append(sourceButton(id, f.page, f.chunk_id, f.bbox, `Nguồn tr.${f.page}`, f.id));
        card.append(wrap);
      }
      grid.append(card);
    }
    if (!(d.summary?.cards || []).length) {
      grid.append(make('small', 'Chưa có chỉ tiêu chuẩn đủ dữ liệu cho thẻ KPI.'));
    }

    const rBox = el('ratiosList');
    rBox.replaceChildren();
    for (const ratio of d.summary?.ratios || []) {
      const det = make('details');
      det.append(make('summary', `${ratio.metric} (${ratio.period}): ${fmtNum(Number(ratio.value))}%`));
      det.append(make('pre', ratio.formula, 'status-pre'));
      rBox.append(det);
    }

    const c = m.checks || [];
    const labels = { pass: 'KHỚP', fail: 'LỆCH', incomplete: 'THIẾU' };
    el('quality').textContent =
      `${c.filter((v) => v.status === 'pass').length} khớp · ` +
      `${c.filter((v) => v.status === 'fail').length} lệch · ` +
      `${c.filter((v) => v.status === 'incomplete').length} thiếu.\n\n` +
      c
        .map(
          (v) =>
            `${labels[v.status] || v.status} · ${v.statement} · ${v.period} → ${v.formula}` +
            (v.difference !== undefined ? ` (lệch ${v.difference})` : '') +
            (v.missing_codes?.length ? ` [thiếu/trùng: ${v.missing_codes.join(', ')}]` : '')
        )
        .join('\n') +
      ((m.warnings || []).length ? `\n\nCảnh báo:\n${m.warnings.join('\n')}` : '');

    for (const side of ['left', 'right']) {
      el(side).replaceChildren();
      for (const f of facts) {
        el(side).add(new Option(`${f.metric} | ${f.period_label || f.period} | ${fmtNum(f.value)} ${f.unit || ''}`, f.id));
      }
    }

    renderSvgChart(facts);
    renderFacts();
    await loadExtractedTables(id);
    if (m.pages && (!viewerState.docId || viewerState.docId !== id)) {
      openSourcePage(id, 1, null, null, null);
    }
  }

  function renderExtractedTables(docId, tableList) {
    const container = el('extractedTables');
    const counter = el('tablesCount');
    container.replaceChildren();
    counter.textContent = `${tableList.length} bảng`;
    if (!tableList.length) {
      container.append(make('small', 'Chưa có bảng cấu trúc nào được trích xuất cho báo cáo này.'));
      return;
    }
    tableList.forEach((tbl, idx) => {
      const card = make('div', '', 'extracted-table-card');
      const head = make('div', '', 'extracted-table-head');
      const titleParts = [
        `Bảng #${idx + 1}`,
        `Trang ${tbl.page}`,
        tbl.engine || 'unknown',
        tbl.unit ? `Đơn vị: ${tbl.unit}` : null,
      ].filter(Boolean);
      head.append(make('strong', titleParts.join(' · ')));
      head.append(sourceButton(docId, tbl.page, null, tbl.bbox, `Xem trang ${tbl.page}`));
      card.append(head);

      if ((tbl.warnings || []).length) {
        card.append(make('div', tbl.warnings.join('; '), 'warn-box soft'));
      }

      const grid = tbl.grid || [];
      if (grid.length) {
        const scroll = make('div', '', 'table-scroll');
        const table = document.createElement('table');
        const thead = document.createElement('thead');
        const headTr = document.createElement('tr');
        (grid[0] || []).forEach((cell) => {
          headTr.append(make('th', cell || ''));
        });
        thead.append(headTr);
        table.append(thead);

        const tbody = document.createElement('tbody');
        grid.slice(1).forEach((row) => {
          const tr = document.createElement('tr');
          (row || []).forEach((cell) => {
            tr.append(make('td', cell || ''));
          });
          tbody.append(tr);
        });
        table.append(tbody);
        scroll.append(table);
        card.append(scroll);
      } else {
        card.append(make('small', 'Bảng không có nội dung ô để hiển thị.'));
      }
      container.append(card);
    });
  }

  async function loadExtractedTables(docId) {
    try {
      const payload = await request(`/documents/${encodeURIComponent(docId)}/tables`);
      if (el('docs').value !== docId) return;
      renderExtractedTables(docId, payload.tables || []);
    } catch {
      if (el('docs').value !== docId) return;
      el('tablesCount').textContent = '0 bảng';
      el('extractedTables').replaceChildren(make('small', 'Không tải được danh sách bảng trích xuất.'));
    }
  }

  // ---- Upload & Polling ----
  async function pollJob(jobId) {
    try {
      const j = await request(`/jobs/${encodeURIComponent(jobId)}`);
      if (j.status === 'complete') {
        el('progress').hidden = true;
        el('uploadButton').disabled = false;
        const d = j.result;
        el('status').textContent = `Đã đọc ${d.pages} trang, ${d.statement_rows || 0} dòng bảng, ${d.facts} fact.`;
        await refreshDocs(d.document_id);
        await refreshHealth();
        return;
      }
      if (['failed', 'interrupted'].includes(j.status)) throw Error(j.error);
      el('status').textContent = j.total_pages ? `Đang đọc trang ${j.completed_pages}/${j.total_pages}…` : 'Đang xử lý…';
      if (j.total_pages) {
        el('progress').max = j.total_pages;
        el('progress').value = j.completed_pages;
      }
      setTimeout(() => pollJob(jobId), 1200);
    } catch (e) {
      el('status').textContent = e.message;
      el('uploadButton').disabled = false;
      el('progress').hidden = true;
      refreshHealth();
    }
  }

  el('upload').onsubmit = async (e) => {
    e.preventDefault();
    el('uploadButton').disabled = true;
    el('status').textContent = 'Đang tải lên…';
    el('progress').hidden = false;
    el('progress').removeAttribute('value');
    try {
      const f = new FormData(e.target);
      for (const k of ['ticker', 'year']) if (!f.get(k)) f.delete(k);
      f.set('background', 'true');
      const d = await request('/ingest', { method: 'POST', body: f });
      pollJob(d.job_id);
    } catch (err) {
      el('status').textContent = err.message;
      el('uploadButton').disabled = false;
      el('progress').hidden = true;
    }
  };

  // ---- QA Ask & Clickable Citations ----
  document.querySelectorAll('[data-q]').forEach((b) => {
    b.onclick = () => {
      el('question').value = b.dataset.q;
    };
  });

  function renderRichAnswer(container, text, evidence, docId) {
    container.replaceChildren();
    const parts = text.split(/(\[\d+\])/g);
    for (const part of parts) {
      const m = part.match(/^\[(\d+)\]$/);
      if (m) {
        const idx = Number(m[1]) - 1;
        const ev = evidence[idx];
        if (ev) {
          const btn = make('button', part, 'cite-btn');
          btn.type = 'button';
          btn.title = `Mở trang ${ev.page}`;
          const citeFactId = (ev.graph_facts || []).length === 1 ? ev.graph_facts[0].id : null;
          btn.onclick = () => openSourcePage(ev.document_id || docId, ev.page, ev.chunk_id, ev.bbox, citeFactId);
          container.append(btn);
          continue;
        }
      }
      container.append(document.createTextNode(part));
    }
  }

  function renderChatHistory(docId) {
    const feed = el('chatHistory');
    feed.replaceChildren();
    const items = chatHistoryByDoc.get(docId) || [];
    for (const item of items.slice().reverse()) {
      const card = make('div', '', 'chat-msg');
      card.append(make('div', `Hỏi: ${item.question}`, 'chat-q'));
      const ans = make('div', '', 'answer-text');
      renderRichAnswer(ans, item.response.answer, item.response.evidence || [], docId);
      card.append(ans);
      feed.append(card);
    }
  }

  el('ask').onclick = async () => {
    const reportId = el('docs').value;
    const isAllMode = reportId === ALL_DOCS_VALUE;
    if (!reportId) {
      el('answer').textContent = 'Hãy nạp hoặc chọn một báo cáo.';
      return;
    }
    const qText = el('question').value.trim();
    if (!qText) return;

    el('ask').disabled = true;
    el('answer').textContent = isAllMode
      ? `Đang quét và đối chiếu ${docs.length} báo cáo…`
      : 'Đang đối chiếu dữ kiện và bằng chứng…';
    el('mode').textContent = '';
    el('trace').hidden = true;
    el('evidence').replaceChildren();
    el('warnings').replaceChildren();

    try {
      const d = await request('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: qText,
          document_id: isAllMode ? null : reportId,
          use_llm: Boolean(el('useColab').checked),
        }),
      });
      if (el('docs').value !== reportId) return;

      renderRichAnswer(el('answer'), d.answer, d.evidence || [], reportId);
      const hasColabFallbackWarn = (d.warnings || []).some((w) =>
        /colab.*(?:bận|đang xử lý|không khả dụng|bằng chứng gốc|trả về bằng chứng)/i.test(w)
      );
      const statusMap = {
        answered: d.mode === 'llm' ? 'Colab GPU có trích dẫn' : 'Đã trả lời từ dữ kiện',
        evidence_only: hasColabFallbackWarn ? 'Bằng chứng gốc (Colab fallback)' : 'Chỉ có đoạn liên quan',
        needs_clarification: 'Cần làm rõ câu hỏi',
        insufficient_evidence: 'Chưa đủ bằng chứng',
        insufficient_data: 'Không đủ dữ liệu trong báo cáo',
      };
      el('mode').textContent = statusMap[d.answer_status] || d.mode;
      const badgeCls =
        d.answer_status === 'answered'
          ? 'ok'
          : d.answer_status === 'insufficient_data'
          ? 'err'
          : 'warn';
      el('mode').className = `badge ${badgeCls}`;

      el('trace').hidden = !(d.steps || []).length;
      el('traceText').textContent = `${(d.steps || []).map((s, i) => `${i + 1}. ${s}`).join('\n')}\nMã xử lý: ${d.reason_code || d.mode}`;

      for (const w of d.warnings || []) {
        const isColabSoft = /colab.*(?:bận|đang xử lý|không khả dụng|bằng chứng gốc|trả về bằng chứng)/i.test(w);
        const text = isColabSoft ? `Lưu ý Colab GPU: ${w}` : w;
        el('warnings').append(make('div', text, isColabSoft ? 'warn-box soft' : 'warn-box'));
      }

      (d.evidence || []).forEach((v, i) => {
        const box = make('div', '', 'evidence-item');
        const head = make('div', '', 'row');
        head.style.justifyContent = 'space-between';
        const evDoc = docs.find((x) => x.id === v.document_id);
        const tickerTag = evDoc?.ticker ? `${evDoc.ticker} · ` : '';
        head.append(make('strong', `[${i + 1}] ${tickerTag}Trang ${v.page} · ${v.extraction_method || 'text'}`));
        if (v.document_id) {
          const evFactId = (v.graph_facts || []).length === 1 ? v.graph_facts[0].id : null;
          head.append(sourceButton(v.document_id, v.page, v.chunk_id, v.bbox, 'Xem trên PDF', evFactId));
        }
        box.append(head, make('pre', v.text));
        el('evidence').append(box);
      });

      if ((d.evidence || []).length && d.evidence[0].document_id) {
        const firstFactId = (d.evidence[0].graph_facts || []).length === 1 ? d.evidence[0].graph_facts[0].id : null;
        openSourcePage(d.evidence[0].document_id, d.evidence[0].page, d.evidence[0].chunk_id, d.evidence[0].bbox, firstFactId);
      }

      const hist = chatHistoryByDoc.get(reportId) || [];
      hist.push({ question: qText, response: d });
      chatHistoryByDoc.set(reportId, hist.slice(-15));
      renderChatHistory(reportId);
    } catch (err) {
      el('answer').textContent = err.message;
    } finally {
      el('ask').disabled = false;
    }
  };

  // ---- Calculator & Report Comparison ----
  el('calc').onclick = async () => {
    try {
      const d = await request('/calculate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          operation: el('operation').value,
          left_fact_id: el('left').value,
          right_fact_id: el('right').value,
        }),
      });
      el('result').textContent = `${d.formula} = ${d.value} ${d.unit}`;
    } catch (err) {
      el('result').textContent = err.message;
    }
  };

  el('cmpBtn').onclick = async () => {
    const sel = el('cmpMetric');
    const opt = sel.options[sel.selectedIndex];
    const [statement, metricCode] = sel.value.split(':');
    const canonicalMetric = opt?.dataset?.canonical || null;
    try {
      const d = await request('/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          left_document_id: el('cmpLeft').value,
          right_document_id: el('cmpRight').value,
          statement,
          metric_code: metricCode,
          operation: el('cmpOp').value,
          canonical_metric: canonicalMetric,
        }),
      });
      el('cmpResult').textContent = `${d.formula} = ${fmtNum(Number(d.value))} ${d.unit}`;
    } catch (err) {
      el('cmpResult').textContent = err.message;
    }
  };

  // ---- Interactive Canvas Knowledge Graph ----
  const GRAPH_CANVAS_HEIGHT = 520;
  const GRAPH_KIND_ORDER = ['Report', 'Company', 'Period', 'Metric', 'Fact', 'Chunk'];
  const GRAPH_COLORS = {
    Report: '#0b6e75',
    Company: '#e66a15',
    Period: '#0284c7',
    Metric: '#7c3aed',
    Fact: '#16a34a',
    Chunk: '#64748b',
  };

  function graphNodeLabel(n, maxLen = 24) {
    if (!n) return '';
    let raw = n.name || n.metric || n.ticker || (n.year ? String(n.year) : '') || n.id || '';
    if (n.kind === 'Fact' && n.metric) {
      raw = n.metric_code ? `${n.metric_code}: ${n.metric}` : n.metric;
    } else if (n.kind === 'Chunk') {
      raw = n.note_ref ? `Note ${n.note_ref} (tr.${n.page || '?'})` : `Trang ${n.page || '?'}`;
    } else if (n.kind === 'Period' && n.year) {
      raw = `Năm ${n.year}`;
    }
    raw = String(raw);
    return raw.length > maxLen ? `${raw.slice(0, maxLen - 1)}…` : raw;
  }

  function graphNodeRadius(n) {
    if (n.kind === 'Report') return 14;
    if (n.kind === 'Company' || n.kind === 'Period') return 11;
    if (n.kind === 'Metric') return 9;
    if (n.kind === 'Fact') return 6;
    return 5;
  }

  function layoutGraph() {
    const visibleNodes = graphState.nodes.filter((n) => !graphState.hiddenKinds.has(n.kind || 'Chunk'));
    const buckets = { Company: [], Period: [], Report: [], Metric: [], Fact: [], Chunk: [] };
    for (const n of visibleNodes) {
      const k = n.kind || 'Chunk';
      if (!buckets[k]) buckets[k] = [];
      buckets[k].push(n);
    }

    const positions = {};
    let cursorX = 70;
    const targetColHeight = 460;

    // Column 0: Company (upper half) and Period (lower half)
    const hasMetaCol = buckets.Company.length || buckets.Period.length;
    if (hasMetaCol) {
      buckets.Company.forEach((n, idx) => {
        const y = ((idx + 1) / (buckets.Company.length + 1)) * (targetColHeight * 0.45) + 25;
        positions[n.id] = { x: cursorX, y };
      });
      buckets.Period.forEach((n, idx) => {
        const y = targetColHeight * 0.52 + ((idx + 1) / (buckets.Period.length + 1)) * (targetColHeight * 0.45) + 25;
        positions[n.id] = { x: cursorX, y };
      });
      cursorX += 170;
    }

    // Column 1: Report
    if (buckets.Report.length) {
      buckets.Report.forEach((n, idx) => {
        const y = ((idx + 1) / (buckets.Report.length + 1)) * targetColHeight + 30;
        positions[n.id] = { x: cursorX, y };
      });
      cursorX += 190;
    }

    function placeWrappedColumn(items, minGap, colSpacing, startX, extraPadAfter) {
      if (!items.length) return startX;
      const maxPerCol = Math.max(8, Math.floor(targetColHeight / minGap));
      const numCols = Math.ceil(items.length / maxPerCol);
      const perCol = Math.ceil(items.length / numCols);
      items.forEach((n, idx) => {
        const col = Math.floor(idx / perCol);
        const row = idx % perCol;
        const rowsInCol = Math.min(perCol, items.length - col * perCol);
        const colSpan = Math.max(0, (rowsInCol - 1) * minGap);
        const yStart = 30 + (targetColHeight - colSpan) / 2;
        positions[n.id] = {
          x: startX + col * colSpacing,
          y: yStart + row * minGap,
        };
      });
      return startX + (numCols - 1) * colSpacing + extraPadAfter;
    }

    // Column 2: Metric (wider spacing so metric labels stay legible)
    cursorX = placeWrappedColumn(buckets.Metric, 26, 160, cursorX, 175);

    // Order Facts near their linked Metric Y position when available
    const factMetricY = new Map();
    const metricPosById = new Map();
    for (const m of buckets.Metric) {
      if (positions[m.id]) metricPosById.set(m.id, positions[m.id].y);
    }
    for (const e of graphState.edges) {
      if (e.relation === 'MEASURES' && metricPosById.has(e.target)) {
        factMetricY.set(e.source, metricPosById.get(e.target));
      }
    }
    buckets.Fact.sort((a, b) => {
      const ya = factMetricY.has(a.id) ? factMetricY.get(a.id) : 1e9;
      const yb = factMetricY.has(b.id) ? factMetricY.get(b.id) : 1e9;
      if (ya !== yb) return ya - yb;
      return String(a.id).localeCompare(String(b.id));
    });

    // Column 3: Fact
    cursorX = placeWrappedColumn(buckets.Fact, 18, 36, cursorX, 110);

    // Column 4: Chunk
    placeWrappedColumn(buckets.Chunk, 18, 36, cursorX, 80);

    // Compute any unexpected node kinds
    for (const [kind, items] of Object.entries(buckets)) {
      if (GRAPH_KIND_ORDER.includes(kind) || !items.length) continue;
      cursorX = placeWrappedColumn(items, 22, 60, cursorX, 80);
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of visibleNodes) {
      const p = positions[n.id];
      if (!p) continue;
      const padRight = n.kind === 'Metric' || n.kind === 'Report' || n.kind === 'Company' || n.kind === 'Period' ? 120 : 20;
      minX = Math.min(minX, p.x - 24);
      maxX = Math.max(maxX, p.x + padRight);
      minY = Math.min(minY, p.y - 24);
      maxY = Math.max(maxY, p.y + 24);
    }
    graphState.positions = positions;
    graphState.bounds = Number.isFinite(minX) ? { minX, maxX, minY, maxY } : null;
  }

  function fitGraphView() {
    const canvas = el('graphCanvas');
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(400, rect.width || 620);
    const h = GRAPH_CANVAS_HEIGHT;
    const b = graphState.bounds;
    if (!b) {
      graphState.panX = 0;
      graphState.panY = 0;
      graphState.scale = 1;
      return;
    }
    const bw = Math.max(100, b.maxX - b.minX);
    const bh = Math.max(100, b.maxY - b.minY);
    const pad = 28;
    const scale = Math.min(1.6, Math.max(0.3, Math.min((w - pad * 2) / bw, (h - pad * 2) / bh)));
    graphState.scale = scale;
    graphState.panX = (w - bw * scale) / 2 - b.minX * scale;
    graphState.panY = (h - bh * scale) / 2 - b.minY * scale;
  }

  function renderGraphFilters() {
    const container = el('graphFilters');
    if (!container) return;
    container.replaceChildren();
    if (!graphState.nodes.length) return;
    const counts = {};
    for (const n of graphState.nodes) {
      const k = n.kind || 'Chunk';
      counts[k] = (counts[k] || 0) + 1;
    }
    const kinds = [
      ...GRAPH_KIND_ORDER.filter((k) => counts[k]),
      ...Object.keys(counts).filter((k) => !GRAPH_KIND_ORDER.includes(k)).sort(),
    ];
    for (const kind of kinds) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `graph-chip${graphState.hiddenKinds.has(kind) ? ' is-off' : ''}`;
      const dot = document.createElement('span');
      dot.className = 'graph-dot';
      dot.style.background = GRAPH_COLORS[kind] || '#475569';
      chip.append(dot, document.createTextNode(`${kind} (${counts[kind]})`));
      chip.onclick = () => {
        if (graphState.hiddenKinds.has(kind)) {
          graphState.hiddenKinds.delete(kind);
        } else {
          graphState.hiddenKinds.add(kind);
          const selNode = graphState.nodes.find((n) => n.id === graphState.selected);
          if (selNode && (selNode.kind || 'Chunk') === kind) {
            graphState.selected = null;
            el('graphDetail').replaceChildren();
          }
        }
        renderGraphFilters();
        layoutGraph();
        fitGraphView();
        drawGraph();
      };
      container.append(chip);
    }
  }

  function drawGraph() {
    const canvas = el('graphCanvas');
    const ctx = canvas.getContext('2d');
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(400, rect.width || 620);
    const cssH = GRAPH_CANVAS_HEIGHT;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (!graphState.nodes.length) return;

    const visibleNodes = graphState.nodes.filter((n) => !graphState.hiddenKinds.has(n.kind || 'Chunk'));
    const visibleIds = new Set(visibleNodes.map((n) => n.id));
    const visibleEdges = graphState.edges.filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target));

    const selectedId = graphState.selected && visibleIds.has(graphState.selected) ? graphState.selected : null;
    const neighborIds = new Set();
    const connectedEdges = [];
    if (selectedId) {
      neighborIds.add(selectedId);
      for (const e of visibleEdges) {
        if (e.source === selectedId || e.target === selectedId) {
          neighborIds.add(e.source);
          neighborIds.add(e.target);
          connectedEdges.push(e);
        }
      }
    }

    ctx.save();
    ctx.translate(graphState.panX, graphState.panY);
    ctx.scale(graphState.scale, graphState.scale);

    // Base / dimmed edges
    ctx.lineWidth = 1;
    ctx.strokeStyle = selectedId ? 'rgba(148, 163, 184, 0.14)' : 'rgba(148, 163, 184, 0.32)';
    for (const e of visibleEdges) {
      if (selectedId && (e.source === selectedId || e.target === selectedId)) continue;
      const s = graphState.positions[e.source];
      const t = graphState.positions[e.target];
      if (!s || !t) continue;
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      ctx.stroke();
    }

    // Highlighted edges for selected node
    if (selectedId) {
      ctx.strokeStyle = '#0b6e75';
      ctx.lineWidth = 1.8;
      for (const e of connectedEdges) {
        const s = graphState.positions[e.source];
        const t = graphState.positions[e.target];
        if (!s || !t) continue;
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(t.x, t.y);
        ctx.stroke();
      }
    }

    // Nodes
    for (const n of visibleNodes) {
      const p = graphState.positions[n.id];
      if (!p) continue;
      const r = graphNodeRadius(n);
      const isHighlighted = !selectedId || neighborIds.has(n.id);
      ctx.globalAlpha = isHighlighted ? 1 : 0.25;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = GRAPH_COLORS[n.kind] || '#475569';
      ctx.fill();
      if (selectedId === n.id) {
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      const showLabel =
        n.kind === 'Report' ||
        n.kind === 'Metric' ||
        n.kind === 'Company' ||
        n.kind === 'Period' ||
        (selectedId && neighborIds.has(n.id));
      if (showLabel) {
        ctx.fillStyle = '#0f2537';
        ctx.font = selectedId === n.id ? '600 11px system-ui' : '11px system-ui';
        ctx.fillText(graphNodeLabel(n, n.kind === 'Metric' ? 22 : 24), p.x + r + 4, p.y + 4);
      }
    }
    ctx.globalAlpha = 1;

    // Relation badges for selected node edges (capped to avoid clutter)
    if (selectedId && connectedEdges.length <= 25) {
      ctx.font = '10px system-ui';
      connectedEdges.slice(0, 18).forEach((e) => {
        if (!e.relation) return;
        const s = graphState.positions[e.source];
        const t = graphState.positions[e.target];
        if (!s || !t) return;
        const mx = (s.x + t.x) / 2;
        const my = (s.y + t.y) / 2;
        const tw = ctx.measureText(e.relation).width;
        ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.fillRect(mx - tw / 2 - 3, my - 7, tw + 6, 13);
        ctx.fillStyle = '#0b6e75';
        ctx.fillText(e.relation, mx - tw / 2, my + 3);
      });
    }

    ctx.restore();
  }

  function zoomGraphAt(clientX, clientY, factor) {
    if (!graphState.nodes.length) return;
    const rect = el('graphCanvas').getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const nextScale = Math.min(4.0, Math.max(0.3, graphState.scale * factor));
    const worldX = (px - graphState.panX) / graphState.scale;
    const worldY = (py - graphState.panY) / graphState.scale;
    graphState.scale = nextScale;
    graphState.panX = px - worldX * nextScale;
    graphState.panY = py - worldY * nextScale;
    drawGraph();
  }

  async function loadGraph() {
    const id = el('docs').value;
    if (!id || id === ALL_DOCS_VALUE) {
      el('graphInfo').textContent = 'Hãy chọn một báo cáo cụ thể ở danh sách bên trái (không chọn "Tất cả báo cáo") để xem Knowledge Graph.';
      return;
    }
    const loadBtn = el('loadGraphBtn');
    const prevLabel = loadBtn ? loadBtn.textContent : 'Tải đồ thị';
    if (loadBtn) {
      loadBtn.disabled = true;
      loadBtn.textContent = 'Đang tải…';
    }
    el('graphInfo').textContent = 'Đang tải Knowledge Graph…';
    try {
      const g = await request(`/documents/${encodeURIComponent(id)}/graph?limit=250`);
      graphState = {
        ...graphState,
        nodes: g.nodes,
        edges: g.edges,
        positions: {},
        bounds: null,
        hiddenKinds: new Set(),
        panX: 0,
        panY: 0,
        scale: 1,
        selected: null,
      };
      el('graphDetail').replaceChildren();
      renderGraphFilters();
      layoutGraph();
      fitGraphView();
      const truncNote = g.truncated ? ' (ưu tiên khung tri thức & fact đã liên kết)' : '';
      el('graphInfo').textContent = `${g.nodes.length}/${g.total_nodes} node · ${g.edges.length} cạnh${truncNote} — kéo để di chuyển, cuộn để zoom, bấm chip để ẩn/hiện lớp, bấm node để xem chi tiết.`;
      drawGraph();
    } finally {
      if (loadBtn) {
        loadBtn.disabled = false;
        loadBtn.textContent = prevLabel;
      }
    }
  }

  el('loadGraphBtn').onclick = () => loadGraph().catch((e) => (el('graphInfo').textContent = e.message));
  el('graphZoomInBtn')?.addEventListener('click', () => {
    const rect = el('graphCanvas').getBoundingClientRect();
    zoomGraphAt(rect.left + rect.width / 2, rect.top + rect.height / 2, 1.25);
  });
  el('graphZoomOutBtn')?.addEventListener('click', () => {
    const rect = el('graphCanvas').getBoundingClientRect();
    zoomGraphAt(rect.left + rect.width / 2, rect.top + rect.height / 2, 0.8);
  });
  el('graphResetBtn')?.addEventListener('click', () => {
    if (!graphState.nodes.length) return;
    fitGraphView();
    drawGraph();
  });

  el('graphCanvas').addEventListener('wheel', (ev) => {
    if (!graphState.nodes.length) return;
    ev.preventDefault();
    zoomGraphAt(ev.clientX, ev.clientY, ev.deltaY < 0 ? 1.15 : 0.87);
  }, { passive: false });

  el('graphCanvas').addEventListener('mousedown', (ev) => {
    graphState.dragging = true;
    graphState.dragMoved = false;
    graphState.lastX = ev.clientX;
    graphState.lastY = ev.clientY;
  });
  window.addEventListener('mouseup', () => {
    graphState.dragging = false;
  });
  window.addEventListener('mousemove', (ev) => {
    if (!graphState.dragging) return;
    const dx = ev.clientX - graphState.lastX;
    const dy = ev.clientY - graphState.lastY;
    if (Math.hypot(dx, dy) > 2) graphState.dragMoved = true;
    graphState.panX += dx;
    graphState.panY += dy;
    graphState.lastX = ev.clientX;
    graphState.lastY = ev.clientY;
    drawGraph();
  });
  el('graphCanvas').addEventListener('click', (ev) => {
    if (graphState.dragMoved) {
      graphState.dragMoved = false;
      return;
    }
    const rect = el('graphCanvas').getBoundingClientRect();
    const cx = (ev.clientX - rect.left - graphState.panX) / graphState.scale;
    const cy = (ev.clientY - rect.top - graphState.panY) / graphState.scale;
    let best = null;
    let bestDist = 18 / Math.max(0.5, graphState.scale);
    for (const n of graphState.nodes) {
      if (graphState.hiddenKinds.has(n.kind || 'Chunk')) continue;
      const p = graphState.positions[n.id];
      if (!p) continue;
      const dist = Math.hypot(p.x - cx, p.y - cy);
      if (dist < bestDist) {
        best = n;
        bestDist = dist;
      }
    }
    const detail = el('graphDetail');
    detail.replaceChildren();
    if (!best) {
      if (graphState.selected) {
        graphState.selected = null;
        drawGraph();
      }
      return;
    }
    graphState.selected = best.id;
    drawGraph();
    const card = document.createElement('div');
    card.className = 'graph-detail-card';
    card.append(make('strong', `${best.kind}: ${best.name || best.metric || best.ticker || (best.year ? `Năm ${best.year}` : '') || best.id}`));
    if (best.raw_value) {
      card.append(make('p', `Giá trị: ${best.raw_value} ${best.unit || ''} (${best.period_label || ''})`));
    }
    if (best.quality) {
      card.append(make('p', `Chất lượng: ${best.quality}${best.note_ref ? ` · Thuyết minh: ${best.note_ref}` : ''}`));
    }
    if (best.text) card.append(make('pre', best.text.slice(0, 320), 'status-pre'));

    const nodeById = new Map(graphState.nodes.map((n) => [n.id, n]));
    const rels = graphState.edges.filter((e) => e.source === best.id || e.target === best.id).slice(0, 8);
    if (rels.length) {
      const ul = document.createElement('ul');
      ul.className = 'graph-rel-list';
      rels.forEach((e) => {
        const isOut = e.source === best.id;
        const other = nodeById.get(isOut ? e.target : e.source);
        const otherLabel = other ? `${other.kind}: ${graphNodeLabel(other, 32)}` : (isOut ? e.target : e.source);
        const text = isOut ? `${e.relation || 'LINK'} → ${otherLabel}` : `← ${e.relation || 'LINK'} từ ${otherLabel}`;
        ul.append(make('li', text));
      });
      card.append(ul);
    }
    if (best.page && el('docs').value) {
      const btn = sourceButton(el('docs').value, best.page, best.chunk_id || best.id, best.bbox, `Mở trang ${best.page}`);
      btn.style.marginTop = '8px';
      card.append(btn);
    }
    detail.append(card);
  });

  // Boot
  refreshHealth();
  refreshDocs().catch((e) => (el('status').textContent = e.message));
})();
