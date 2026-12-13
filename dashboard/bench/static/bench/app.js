(function () {
    "use strict";

    // `precision` and `runtime` are both offered because they answer different
    // questions: 4bit (MLX) and q4_k_m (GGUF) share a precision but not a
    // runtime, and the two differ by ~1.8x on decode.
    const FILTER_DIMS = [
        "machine", "engine", "temp", "version", "arch", "quant", "precision", "runtime", "date",
    ];
    const SIZE_ORDER = ["short", "1000tok", "4000tok", "16000tok"];
    const TABS = ["conclusions", "config", "quality", "speed", "concurrency", "mail", "table", "archive"];
    // The three New Mac tabs became sections of one archive tab once the
    // machine was chosen; old links still land there.
    const LEGACY_TABS = { candidates: "archive", vstoday: "archive", vsclaude: "archive" };
    // The "Today" machine on the New Mac tabs. Now that results come from the
    // new machine too, only the old one's rows belong in that column.
    const TODAY_MACHINE = "M1 Max 64 GB";
    const PALETTE = [
        "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
        "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
        "#0d9488", "#c026d3", "#ca8a04", "#059669", "#e11d48",
        "#1e3a8a", "#7f1d1d", "#14532d", "#78350f", "#581c87",
        "#164e63", "#831843", "#365314", "#7c2d12", "#312e81",
    ];

    // Measures offered on the quality tab's Y axis. Quality is scored once per
    // model, not per prompt size, so it has no place on the speed tab.
    const QUALITY_SPEED_MEASURES = ["gen_tps", "prefill_tps", "total_s", "tokens_per_wh"];
    // The only speed measures published for the machines under consideration.
    const NEW_MAC_SPEED = ["gen_tps", "prefill_tps"];
    // Rates start at zero: a non-zero origin exaggerates gaps.
    const RATE_MEASURES = ["gen_tps", "prefill_tps", "tokens_per_wh"];

    // Same colours as `plot-quality-speed`: by architecture, with Apple's model
    // on its own since it is neither of the other two.
    const ARCH_GROUPS = [
        { key: "moe", label: "MoE", color: "#2b7bba" },
        { key: "dense", label: "Dense", color: "#c1452e" },
        { key: "apple", label: "Apple on-device", color: "#5b9e4a" },
    ];

    const TABLE_COLUMNS = [
        "date", "machine", "engine", "temp", "variant", "version", "arch", "quant", "precision", "runtime", "size",
        "prompt_tokens", "completion_tokens", "gen_tps", "prefill_tps",
        "ttft", "total_s", "quality_mode", "quality_pct", "quality_gsm8k", "quality_mmlu", "quality_code", "quality_code_16k",
        "ttft_spread", "watts", "tokens_per_wh",
    ];
    const TEXT_COLUMNS = new Set([
        "date", "machine", "engine", "temp", "variant", "version", "arch", "quant", "precision", "runtime", "size", "quality_mode",
    ]);

    // A quality score from anything but no-think was measured differently --
    // gpt-oss cannot stop reasoning and runs at low effort -- so it is named
    // wherever the score appears.
    function modeNote(row) {
        const mode = row.quality_mode;
        return mode && mode !== "no-think" ? ` (${mode.replace("effort-", "")} reasoning)` : "";
    }

    // Everything a viewer can select, with its default. All of it round-trips
    // through the URL, so any view can be bookmarked or linked.
    const VIEW_DEFAULTS = {
        tab: "conclusions",
        // conclusions tab: "cards" or "report"
        cLayout: "cards",
        // concurrency tab
        ccSeries: "",
        ccSlots: "",
        ccMeasure: "agg_tps",
        ccSize: "",
        // quality tab
        qSize: "4000tok",
        qSpeed: "gen_tps",
        qQuality: "quality_pct",
        // speed tab
        measure: "gen_tps",
        seriesBy: "variant",
        logY: false,
        compareSize: "4000tok",
        // new-mac tabs
        tSpeed: "gen_tps",
        tSize: "16000tok",
        cSpeed: "gen_tps",
        // table tab
        sortKey: "date",
        // Newest first: the current machine's rows, not August's, are what a visitor wants.
        sortAsc: false,
    };

    const state = {
        rows: [],
        meta: null,
        filters: {},       // dim -> Set of active values
        ...VIEW_DEFAULTS,
    };

    const colorCache = new Map();
    function colorFor(key) {
        if (!colorCache.has(key)) {
            colorCache.set(key, PALETTE[colorCache.size % PALETTE.length]);
        }
        return colorCache.get(key);
    }

    function fmt(v) {
        if (v === null || v === undefined) return "–";
        if (typeof v === "number") {
            return Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
        }
        return String(v);
    }

    function isNum(v) {
        return typeof v === "number" && Number.isFinite(v);
    }

    // "short" first, then by token count: 1000tok, 4000tok, 16000tok, 32000tok ...
    function sizeIndex(size) {
        if (size === "short") return 0;
        const n = parseInt(size, 10);
        return Number.isFinite(n) ? n : Number.MAX_SAFE_INTEGER;
    }

    function mean(values) {
        return values.reduce((a, b) => a + b, 0) / values.length;
    }

    function measureLabel(key) {
        const m = state.meta.measures.find((m) => m.key === key);
        return m ? m.label : key;
    }

    function cssVar(name) {
        return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    // ---- URL state -----------------------------------------------------

    const URL_KEYS = ["tab", "cLayout", "ccSeries", "ccSlots", "ccMeasure", "ccSize", "qSize", "qSpeed", "qQuality", "measure", "seriesBy", "compareSize", "tSpeed", "tSize", "cSpeed"];

    // Rebuilds the whole view from the URL, falling back to defaults for
    // anything it does not mention -- so Back to a URL without a parameter
    // really does return that selection to its default.
    function readStateFromURL() {
        const params = new URLSearchParams(window.location.search);
        Object.assign(state, VIEW_DEFAULTS);
        for (const key of URL_KEYS) {
            if (params.get(key)) state[key] = params.get(key);
        }
        state.logY = params.get("logY") === "1";
        if (params.get("sort")) state.sortKey = params.get("sort");
        state.sortAsc = params.get("asc") === "1";
        if (LEGACY_TABS[state.tab]) state.tab = LEGACY_TABS[state.tab];
        if (!TABS.includes(state.tab)) state.tab = VIEW_DEFAULTS.tab;
        if (!TABLE_COLUMNS.includes(state.sortKey)) state.sortKey = VIEW_DEFAULTS.sortKey;

        for (const dim of FILTER_DIMS) {
            const v = params.get(dim);
            state.filters[dim] = v === null
                ? defaultFilter(dim)
                : new Set(v ? v.split(",") : []);
        }
        const sizes = state.meta.size || [];
        const fallbackSize = sizes.includes("4000tok") ? "4000tok" : sizes[0];
        if (!sizes.includes(state.qSize)) state.qSize = fallbackSize;
        if (!sizes.includes(state.compareSize)) state.compareSize = fallbackSize;
        if (!sizes.includes(state.tSize)) state.tSize = fallbackSize;
    }

    // The default view shows only the most recent machine: older machines' rows stay in
    // the data (tick them to compare) but the current setup is what a visitor came for.
    function latestMachine() {
        let best = null;
        for (const r of state.rows) {
            if (!best || r.date > best.date) best = r;
        }
        return best ? best.machine : null;
    }

    function defaultFilter(dim) {
        const all = state.meta[dim] || [];
        if (dim === "machine") {
            const latest = latestMachine();
            if (latest && all.includes(latest)) return new Set([latest]);
        }
        return new Set(all);
    }

    function sameSet(a, b) {
        return a.size === b.size && [...a].every((v) => b.has(v));
    }

    // Only non-default selections are written, which keeps shared links short.
    // Each change is a new history entry, so Back steps through views.
    function writeStateToURL(push) {
        const params = new URLSearchParams();
        for (const key of URL_KEYS) {
            if (state[key] !== VIEW_DEFAULTS[key]) params.set(key, state[key]);
        }
        if (state.logY) params.set("logY", "1");
        if (state.sortKey !== VIEW_DEFAULTS.sortKey) params.set("sort", state.sortKey);
        if (state.sortAsc) params.set("asc", "1");
        for (const dim of FILTER_DIMS) {
            const active = state.filters[dim];
            if (active && !sameSet(active, defaultFilter(dim))) {
                params.set(dim, Array.from(active).join(","));
            }
        }
        // Commas are legal in a query string; leaving them unescaped keeps
        // filter lists readable in a shared link.
        const qs = params.toString().replace(/%2C/g, ",");
        const url = qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
        if (url === window.location.pathname + window.location.search) return;
        if (push) window.history.pushState(null, "", url);
        else window.history.replaceState(null, "", url);
    }

    // ---- data load -------------------------------------------------------

    async function loadData() {
        const [metaResp, rowsResp, newMacResp, optionsResp, concResp, mailResp] = await Promise.all([
            fetch("/api/meta/"),
            fetch("/api/rows/"),
            fetch("/api/new-mac/"),
            fetch("/api/options/"),
            fetch("/api/concurrency/"),
            fetch("/api/mail-quality/"),
        ]);
        state.conc = (await concResp.json()).rows;
        state.mail = await mailResp.json();
        state.meta = await metaResp.json();
        state.rows = (await rowsResp.json()).rows;
        state.newMac = await newMacResp.json();
        state.options = await optionsResp.json();
        readStateFromURL();
    }

    // ---- tabs --------------------------------------------------------------

    function setupTabs() {
        document.querySelectorAll(".tab").forEach((btn) => {
            btn.onclick = () => {
                state.tab = btn.dataset.tab;
                renderAll();
            };
        });
    }

    function showActiveTab() {
        document.querySelectorAll(".tab").forEach((btn) => {
            const active = btn.dataset.tab === state.tab;
            btn.classList.toggle("active", active);
            btn.setAttribute("aria-selected", String(active));
        });
        for (const tab of TABS) {
            document.getElementById(`tab-${tab}`).hidden = tab !== state.tab;
        }
    }

    // ---- filter sidebar ----------------------------------------------

    function renderFilters() {
        const container = document.getElementById("filters");
        container.innerHTML = "";
        for (const dim of FILTER_DIMS) {
            const values = state.meta[dim] || [];
            const group = document.createElement("div");
            group.className = "filter-group";

            const h3 = document.createElement("h3");
            h3.textContent = dim;
            group.appendChild(h3);

            const allNone = document.createElement("div");
            allNone.className = "all-none";
            const allBtn = document.createElement("button");
            allBtn.textContent = "all";
            allBtn.onclick = () => {
                state.filters[dim] = new Set(values);
                onFiltersChanged();
            };
            const noneBtn = document.createElement("button");
            noneBtn.textContent = "none";
            noneBtn.onclick = () => {
                state.filters[dim] = new Set();
                onFiltersChanged();
            };
            allNone.appendChild(allBtn);
            allNone.appendChild(document.createTextNode(" / "));
            allNone.appendChild(noneBtn);
            group.appendChild(allNone);

            for (const value of values) {
                const label = document.createElement("label");
                const input = document.createElement("input");
                input.type = "checkbox";
                input.checked = state.filters[dim].has(value);
                input.onchange = () => {
                    if (input.checked) state.filters[dim].add(value);
                    else state.filters[dim].delete(value);
                    onFiltersChanged();
                };
                label.appendChild(input);
                label.appendChild(document.createTextNode(value));
                group.appendChild(label);
            }
            container.appendChild(group);
        }
    }

    function filteredRows() {
        return state.rows.filter((row) =>
            FILTER_DIMS.every((dim) => state.filters[dim].has(row[dim]))
        );
    }

    function onFiltersChanged() {
        renderFilters();
        renderAll();
    }

    // ---- controls ----------------------------------------------------

    function fillSelect(id, options, current) {
        const sel = document.getElementById(id);
        sel.innerHTML = "";
        for (const { value, label } of options) {
            const opt = document.createElement("option");
            opt.value = value;
            opt.textContent = label;
            sel.appendChild(opt);
        }
        sel.value = current;
        return sel;
    }

    function bindSelect(sel, key) {
        // A bookmark can carry a value the control no longer offers (e.g. a
        // quality measure on the speed tab); fall back to the first option.
        const values = Array.from(sel.options, (o) => o.value);
        if (!values.includes(state[key]) && values.length) state[key] = values[0];
        sel.value = state[key];
        sel.onchange = () => {
            state[key] = sel.value;
            renderAll();
        };
    }

    function renderControls() {
        const measures = state.meta.measures;
        const sizeOptions = (state.meta.size || []).map((s) => ({ value: s, label: s }));
        const asOptions = (list) => list.map((m) => ({ value: m.key, label: m.label }));

        bindSelect(fillSelect("qSize", sizeOptions, state.qSize), "qSize");
        bindSelect(fillSelect("qSpeed",
            asOptions(measures.filter((m) => QUALITY_SPEED_MEASURES.includes(m.key))),
            state.qSpeed), "qSpeed");
        bindSelect(fillSelect("qQuality",
            asOptions(measures.filter((m) => m.key.startsWith("quality_"))),
            state.qQuality), "qQuality");

        const newMacSpeed = asOptions(measures.filter((m) => NEW_MAC_SPEED.includes(m.key)));
        bindSelect(fillSelect("tSpeed", newMacSpeed, state.tSpeed), "tSpeed");
        bindSelect(fillSelect("tSize", sizeOptions, state.tSize), "tSize");
        bindSelect(fillSelect("cSpeed", newMacSpeed, state.cSpeed), "cSpeed");

        bindSelect(fillSelect("measure",
            asOptions(measures.filter((m) => !m.key.startsWith("quality_"))),
            state.measure), "measure");
        bindSelect(document.getElementById("seriesBy"), "seriesBy");
        bindSelect(fillSelect("compareSize", sizeOptions, state.compareSize), "compareSize");

        const logYBox = document.getElementById("logY");
        logYBox.checked = state.logY;
        logYBox.onchange = () => {
            state.logY = logYBox.checked;
            renderAll();
        };
    }

    // ---- charts ---------------------------------------------------------

    const charts = {};

    function drawChart(id, config) {
        if (charts[id]) charts[id].destroy();
        charts[id] = new Chart(document.getElementById(id).getContext("2d"), config);
    }

    function applyThemeDefaults() {
        Chart.defaults.color = cssVar("--muted") || "#666";
        Chart.defaults.borderColor = cssVar("--border") || "#e5e7eb";
        Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    }

    // ---- quality vs speed tab ----------------------------------------------
    //
    // Adapted from `plot-quality-speed`: one point per variant, speed on X,
    // quality on Y with its 95% interval as a vertical bar. Axes are swapped
    // from the SVG so the chart runs tall, which suits a document column. The
    // interesting region is the top right -- fast *and* correct.

    function archGroup(row) {
        return row.family === "apple" ? "apple" : row.arch;
    }

    // The machine and engine join the label once results span more than one.
    function shortLabel(row) {
        let name = row.family === "apple" ? "Apple on-device" : String(row.variant).replace(/^qwen(?=\d\.\d)/, "");
        const varies = (dim) => (state.view && state.view[dim] ? state.view[dim].size : (state.meta[dim] || []).length) > 1;
        if (varies("engine")) name += ` / ${row.engine}`;
        if (varies("temp")) name += ` T=${row.temp}`;
        if (varies("machine")) name += ` on ${row.machine}`;
        return name;
    }

    // A variant measured on two machines, or under two engines, is two
    // series, never one.
    function variantKey(row) {
        return `${row.variant}\u0000${row.machine}\u0000${row.engine}\u0000${row.temp}`;
    }

    // The composite's interval and item count predate the per-task ones and
    // keep their original names.
    function qualityFields(key) {
        if (key === "quality_pct") {
            return {
                low: "quality_ci_low", high: "quality_ci_high",
                n: "quality_n", pending: "quality_pending",
            };
        }
        return {
            low: `${key}_ci_low`, high: `${key}_ci_high`,
            n: `${key}_n`, pending: `${key}_pending`,
        };
    }

    function qualityPoints(rows) {
        const speedKey = state.qSpeed;
        const qualityKey = state.qQuality;
        const byVariant = new Map();
        for (const row of rows) {
            if (row.size !== state.qSize) continue;
            if (!isNum(row[speedKey]) || !isNum(row[qualityKey])) continue;
            if (!byVariant.has(variantKey(row))) byVariant.set(variantKey(row), []);
            byVariant.get(variantKey(row)).push(row);
        }

        const points = [];
        for (const variantRows of byVariant.values()) {
            // A variant re-measured on a later date supersedes the older run,
            // matching how quality scores are joined in the loader.
            const latest = variantRows.map((r) => r.date).sort().pop();
            const current = variantRows.filter((r) => r.date === latest);
            const row = current[0];
            const ci = qualityFields(qualityKey);
            const withCI = isNum(row[ci.low]) && isNum(row[ci.high]);
            points.push({
                x: mean(current.map((r) => r[speedKey])),
                y: row[qualityKey],
                lo: withCI ? row[ci.low] : null,
                hi: withCI ? row[ci.high] : null,
                n: row[ci.n],
                // A score whose run is still regenerating answers under a
                // raised budget can only go up; drawn hollow and labelled so
                // it is not read as a finished measurement.
                pending: row[ci.pending] || 0,
                label: shortLabel(row) + modeNote(row) + (row[ci.pending] ? " (partial)" : ""),
                group: archGroup(row),
                rows: current,
            });
        }
        return points;
    }

    // Draws the confidence bars under the points and a label beside each one.
    const qualityDecorations = {
        id: "qualityDecorations",
        beforeDatasetsDraw(chart) {
            const { ctx, scales: { x, y } } = chart;
            ctx.save();
            ctx.lineWidth = 1.5;
            ctx.globalAlpha = 0.45;
            chart.data.datasets.forEach((ds, i) => {
                if (!chart.isDatasetVisible(i)) return;
                // borderColor, not backgroundColor: the latter is a per-point
                // array so partial runs can be drawn hollow.
                ctx.strokeStyle = ds.borderColor;
                for (const p of ds.data) {
                    if (p.lo === null) continue;
                    const px = x.getPixelForValue(p.x);
                    const y0 = y.getPixelForValue(p.lo);
                    const y1 = y.getPixelForValue(p.hi);
                    ctx.beginPath();
                    ctx.moveTo(px, y0); ctx.lineTo(px, y1);
                    ctx.moveTo(px - 4, y0); ctx.lineTo(px + 4, y0);
                    ctx.moveTo(px - 4, y1); ctx.lineTo(px + 4, y1);
                    ctx.stroke();
                }
            });
            ctx.restore();
        },
        afterDatasetsDraw(chart) {
            const { ctx, chartArea, scales: { x, y } } = chart;
            const points = [];
            chart.data.datasets.forEach((ds, i) => {
                if (chart.isDatasetVisible(i)) points.push(...ds.data);
            });
            ctx.save();
            ctx.font = `12px ${Chart.defaults.font.family}`;
            ctx.fillStyle = cssVar("--fg") || "#222";
            ctx.textBaseline = "alphabetic";
            placeLabels(ctx, points, x, y, chartArea).forEach(({ text, lx, ly }) => {
                ctx.fillText(text, lx, ly);
            });
            ctx.restore();
        },
    };

    // Greedy placement, after `plot-quality-speed`. Every point and its
    // confidence bar are obstacles from the start, so a label never sits on
    // the interval it annotates. Candidates run right of the point, then left,
    // then above and below at growing distances, clamped inside the plot; the
    // first that touches nothing wins, and if every one touches something the
    // least-overlapping is used. Highest-quality points are placed first --
    // they are the ones the chart is mostly about.
    function placeLabels(ctx, points, x, y, area) {
        const placed = [];
        for (const p of points) {
            const px = x.getPixelForValue(p.x);
            const py = y.getPixelForValue(p.y);
            placed.push([px - 7, py - 7, px + 7, py + 7]);
            if (p.lo !== null) {
                placed.push([px - 5, y.getPixelForValue(p.hi), px + 5, y.getPixelForValue(p.lo)]);
            }
        }
        const overlap = (a, b) =>
            Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
            * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));

        const out = [];
        for (const p of points.slice().sort((a, b) => b.y - a.y)) {
            const px = x.getPixelForValue(p.x);
            const py = y.getPixelForValue(p.y);
            const w = ctx.measureText(p.label).width;
            const candidates = [];
            for (const dy of [4, -9, 17, -22, 30, -35, 43]) {
                candidates.push([px + 10, py + dy], [px - 10 - w, py + dy]);
            }
            for (const dy of [-12, 24, -25, 37]) candidates.push([px - w / 2, py + dy]);

            let best = null;
            for (const [cx, cy] of candidates) {
                const lx = Math.min(Math.max(cx, area.left + 2), area.right - w - 2);
                const ly = Math.min(Math.max(cy, area.top + 12), area.bottom - 4);
                const box = [lx, ly - 10, lx + w, ly + 3];
                const cost = placed.reduce((sum, o) => sum + overlap(box, o), 0);
                if (!best || cost < best.cost) best = { lx, ly, box, cost };
                if (cost === 0) break;
            }
            placed.push(best.box);
            out.push({ text: p.label, lx: best.lx, ly: best.ly });
        }
        return out;
    }

    // Pad the data range, then snap outward to whole steps, so both ends of
    // the axis land exactly on a tick.
    function niceBounds(lo, hi, padFrac = 0.12) {
        if (hi <= lo) { lo -= 1; hi += 1; }
        const span = hi - lo;
        lo -= span * padFrac;
        hi += span * padFrac;
        const rawStep = (hi - lo) / 5;
        const magnitude = 10 ** Math.floor(Math.log10(rawStep));
        let step = magnitude;
        for (const mult of [1, 2, 2.5, 5, 10]) {
            step = magnitude * mult;
            if (step >= rawStep) break;
        }
        return { min: Math.floor(lo / step) * step, max: Math.ceil(hi / step) * step, step };
    }

    function renderQualityChart(rows) {
        const points = qualityPoints(rows);
        const datasets = ARCH_GROUPS
            .map((g) => ({
                label: g.label,
                data: points.filter((p) => p.group === g.key),
                backgroundColor: points
                    .filter((p) => p.group === g.key)
                    .map((p) => (p.pending ? (cssVar("--bg") || "#fff") : g.color)),
                borderColor: g.color,
                borderWidth: 2,
                pointRadius: 6,
                pointHoverRadius: 8,
            }))
            .filter((ds) => ds.data.length);

        const xs = points.map((p) => p.x);
        const rate = RATE_MEASURES.includes(state.qSpeed);
        const xb = xs.length ? niceBounds(rate ? 0 : Math.min(...xs), Math.max(...xs)) : { min: 0, max: 1, step: 0.2 };
        if (rate) xb.min = 0;
        const ys = points.flatMap((p) => [p.y, p.lo, p.hi]).filter(isNum);
        const yb = ys.length ? niceBounds(Math.min(...ys), Math.max(...ys)) : { min: 0, max: 100, step: 10 };

        const n = Math.max(0, ...points.map((p) => p.n || 0));
        const qualityTitle = measureLabel(state.qQuality) + (n ? ` — ${n} items, measured on this machine` : "");
        const direction = rate ? "Up and to the right is better." : "Up and to the left is better.";

        drawChart("qualityChart", {
            type: "scatter",
            data: { datasets },
            plugins: [qualityDecorations],
            options: {
                responsive: true,
                maintainAspectRatio: false,
                layout: { padding: { right: 8 } },
                scales: {
                    x: {
                        min: Math.max(0, xb.min),
                        max: xb.max,
                        ticks: { stepSize: xb.step },
                        title: { display: true, text: `${measureLabel(state.qSpeed)} @ ${state.qSize}` },
                    },
                    y: {
                        min: Math.max(0, yb.min),
                        max: Math.min(100, yb.max),
                        title: { display: true, text: qualityTitle },
                        ticks: { stepSize: yb.step, callback: (v) => `${v}%` },
                    },
                },
                plugins: {
                    title: {
                        display: true,
                        align: "start",
                        text: `Quality vs ${measureLabel(state.qSpeed).toLowerCase()} — ${state.qSize} prompt`,
                        font: { size: 14, weight: "600" },
                        color: cssVar("--fg"),
                    },
                    subtitle: {
                        display: true,
                        align: "start",
                        text: points.length
                            ? `${direction} Bars are 95% confidence intervals on the quality score.`
                            : "No variants with both a quality score and this speed measure in the current filters.",
                        padding: { bottom: 8 },
                    },
                    legend: { position: "top", align: "start", labels: { usePointStyle: true } },
                    tooltip: {
                        callbacks: {
                            title: (items) => items[0].raw.rows[0].variant,
                            label: (item) => {
                                const p = item.raw;
                                const r = p.rows[0];
                                const lines = [
                                    `${measureLabel(state.qQuality)}: ${p.y.toFixed(1)}%` +
                                        (p.lo !== null ? ` [${p.lo.toFixed(1)}–${p.hi.toFixed(1)}]` : ""),
                                    `${measureLabel(state.qSpeed)}: ${fmt(p.x)}`,
                                    ...(p.n ? [`quality items: ${p.n}`] : []),
                                    ...(p.pending
                                        ? [`partial: ${p.pending} answers still to regenerate`]
                                        : []),
                                    ...(modeNote(r)
                                        ? [`mode: ${r.quality_mode} -- the model cannot turn reasoning off; not the same measurement as no-think`]
                                        : []),
                                    `date: ${r.date}`,
                                ];
                                if (p.rows.length > 1) lines.push(`(mean of ${p.rows.length} rows)`);
                                return lines;
                            },
                        },
                    },
                },
            },
        });
    }

    // ---- New Mac evaluation tabs ---------------------------------------------
    //
    // Everything here is for machines we do not own, so none of it comes from
    // `results/`: figures other people published or estimated, plus our own
    // measurements of today's M1 Max for reference. Quality on the two
    // comparison charts is SWE-bench Pro, the one benchmark with published
    // scores for the local candidates, today's models and Claude alike.
    // Speculative points are drawn hollow; measured ones are filled.

    const MACHINE_COLORS = {
        today: "#2b7bba", ultra256: "#7c3aed", max128: "#0d9488", claude: "#d97706",
    };
    const SPEED_FIELD = { gen_tps: "decode", prefill_tps: "prefill" };
    const FIT_LABELS = { fits: "fits", tight: "tight", no: "does not fit", unverified: "unverified" };

    function newMac() {
        return state.newMac && state.newMac.candidates ? state.newMac : null;
    }

    function escapeHtml(text) {
        return String(text).replace(/[&<>"]/g, (c) =>
            ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    }

    // Click-to-sort state for the two Candidates tables; not kept in the URL.
    const FIT_RANK = { fits: 0, tight: 1, unverified: 2, no: 3 };
    const candSort = {
        fitTable: { key: "name", asc: true },
        newSpeedTable: { key: "name", asc: true },
    };
    const candRows = { fitTable: [], newSpeedTable: [] };

    // Columns the user has switched off, per table, remembered per browser.
    // The first column (the candidate name) is always shown.
    const candHidden = { fitTable: new Set(), newSpeedTable: new Set() };
    // Columns that start switched off. Each is applied once per browser, so a
    // default added later still reaches someone with saved choices, and a
    // column they switch back on stays on.
    const CAND_DEFAULT_HIDDEN = { fitTable: ["ultra256"] };
    let defaultsApplied = {};
    try {
        const saved = JSON.parse(localStorage.getItem("candHiddenCols") || "{}");
        for (const id of Object.keys(candHidden)) candHidden[id] = new Set(saved[id] || []);
        defaultsApplied = JSON.parse(localStorage.getItem("candDefaultsApplied") || "{}");
    } catch (e) { /* storage blocked or unparseable */ }
    for (const [id, keys] of Object.entries(CAND_DEFAULT_HIDDEN)) {
        for (const key of keys) {
            if ((defaultsApplied[id] || []).includes(key)) continue;
            candHidden[id].add(key);
            (defaultsApplied[id] = defaultsApplied[id] || []).push(key);
        }
    }
    saveCandHidden();
    try { localStorage.setItem("candDefaultsApplied", JSON.stringify(defaultsApplied)); } catch (e) { /* storage blocked */ }

    function saveCandHidden() {
        const out = {};
        for (const id of Object.keys(candHidden)) out[id] = [...candHidden[id]];
        try { localStorage.setItem("candHiddenCols", JSON.stringify(out)); } catch (e) { /* storage blocked */ }
    }

    function applyCandColumns(tableId) {
        const table = document.getElementById(tableId);
        const ths = [...table.querySelectorAll("thead th")];
        const off = ths.map((th) => candHidden[tableId].has(th.dataset.key));
        ths.forEach((th, i) => { th.hidden = off[i]; });
        for (const tr of table.querySelectorAll("tbody tr")) {
            [...tr.children].forEach((td, i) => { td.hidden = off[i]; });
        }
    }

    function wireColumnPicker(tableId) {
        const picker = document.querySelector(`.col-picker[data-table="${tableId}"]`);
        if (!picker || picker.dataset.wired) return;
        picker.dataset.wired = "1";
        const ths = [...document.querySelectorAll(`#${tableId} thead th`)].slice(1);
        picker.innerHTML = "<span>Columns</span>" + ths.map((th) =>
            `<label><input type="checkbox" data-key="${th.dataset.key}"` +
            `${candHidden[tableId].has(th.dataset.key) ? "" : " checked"}> ${escapeHtml(th.textContent)}</label>`).join("");
        picker.addEventListener("change", (ev) => {
            const box = ev.target;
            candHidden[tableId][box.checked ? "delete" : "add"](box.dataset.key);
            saveCandHidden();
            applyCandColumns(tableId);
        });
    }

    // Rows are {sort: {key: value}, html}. Missing values always sort last.
    function drawCandTable(tableId) {
        const table = document.getElementById(tableId);
        const { key, asc } = candSort[tableId];
        const rows = candRows[tableId].slice().sort((a, b) => {
            const av = a.sort[key], bv = b.sort[key];
            const aMissing = av === null || av === undefined, bMissing = bv === null || bv === undefined;
            if (aMissing || bMissing) return aMissing === bMissing ? 0 : aMissing ? 1 : -1;
            const cmp = typeof av === "number" ? av - bv : String(av).localeCompare(String(bv));
            return asc ? cmp : -cmp;
        });
        table.querySelector("tbody").innerHTML = rows.map((r) => r.html).join("");
        for (const th of table.querySelectorAll("th")) {
            th.classList.toggle("sorted", th.dataset.key === key);
            th.classList.toggle("asc", th.dataset.key === key && asc);
        }
        applyCandColumns(tableId);
    }

    function wireCandSort(tableId) {
        const table = document.getElementById(tableId);
        if (table.dataset.wired) return;
        table.dataset.wired = "1";
        for (const th of table.querySelectorAll("th")) {
            th.addEventListener("click", () => {
                const st = candSort[tableId];
                if (st.key === th.dataset.key) {
                    st.asc = !st.asc;
                } else {
                    st.key = th.dataset.key;
                    // text columns start A-Z, numeric ones best-first
                    st.asc = th.classList.contains("text");
                }
                drawCandTable(tableId);
            });
        }
    }

    // First tier whose floor the value clears; tiers are listed best-first.
    function tierFor(scale, value) {
        if (!isNum(value)) return null;
        return scale.tiers.find((t) => value >= t.min) || scale.tiers[scale.tiers.length - 1];
    }

    function tierSlug(label) {
        return label.replace(/\s+/g, "-");
    }

    function qualityBadge(nm, c) {
        const tier = tierFor(nm.quality_scale, c.swe_bench_pro);
        if (!tier) {
            return `<span class="q q-unrated" title="No published SWE-bench Pro score">unrated</span>`;
        }
        return `<span class="q q-${tierSlug(tier.label)}" title="SWE-bench Pro ${c.swe_bench_pro}% (published)">` +
            `${tier.label}</span> <span class="why">${c.swe_bench_pro}%</span>`;
    }

    // Decode speed for one candidate on one machine: ours where we ran the model,
    // else the published/estimated figure, else a stand-in machine's figure.
    function candidateSpeed(nm, c, key) {
        if (key === "today") {
            if (!c.today_base) return null;
            const mine = state.rows.filter((r) => r.size === state.tSize && r.machine === TODAY_MACHINE &&
                String(r.variant).split("@")[0] === c.today_base && isNum(r.gen_tps));
            if (!mine.length) return null;
            const best = latestPerVariant(mine).reduce((a, b) => (b.gen_tps > a.gen_tps ? b : a));
            return { decode: best.gen_tps, prefill: best.prefill_tps, kind: "measured",
                     note: `measured here, ${best.variant}, ${state.tSize} prompt` };
        }
        const sp = c.speed[key];
        if (sp && isNum(sp.decode)) return sp;
        const like = nm.machines[key] && nm.machines[key].speed_like;
        const alt = like && c.speed[like];
        if (alt && isNum(alt.decode)) {
            return { ...alt, kind: "estimate", note: `${nm.machines[key].speed_basis}. ${alt.note}` };
        }
        return null;
    }

    function speedBadge(nm, c, key, fit) {
        if (fit.status === "no") return "";
        const sp = candidateSpeed(nm, c, key);
        if (!sp) return ` <span class="spd spd-unknown" title="No decode figure for this machine">speed ?</span>`;
        const tier = tierFor(nm.speed_scale, sp.decode);
        const est = sp.kind === "estimate";
        const prefill = isNum(sp.prefill) ? `, prefill ${fmt(sp.prefill)} tok/s` : "";
        return ` <span class="spd spd-${tierSlug(tier.label)}${est ? " est" : ""}" ` +
            `title="${escapeHtml(`${sp.kind}: ${fmt(sp.decode)} tok/s decode${prefill}. ${sp.note}`)}">` +
            `${tier.label} &middot; ${est ? "~" : ""}${Math.round(sp.decode)} tok/s</span>`;
    }

    function renderCandidatesTab() {
        const nm = newMac();
        if (!nm) return;
        const chip = (f, c, key) => `<span class="fit fit-${f.status}" title="${escapeHtml(f.why)}">` +
            `${FIT_LABELS[f.status]}</span>${speedBadge(nm, c, key, f)}` +
            `<div class="why">${escapeHtml(f.why)}</div>`;
        candRows.fitTable = nm.candidates.map((c) => ({
            sort: {
                name: c.name, max128: FIT_RANK[c.fit.max128.status],
                ultra96: FIT_RANK[c.fit.ultra96.status], ultra256: FIT_RANK[c.fit.ultra256.status],
                today: FIT_RANK[c.fit.today.status],
                swe: c.swe_bench_pro,
            },
            html: `<tr><td class="text name-col">${escapeHtml(c.name)}<div>${qualityBadge(nm, c)}</div></td>` +
                `<td class="text today-col">${chip(c.fit.today, c, "today")}</td>` +
                `<td class="text">${chip(c.fit.max128, c, "max128")}</td>` +
                `<td class="text">${chip(c.fit.ultra96, c, "ultra96")}</td>` +
                `<td class="text">${chip(c.fit.ultra256, c, "ultra256")}</td></tr>`,
        }));
        const m = nm.machines;
        document.getElementById("fitNote").innerHTML =
            `Max-128: ${escapeHtml(m.max128.name)}, ${escapeHtml(m.max128.bandwidth)}, ${escapeHtml(m.max128.gpu)}. ` +
            `Ultra-96: ${escapeHtml(m.ultra96.name)}, same chip as the Ultra-256 with less memory. ` +
            `Ultra-256: ${escapeHtml(m.ultra256.name)}, ${escapeHtml(m.ultra256.bandwidth)}, ${escapeHtml(m.ultra256.gpu)}. ` +
            `Usable for one model: ~${m.max128.usable_gb} GB (Max-128), ~${m.ultra96.usable_gb} GB (Ultra-96), ~${m.ultra256.usable_gb} GB (Ultra-256) ` +
            `(${escapeHtml(m.max128.usable_basis)}). Today: ${escapeHtml(nm.today.name)}, ~${nm.today.usable_gb} GB usable ` +
            `(${escapeHtml(nm.today.usable_basis)}); the Today and Ultra-96 verdicts are derived from the sizes ` +
            `cited for the other machines (the Ultra-96 has no published figures), except builds measured here. SWE-bench Pro: ${escapeHtml(nm.swe_bench_pro_note)} ` +
            `<a href="${nm.swe_bench_pro_source}">source</a>. ` +
            `Quality badge: ${escapeHtml(nm.quality_scale.note)} ` +
            `Speed badge: ${escapeHtml(nm.speed_scale.note)} Tiers: ` +
            nm.speed_scale.tiers.map((t) => `${t.label} \u2265${t.min}`).join(", ") + ". " +
            "A dashed speed badge (~) is an estimate; a solid one was measured. " +
            `Sort the fit columns by clicking: fits, then tight, unverified, does not fit.`;

        const rows = [];
        for (const c of nm.candidates) {
            for (const key of ["max128", "ultra256"]) {
                const sp = c.speed[key];
                if (!sp) continue;
                rows.push({
                    sort: { name: c.name, machine: m[key].label, decode: sp.decode, prefill: sp.prefill, basis: sp.kind },
                    html: `<tr><td class="text">${escapeHtml(c.name)}</td>` +
                        `<td class="text">${m[key].label}</td>` +
                        `<td>${fmt(sp.decode)}</td><td>${fmt(sp.prefill)}</td>` +
                        `<td class="text basis"><b>${sp.kind}</b> &mdash; ${escapeHtml(sp.note)} ` +
                        `<a href="${sp.source}">source</a></td></tr>`,
                });
            }
        }
        // Today's M1 Max, measured here, for the candidates we also run.
        const todayLabel = "Today (M1 Max)";
        for (const c of nm.candidates) {
            if (!c.today_base) continue;
            const mine = state.rows.filter((r) => r.size === state.tSize && r.machine === TODAY_MACHINE &&
                String(r.variant).split("@")[0] === c.today_base);
            for (const row of latestPerVariant(mine)) {
                rows.push({
                    sort: { name: c.name, machine: todayLabel, decode: row.gen_tps, prefill: row.prefill_tps, basis: "measured" },
                    html: `<tr><td class="text">${escapeHtml(c.name)}</td>` +
                        `<td class="text">${todayLabel}</td>` +
                        `<td>${fmt(row.gen_tps)}</td><td>${fmt(row.prefill_tps)}</td>` +
                        `<td class="text basis"><b>measured</b> &mdash; here, ${escapeHtml(row.variant)}, ` +
                        `${escapeHtml(state.tSize)} prompt, run ${row.date}</td></tr>`,
                });
            }
        }
        candRows.newSpeedTable = rows;
        for (const id of ["fitTable", "newSpeedTable"]) {
            wireCandSort(id);
            wireColumnPicker(id);
            drawCandTable(id);
        }
    }

    // One scatter, quality (SWE-bench Pro) on Y, speed on X. `groups` is a list
    // of {label, color, points:[{x, y, label, hollow, lines}]}.
    function drawNewMacScatter(canvasId, speedKey, title, subtitle, groups) {
        const datasets = groups.filter((g) => g.points.length).map((g) => ({
            label: g.label,
            data: g.points.map((p) => ({ ...p, lo: null, hi: null })),
            backgroundColor: g.points.map((p) => (p.hollow ? (cssVar("--bg") || "#fff") : g.color)),
            borderColor: g.color,
            borderWidth: 2,
            pointRadius: 6,
            pointHoverRadius: 8,
        }));
        const pts = datasets.flatMap((d) => d.data);
        const xb = pts.length ? niceBounds(0, Math.max(...pts.map((p) => p.x))) : { min: 0, max: 1, step: 0.2 };
        const yb = pts.length ? niceBounds(Math.min(...pts.map((p) => p.y)), Math.max(...pts.map((p) => p.y))) : { min: 0, max: 100, step: 10 };
        drawChart(canvasId, {
            type: "scatter",
            data: { datasets },
            plugins: [qualityDecorations],
            options: {
                responsive: true,
                maintainAspectRatio: false,
                layout: { padding: { right: 8 } },
                scales: {
                    x: { min: 0, max: xb.max, ticks: { stepSize: xb.step }, title: { display: true, text: measureLabel(speedKey) } },
                    y: {
                        min: Math.max(0, yb.min), max: Math.min(100, yb.max),
                        ticks: { stepSize: yb.step, callback: (v) => `${v}%` },
                        title: { display: true, text: "SWE-bench Pro (% resolved), published" },
                    },
                },
                plugins: {
                    title: { display: true, align: "start", text: title, color: cssVar("--fg"), font: { size: 14, weight: "600" } },
                    subtitle: { display: true, align: "start", text: subtitle, padding: { bottom: 8 } },
                    legend: { position: "top", align: "start", labels: { usePointStyle: true } },
                    tooltip: {
                        callbacks: {
                            title: (items) => items[0].raw.label,
                            label: (item) => item.raw.lines,
                        },
                    },
                },
            },
        });
    }

    // Candidate points on one machine, for the chosen speed measure.
    function candidatePointsFor(machineKey, speedKey) {
        const field = SPEED_FIELD[speedKey];
        const machine = newMac().machines[machineKey];
        const points = [];
        for (const c of newMac().candidates) {
            const sp = c.speed[machineKey];
            if (!sp || !isNum(sp[field]) || !isNum(c.swe_bench_pro)) continue;
            points.push({
                x: sp[field], y: c.swe_bench_pro,
                label: `${c.name.replace(" (dense)", "")} @ ${machine.label}${sp.kind === "estimate" ? " (est.)" : ""}`,
                hollow: sp.kind !== "measured",
                lines: [
                    `SWE-bench Pro: ${c.swe_bench_pro}% (published)`,
                    `${measureLabel(speedKey)}: ${fmt(sp[field])} on ${machine.label} — ${sp.kind}`,
                    sp.note,
                ],
            });
        }
        return points;
    }

    function renderTodayChart(rows) {
        const nm = newMac();
        if (!nm) return;
        const speedKey = state.tSpeed;
        const todayPoints = [];
        const sweByBase = nm.today.swe_bench_pro;
        for (const row of latestPerVariant(rows.filter((r) => r.size === state.tSize))) {
            const swe = sweByBase[String(row.variant).split("@")[0]];
            if (!isNum(swe) || !isNum(row[speedKey])) continue;
            todayPoints.push({
                x: row[speedKey], y: swe,
                label: shortLabel(row),
                hollow: false,
                lines: [
                    `SWE-bench Pro: ${swe}% (published, full precision)`,
                    `${measureLabel(speedKey)}: ${fmt(row[speedKey])} at ${state.tSize}, measured here`,
                    `build: ${row.variant}, run ${row.date}`,
                ],
            });
        }
        drawNewMacScatter("todayChart", speedKey,
            `Candidates vs today — ${measureLabel(speedKey).toLowerCase()}`,
            "Up and to the right is better. Filled: measured (today, or a published measurement). Hollow: estimate.",
            [
                { label: "Today: M1 Max 64 GB (measured here)", color: MACHINE_COLORS.today, points: todayPoints },
                { label: "Max-128 (estimate)", color: MACHINE_COLORS.max128, points: candidatePointsFor("max128", speedKey) },
                { label: "Ultra-256 (published)", color: MACHINE_COLORS.ultra256, points: candidatePointsFor("ultra256", speedKey) },
            ]);
        document.getElementById("todayNote").textContent =
            `${nm.today.note} Candidate speeds are at ~16K context where reported (see the candidates tab). ` +
            "Several candidates have no SWE-bench Pro score or no speed figure and are omitted.";
    }

    function renderClaudeChart() {
        const nm = newMac();
        if (!nm) return;
        const speedKey = state.cSpeed;
        const claudePoints = [];
        if (speedKey === "gen_tps") {
            for (const m of nm.claude.models) {
                claudePoints.push({
                    x: m.decode, y: m.swe_bench_pro, label: m.name, hollow: false,
                    lines: [
                        `SWE-bench Pro: ${m.swe_bench_pro}%`,
                        `Decode: ${m.decode} tok/s at ${m.effort} reasoning effort (includes thinking tokens)`,
                    ],
                });
            }
        }
        drawNewMacScatter("claudeChart", speedKey,
            `Candidates vs Claude — ${measureLabel(speedKey).toLowerCase()}`,
            speedKey === "gen_tps"
                ? "Up and to the right is better. Hollow: estimate. Claude speeds are hosted-API output rates."
                : "No prefill figures exist for hosted Claude, so only the candidates are shown.",
            [
                { label: "Claude (hosted, published)", color: MACHINE_COLORS.claude, points: claudePoints },
                { label: "Max-128 (estimate)", color: MACHINE_COLORS.max128, points: candidatePointsFor("max128", speedKey) },
                { label: "Ultra-256 (published)", color: MACHINE_COLORS.ultra256, points: candidatePointsFor("ultra256", speedKey) },
            ]);
        document.getElementById("claudeNote").innerHTML =
            `${escapeHtml(nm.claude.note)} <a href="${nm.claude.speed_source}">speed source</a>`;
    }

    // Our measured models beside Qwen3.8-Flash-Next's published scores. The
    // published bars are hatched and dashed: another person's run, other
    // hardware, no interval.

    const PUBLISHED_TASKS = [
        { key: "gsm8k", label: "GSM8K", measured: ["quality_gsm8k"] },
        { key: "mmlu", label: "MMLU", measured: ["quality_mmlu"] },
        // Our best code measure: the 16k-budget run where there is one.
        { key: "code", label: "LiveCodeBench", measured: ["quality_code_16k", "quality_code"] },
    ];

    function hatchPattern(color) {
        const tile = document.createElement("canvas");
        tile.width = tile.height = 8;
        const c = tile.getContext("2d");
        c.strokeStyle = color;
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(0, 8); c.lineTo(8, 0);
        c.stroke();
        return c.createPattern(tile, "repeat");
    }

    function latestPerVariant(rows) {
        const latest = new Map();
        for (const row of rows) {
            const seen = latest.get(variantKey(row));
            if (!seen || row.date > seen.date) latest.set(variantKey(row), row);
        }
        return [...latest.values()];
    }

    function renderPublishedChart(rows) {
        const nm = newMac();
        const pub = nm && nm.published_scores;
        if (!pub) return;

        const measured = latestPerVariant(rows).filter((r) =>
            PUBLISHED_TASKS.some((t) => t.measured.some((k) => isNum(r[k]))));
        const datasets = measured.map((r) => ({
            label: shortLabel(r) + modeNote(r),
            data: PUBLISHED_TASKS.map((t) => {
                const k = t.measured.find((key) => isNum(r[key]));
                return k ? r[k] : null;
            }),
            backgroundColor: colorFor(r.variant),
        }));

        const spec = "#6b7280";
        datasets.push({
            label: `${pub.subject} (published, not run here)`,
            data: PUBLISHED_TASKS.map((t) => (pub.scores[t.key] || {}).pct ?? null),
            backgroundColor: hatchPattern(spec),
            borderColor: spec,
            borderWidth: 2,
            borderDash: [5, 4],
        });

        const values = datasets.flatMap((d) => d.data).filter(isNum);
        const yb = niceBounds(Math.min(...values), Math.max(...values));

        drawChart("publishedChart", {
            type: "bar",
            data: { labels: PUBLISHED_TASKS.map((t) => t.label), datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        min: Math.max(0, yb.min),
                        max: Math.min(100, yb.max),
                        ticks: { stepSize: yb.step, callback: (v) => `${v}%` },
                    },
                },
                plugins: {
                    title: {
                        display: true, align: "start", color: cssVar("--fg"),
                        text: `${pub.subject} — SPECULATIVE: published elsewhere, not run on any machine here`,
                        font: { size: 14, weight: "600" },
                    },
                    subtitle: {
                        display: true, align: "start", padding: { bottom: 8 },
                        text: "Solid bars: measured here. Hatched bar: published elsewhere, no interval.",
                    },
                    legend: { position: "top", align: "start", labels: { usePointStyle: true } },
                    tooltip: {
                        callbacks: {
                            label: (item) => {
                                const pct = `${item.dataset.label}: ${item.parsed.y.toFixed(1)}%`;
                                const s = pub.scores[PUBLISHED_TASKS[item.dataIndex].key];
                                if (!item.dataset.borderDash || !s) return pct;
                                return [pct, `mode: ${s.mode}`, `build: ${s.quant}`,
                                    `hardware: ${s.hardware}`, s.note];
                            },
                        },
                    },
                },
            },
        });

        document.getElementById("publishedNotes").innerHTML = PUBLISHED_TASKS.map((t) => {
            const s = pub.scores[t.key];
            if (!s) return "";
            return `<li><b>${t.label} ${s.pct}%</b> — ${escapeHtml(s.mode)}; ${escapeHtml(s.quant)}; ` +
                `${escapeHtml(s.hardware)}; ${escapeHtml(s.note)}. <a href="${s.source}">source</a></li>`;
        }).join("");
    }

    // ---- speed by dimension tab ----------------------------------------

    function buildSeries(rows) {
        // Map: seriesValue -> Map: size -> {values: [], rows: []}
        const series = new Map();
        for (const row of rows) {
            const value = row[state.measure];
            if (!isNum(value)) continue;
            const seriesValue = row[state.seriesBy] ?? "unknown";
            if (!series.has(seriesValue)) series.set(seriesValue, new Map());
            const bySize = series.get(seriesValue);
            if (!bySize.has(row.size)) bySize.set(row.size, { values: [], rows: [] });
            const bucket = bySize.get(row.size);
            bucket.values.push(value);
            bucket.rows.push(row);
        }
        return new Map([...series].sort(([a], [b]) => String(a).localeCompare(String(b))));
    }

    function renderMainChart(rows) {
        const series = buildSeries(rows);
        const sizes = (state.meta.size || []).slice().sort((a, b) => sizeIndex(a) - sizeIndex(b));

        const datasets = [];
        for (const [seriesValue, bySize] of series) {
            datasets.push({
                label: String(seriesValue),
                data: sizes.map((size) => (bySize.has(size) ? mean(bySize.get(size).values) : null)),
                meta: sizes.map((size) => bySize.get(size) || null),
                spanGaps: true,
                borderColor: colorFor(seriesValue),
                backgroundColor: colorFor(seriesValue),
                pointRadius: 4,
                pointHoverRadius: 6,
                tension: 0.15,
            });
        }

        drawChart("mainChart", {
            type: "line",
            data: { labels: sizes, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "nearest", intersect: false },
                scales: {
                    x: { title: { display: true, text: "prompt size" } },
                    y: {
                        type: state.logY ? "logarithmic" : "linear",
                        title: { display: true, text: measureLabel(state.measure) },
                    },
                },
                plugins: {
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const bucket = ctx.dataset.meta[ctx.dataIndex];
                                if (!bucket) return "";
                                const n = bucket.rows.length;
                                const lines = [`${ctx.dataset.label}: ${fmt(ctx.parsed.y)}`];
                                if (n > 1) lines.push(`(mean of ${n})`);
                                const variants = new Set(bucket.rows.map((r) => r.variant));
                                const dates = new Set(bucket.rows.map((r) => r.date));
                                if (variants.size <= 3) lines.push(`variants: ${Array.from(variants).join(", ")}`);
                                if (dates.size <= 3) lines.push(`dates: ${Array.from(dates).join(", ")}`);
                                const spreads = bucket.rows.map((r) => r.ttft_spread).filter(isNum);
                                if (spreads.length) lines.push(`ttft_spread: ${fmt(mean(spreads))}`);
                                return lines;
                            },
                        },
                    },
                    legend: { position: "bottom" },
                },
            },
        });
    }

    function renderCompareChart(rows) {
        const bucketRows = rows.filter((r) => r.size === state.compareSize && isNum(r[state.measure]));
        const variants = Array.from(new Set(bucketRows.map((r) => r.variant))).sort();
        const seriesValues = Array.from(new Set(bucketRows.map((r) => r[state.seriesBy] ?? "unknown"))).sort();

        const datasets = seriesValues.map((seriesValue) => ({
            label: String(seriesValue),
            data: variants.map((variant) => {
                const matching = bucketRows.filter(
                    (r) => r.variant === variant && (r[state.seriesBy] ?? "unknown") === seriesValue
                );
                return matching.length ? mean(matching.map((r) => r[state.measure])) : null;
            }),
            backgroundColor: colorFor(seriesValue),
            skipNull: true,
        }));

        document.getElementById("compareTitle").textContent =
            `${measureLabel(state.measure)} at ${state.compareSize}`;

        drawChart("compareChart", {
            type: "bar",
            data: { labels: variants, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { title: { display: true, text: "variant" } },
                    y: {
                        type: state.logY ? "logarithmic" : "linear",
                        title: { display: true, text: `${measureLabel(state.measure)} @ ${state.compareSize}` },
                    },
                },
                plugins: { legend: { position: "bottom" } },
            },
        });
    }

    // ---- table -----------------------------------------------------------

    function renderTableHeader() {
        const tr = document.querySelector("#rowsTable thead tr");
        tr.innerHTML = "";
        for (const col of TABLE_COLUMNS) {
            const th = document.createElement("th");
            th.dataset.key = col;
            th.textContent = col;
            if (TEXT_COLUMNS.has(col)) th.className = "text";
            th.onclick = () => {
                if (state.sortKey === col) {
                    state.sortAsc = !state.sortAsc;
                } else {
                    state.sortKey = col;
                    state.sortAsc = true;
                }
                renderAll();
            };
            tr.appendChild(th);
        }
    }

    function renderTable(rows) {
        const sorted = rows.slice().sort((a, b) => {
            const av = a[state.sortKey];
            const bv = b[state.sortKey];
            if (av === bv) return 0;
            if (av === null || av === undefined) return 1;
            if (bv === null || bv === undefined) return -1;
            const cmp = av < bv ? -1 : av > bv ? 1 : 0;
            return state.sortAsc ? cmp : -cmp;
        });

        const tbody = document.querySelector("#rowsTable tbody");
        tbody.innerHTML = "";
        for (const row of sorted) {
            const tr = document.createElement("tr");
            const suspect = isNum(row.ttft_spread) && row.ttft_spread > 0.25;
            if (suspect) {
                tr.className = "suspect";
                tr.title = "ttft_spread > 0.25: possible cache hit, see README";
            }
            for (const col of TABLE_COLUMNS) {
                const td = document.createElement("td");
                td.textContent = fmt(row[col]);
                if (TEXT_COLUMNS.has(col)) td.classList.add("text");
                if (suspect && col === "ttft_spread") td.classList.add("flag");
                tr.appendChild(td);
            }
            tbody.appendChild(tr);
        }

        document.querySelectorAll("#rowsTable th").forEach((th) => {
            th.classList.toggle("sorted", th.dataset.key === state.sortKey);
            th.classList.toggle("asc", th.dataset.key === state.sortKey && state.sortAsc);
        });
    }

    // ---- configurations tab -------------------------------------------------
    //
    // The option space from options.json: engines, models and harnesses as
    // choices with a status each, the use cases, the experiment queue. The
    // one place measured rows meet the catalog is the model x engine matrix,
    // where a cell with results shows them and a cell without shows what the
    // catalog says about that combination.

    const STATUS_LABELS = {
        current: "current", measured: "measured", tried: "tried", untested: "untested",
        "ruled-out": "ruled out", shelved: "shelved", no: "not possible",
    };
    const EXPERIMENT_STATUS = { proposed: "proposed", queued: "queued", running: "running", done: "done" };
    const MATRIX_SIZE = "4000tok";

    function options() {
        return state.options && state.options.engines ? state.options : null;
    }

    function badge(status, labels = STATUS_LABELS) {
        return `<span class="st st-${status}">${escapeHtml(labels[status] || status)}</span>`;
    }

    function list(items) {
        return items && items.length ? `<ul>${items.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>` : "";
    }

    function para(text) {
        return text ? `<p>${escapeHtml(text)}</p>` : "";
    }

    function experimentTitle(id) {
        const x = (options().experiments || []).find((e) => e.id === id);
        return x ? x.title : id;
    }

    // Which catalog engine a row belongs to: `ds4mtp` is ds4 with --mtp, so
    // its rows land in the ds4 column with the mode noted.
    function engineFor(rowEngine) {
        for (const e of options().engines) {
            if (e.id === rowEngine || (e.aliases || []).includes(rowEngine)) return e;
        }
        return null;
    }

    function pickLine(pick) {
        if (!pick) return `<div class="pick none">no pick yet</div>`;
        const model = pick.model.split("/").pop();
        return `<div class="pick"><code>${escapeHtml(model)}</code> on <code>${escapeHtml(pick.engine)}</code> ` +
            `via <code>${escapeHtml(pick.harness)}</code></div>`;
    }

    function renderCurrent(opts) {
        const cur = opts.current;
        const problems = (cur.problems || []).map((p) =>
            `<div class="card problem"><h3>${escapeHtml(p.title)}</h3>${para(p.detail)}` +
            `<div class="refs">Experiments: ${p.experiments.map((x) =>
                `<a href="#exp-${x}">${escapeHtml(experimentTitle(x))}</a>`).join("; ")}</div></div>`).join("");
        document.getElementById("cfgCurrent").innerHTML =
            `<div class="current-stack"><span class="st st-current">current</span> ${escapeHtml(cur.summary)} ` +
            `<span class="since">since ${escapeHtml(cur.since)} on ${escapeHtml(opts.machine.name)}</span></div>` +
            `<div class="cards">${problems}</div>`;
    }

    function renderUseCases(opts) {
        document.getElementById("cfgUseCases").innerHTML = opts.use_cases.map((uc) =>
            `<div class="card"><h3>${escapeHtml(uc.title)}</h3>` +
            `<p class="muted">${escapeHtml(uc.examples)}</p>` +
            `<h4>Needs</h4>${list(uc.needs)}` +
            `<h4>Pick</h4>${pickLine(uc.pick)}${para(uc.why)}` +
            `<h4>Open</h4>${list(uc.open)}</div>`).join("");
    }

    // The most recent run per build in a cell, preferring the current machine
    // and the matrix prompt size; older machines are tagged.
    function cellMeasurements(rows, model, engine) {
        const mine = rows.filter((r) => model.ids.includes(r.model) && engineFor(r.engine) === engine);
        if (!mine.length) return [];
        const machine = options().machine.id;
        const onCurrent = mine.filter((r) => r.machine === machine);
        const pool = onCurrent.length ? onCurrent : mine;
        const sized = pool.filter((r) => r.size === MATRIX_SIZE);
        const out = [];
        for (const row of latestPerVariant(sized.length ? sized : pool)) {
            // Quality joins per (model, machine, engine); a --mtp row has none
            // of its own, so borrow the plain engine's for the same build.
            const scored = row.quality_pct !== undefined ? row
                : mine.find((r) => r.model === row.model && r.machine === row.machine && r.quality_pct !== undefined);
            out.push({
                quant: row.quant,
                mode: row.engine !== engine.id ? row.engine.replace(engine.id, "") : "",
                decode: row.gen_tps,
                size: row.size,
                quality: scored ? scored.quality_pct : null,
                qualityNote: scored ? modeNote(scored) : "",
                code: scored ? (scored.quality_code_16k ?? scored.quality_code) : null,
                codeBudget: scored && scored.quality_code_16k !== undefined ? "16k" : "4k",
                machine: row.machine === machine ? "" : row.machine,
                date: row.date,
            });
        }
        return out.sort((a, b) => (b.decode || 0) - (a.decode || 0));
    }

    function renderMatrix(opts, rows) {
        const table = document.getElementById("cfgMatrix");
        const engines = opts.engines;
        table.querySelector("thead tr").innerHTML =
            `<th class="text">Model</th>` + engines.map((e) =>
                `<th class="text">${escapeHtml(e.name.replace(/ \(.*\)$/, ""))}<div class="sub">${badge(e.status)}</div></th>`).join("");
        const cur = opts.current;
        table.querySelector("tbody").innerHTML = opts.models.map((m) => {
            const cells = engines.map((e) => {
                const measured = cellMeasurements(rows, m, e);
                const isCurrent = e.id === cur.engine && m.ids.includes(cur.model);
                const override = opts.matrix[`${m.id}|${e.id}`];
                if (measured.length) {
                    const lines = measured.map((x) => {
                        const q = isNum(x.quality) ? ` <span class="q">${x.quality.toFixed(1)}%${escapeHtml(x.qualityNote)}</span>` : "";
                        const c = isNum(x.code) ? ` <span class="q">code ${x.code.toFixed(0)}% @${x.codeBudget}</span>` : "";
                        const tag = x.machine ? ` <span class="muted">${escapeHtml(x.machine)}</span>` : "";
                        const size = x.size !== MATRIX_SIZE ? ` <span class="muted">@${escapeHtml(x.size)}</span>` : "";
                        return `<div class="m"><code>${escapeHtml(x.quant)}${escapeHtml(x.mode ? " --" + x.mode : "")}</code> ` +
                            `<b>${isNum(x.decode) ? Math.round(x.decode) : "–"}</b> tok/s${size}${q}${c}${tag}</div>`;
                    }).join("");
                    const note = override && override.note ? `<div class="why">${escapeHtml(override.note)}</div>` : "";
                    const status = isCurrent ? "current" : (override && override.status === "ruled-out" ? "ruled-out" : "measured");
                    return `<td class="text cell cell-${status}">${badge(status)}${lines}${note}</td>`;
                }
                const status = override ? override.status : "untested";
                const note = override && override.note ? `<div class="why">${escapeHtml(override.note)}</div>` : "";
                return `<td class="text cell cell-${status}">${badge(status)}${note}</td>`;
            }).join("");
            return `<tr><td class="text name-col">${escapeHtml(m.name)}<div class="sub">${badge(m.status)}` +
                `${m.footprint ? ` <span class="muted">${escapeHtml(m.footprint)}</span>` : ""}</div></td>${cells}</tr>`;
        }).join("");
    }

    function catalogTable(tableId, columns, items, rowClass = () => "") {
        const table = document.getElementById(tableId);
        table.querySelector("thead tr").innerHTML = columns.map((c) => `<th class="text">${escapeHtml(c.label)}</th>`).join("");
        table.querySelector("tbody").innerHTML = items.map((item) =>
            `<tr class="${rowClass(item)}">${columns.map((c) => `<td class="text ${c.cls || ""}">${c.html(item)}</td>`).join("")}</tr>`).join("");
    }

    function nameCell(item) {
        return `<b>${escapeHtml(item.name)}</b><div class="sub">${badge(item.status)}</div>` +
            (item.url ? `<div class="sub"><a href="${escapeHtml(item.url)}">source</a></div>` : "");
    }

    function renderEngines(opts) {
        catalogTable("cfgEngines", [
            { label: "Engine", html: nameCell, cls: "name-col" },
            { label: "Version / port", html: (e) => `${escapeHtml(e.version)}${e.port ? `<div class="muted">port ${escapeHtml(e.port)}</div>` : ""}` },
            { label: "Weights · APIs", html: (e) => `${escapeHtml(e.weights)}<div class="muted">${escapeHtml(e.apis)}</div>`, cls: "wide" },
            { label: "Concurrency", html: (e) => escapeHtml(e.concurrency), cls: "wide" },
            { label: "Observability · daemon", html: (e) => `${escapeHtml(e.observability)}<div class="muted">${escapeHtml(e.daemon)}</div>`, cls: "wide" },
            { label: "Reasoning off", html: (e) => escapeHtml(e.reasoning_off) },
            { label: "Learned", html: (e) => escapeHtml(e.learned), cls: "wide" },
            { label: "Pain · next", html: (e) => `${escapeHtml(e.pain)}${e.next ? `<div class="next">${escapeHtml(e.next)}</div>` : ""}`, cls: "wide" },
        ], opts.engines);
    }

    function renderHarnesses(opts) {
        catalogTable("cfgHarnesses", [
            { label: "Harness", html: nameCell, cls: "name-col" },
            { label: "Used by", html: (h) => escapeHtml(h.used_by) },
            { label: "Points at", html: (h) => escapeHtml(h.points_at), cls: "wide" },
            { label: "Learned", html: (h) => escapeHtml(h.learned), cls: "wide" },
            { label: "Next", html: (h) => `<div class="next">${escapeHtml(h.next)}</div>`, cls: "wide" },
        ], opts.harnesses);
    }

    function renderExperiments(opts) {
        const refs = (ids) => ids.map((id) => `<span class="ref">${escapeHtml(id)}</span>`).join(" ");
        const items = opts.experiments.slice().sort((a, b) => a.priority - b.priority);
        catalogTable("cfgExperiments", [
            { label: "#", html: (x) => `<a id="exp-${escapeHtml(x.id)}"></a>${x.priority}` },
            { label: "Experiment", html: (x) => `<b>${escapeHtml(x.title)}</b><div class="sub">${badge(x.status, EXPERIMENT_STATUS)}</div>` +
                `<div class="sub">${refs(x.addresses)}</div>`, cls: "name-col" },
            { label: "Question", html: (x) => escapeHtml(x.question), cls: "wide" },
            { label: "Cost · how", html: (x) => `${escapeHtml(x.cost)}<details><summary>how</summary>${escapeHtml(x.how)}</details>`, cls: "wide" },
            { label: "Expected, and what it would change", html: (x) => escapeHtml(x.expected), cls: "wide" },
        ], items, (x) => `exp-${x.status}`);
    }

    function renderConfigTab(rows) {
        const opts = options();
        if (!opts) {
            document.getElementById("cfgCurrent").innerHTML =
                `<p class="speculative-banner">options.json is missing or unreadable; nothing to show here.</p>`;
            return;
        }
        renderCurrent(opts);
        renderUseCases(opts);
        renderMatrix(opts, rows);
        renderEngines(opts);
        renderHarnesses(opts);
        renderExperiments(opts);
    }

    // ---- top-level render -------------------------------------------------

    // Only the visible tab is drawn: Chart.js sizes a chart from its container,
    // and a container inside a hidden tab has no size.
    // `push` is false when the view is being drawn *from* the URL (first load,
    // Back/Forward); then the URL is only normalised, never added to history.
    // ---- concurrency tab -----------------------------------------------------
    //
    // Rows from `lmstudio-bench --concurrency`: N simultaneous streams per round, at several
    // prompt sizes and slot counts. They never mix with the single-stream rows.

    const CONC_MEASURES = [
        { value: "agg_tps", label: "Aggregate throughput (tok/s)" },
        { value: "speedup", label: "Aggregate vs one stream (x)" },
        { value: "decode_tps", label: "Per-stream decode (tok/s)" },
        { value: "ttft_p95", label: "First token, p95 (s)" },
        { value: "wall_s", label: "Round wall time (s)" },
    ];

    function tokenText(n) {
        return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(Math.round(n));
    }

    function requestLabel(row) {
        return `${row.size} (~${tokenText(row.prompt_tokens)} tokens)`;
    }

    // The newest row for each (slots, size, concurrency) of one model on one engine.
    function concCells(rows) {
        const cells = new Map();
        for (const r of rows) {
            const key = `${r.slots}|${r.size}|${r.concurrency}`;
            const old = cells.get(key);
            if (!old || r.date > old.date) cells.set(key, r);
        }
        return Array.from(cells.values());
    }

    function concValue(cell, measure, cells) {
        if (measure !== "speedup") return cell[measure];
        const one = cells.find((c) => c.slots === cell.slots && c.size === cell.size && c.concurrency === 1);
        return one && isNum(one.agg_tps) && one.agg_tps > 0 ? cell.agg_tps / one.agg_tps : null;
    }

    function concDatasets(cells, groupKey, groupLabel, levels, measure, colorOf) {
        const groups = new Map();
        for (const c of cells) {
            const g = c[groupKey];
            if (!groups.has(g)) groups.set(g, []);
            groups.get(g).push(c);
        }
        const datasets = [];
        for (const [g, list] of groups) {
            const present = levels
                .map((n) => list.find((x) => x.concurrency === n))
                .filter((c) => c && isNum(concValue(c, measure, cells)));
            datasets.push({
                label: groupLabel(g, list[0]),
                data: present.map((c) => ({ x: c.concurrency, y: concValue(c, measure, cells) })),
                cells: present,
                borderColor: colorOf(g),
                backgroundColor: colorOf(g),
                pointRadius: 5,
                pointHoverRadius: 7,
                tension: 0.1,
                spanGaps: true,
            });
        }
        if (measure === "speedup") {
            datasets.push({
                label: "ideal (linear)",
                data: levels.map((n) => ({ x: n, y: n })),
                borderColor: "#9ca3af",
                backgroundColor: "#9ca3af",
                borderDash: [6, 4],
                pointRadius: 0,
                tension: 0,
            });
        }
        return datasets;
    }

    function concChart(canvasId, datasets, levels, measure) {
        const label = (CONC_MEASURES.find((m) => m.value === measure) || {}).label || measure;
        drawChart(canvasId, {
            type: "line",
            data: { datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "nearest", intersect: false },
                scales: {
                    // A numeric axis, so perfect scaling is a straight line; ticks only at the tested levels.
                    x: {
                        type: "linear",
                        min: levels[0],
                        max: levels[levels.length - 1],
                        title: { display: true, text: "simultaneous requests" },
                        afterBuildTicks: (axis) => { axis.ticks = levels.map((v) => ({ value: v })); },
                        ticks: { callback: (v) => String(v) },
                    },
                    y: { beginAtZero: true, title: { display: true, text: label } },
                },
                plugins: {
                    legend: { position: "bottom" },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const c = ctx.dataset.cells && ctx.dataset.cells[ctx.dataIndex];
                                if (!c) return `${ctx.dataset.label}: ${fmt(ctx.parsed.y)}`;
                                return [
                                    `${ctx.dataset.label}: ${fmt(Math.round(ctx.parsed.y * 100) / 100)}`,
                                    `${c.concurrency} requests, ${c.slots} slots, ${c.streams} streams, ${c.failures} failed`,
                                    `per stream ${fmt(Math.round(c.decode_tps))} tok/s, first token p95 ${fmt(Math.round(c.ttft_p95 * 100) / 100)} s`,
                                    `${c.date}`,
                                ];
                            },
                        },
                    },
                },
            },
        });
    }

    function renderConcurrencyTab() {
        const hint = document.getElementById("ccHint");
        const rows = (state.conc || []).filter(
            (r) => state.filters.machine.has(r.machine) && state.filters.engine.has(r.engine)
        );
        const seriesOf = (r) => `${r.variant}|${r.engine}`;
        const seriesRows = new Map();
        for (const r of rows) {
            if (!seriesRows.has(seriesOf(r))) seriesRows.set(seriesOf(r), []);
            seriesRows.get(seriesOf(r)).push(r);
        }
        if (!seriesRows.size) {
            hint.textContent = "No concurrency runs match the current filters (the machine and engine filters apply here). "
                + "Run lmstudio-bench --concurrency 1,2,4,8 to add some.";
            for (const id of ["ccSeries", "ccSlots", "ccMeasure", "ccSize"]) document.getElementById(id).innerHTML = "";
            for (const id of ["ccChart", "ccSlotsChart"]) if (charts[id]) { charts[id].destroy(); delete charts[id]; }
            document.querySelector("#ccTable thead tr").innerHTML = "";
            document.querySelector("#ccTable tbody").innerHTML = "";
            return;
        }

        // Newest run first.
        const order = Array.from(seriesRows.keys()).sort((a, b) => {
            const newest = (k) => seriesRows.get(k).reduce((m, r) => (r.date > m ? r.date : m), "");
            return newest(b).localeCompare(newest(a)) || a.localeCompare(b);
        });
        bindSelect(fillSelect("ccSeries", order.map((k) => {
            const [variant, engine] = k.split("|");
            return { value: k, label: `${variant} on ${engine}` };
        }), state.ccSeries), "ccSeries");
        const mine = seriesRows.get(state.ccSeries);

        const slotValues = Array.from(new Set(mine.map((r) => String(r.slots)))).sort((a, b) => Number(a) - Number(b));
        if (!slotValues.includes(state.ccSlots)) state.ccSlots = slotValues.includes("4") ? "4" : slotValues[0];
        bindSelect(fillSelect("ccSlots", slotValues.map((v) => ({ value: v, label: `${v} slot${v === "1" ? "" : "s"}` })), state.ccSlots), "ccSlots");
        bindSelect(fillSelect("ccMeasure", CONC_MEASURES, state.ccMeasure), "ccMeasure");

        const allCells = concCells(mine);
        const levels = Array.from(new Set(allCells.map((c) => c.concurrency))).sort((a, b) => a - b);
        const machines = Array.from(new Set(mine.map((r) => r.machine))).join(", ");
        hint.textContent = `${machines}. Each point is the median of the rounds in one run; `
            + `the slot count is how many requests the server was loaded to run at once.`;

        // 1: concurrency on x, one line per kind of request, at the chosen slot count
        const slotCells = allCells.filter((c) => String(c.slots) === state.ccSlots);
        const sizes = Array.from(new Set(slotCells.map((c) => c.size))).sort((a, b) => sizeIndex(a) - sizeIndex(b));
        const sizeLabels = new Map(sizes.map((s) => [s, requestLabel(slotCells.find((c) => c.size === s))]));
        const explain = {
            agg_tps: "Every token generated, over the round's wall time from the moment the requests left, prefill included.",
            speedup: "Aggregate throughput as a multiple of one request on its own; the dashed line is perfect scaling.",
            decode_tps: "One stream's decode speed while the others were running.",
            ttft_p95: "The slowest first token among the streams (95th percentile): a queued request waits for a free slot.",
            wall_s: "From the moment the requests left to the last one finishing.",
        }[state.ccMeasure] || "";
        document.getElementById("ccExplain").textContent =
            `One line per kind of request; each point is the median of the rounds in which N requests were sent at the same moment. ${explain}`;
        document.getElementById("ccTitle1").textContent =
            `${(CONC_MEASURES.find((m) => m.value === state.ccMeasure) || {}).label || state.ccMeasure} by concurrency, ${state.ccSlots} slot${state.ccSlots === "1" ? "" : "s"}`;
        concChart("ccChart",
            concDatasets(slotCells, "size", (g) => sizeLabels.get(g), levels, state.ccMeasure, (g) => colorFor("cc:" + g)),
            levels, state.ccMeasure);

        // 2: the same measure for one kind of request, one line per slot count
        const allSizes = Array.from(new Set(allCells.map((c) => c.size))).sort((a, b) => sizeIndex(a) - sizeIndex(b));
        if (!allSizes.includes(state.ccSize)) state.ccSize = allSizes.includes("4000tok") ? "4000tok" : allSizes[0];
        bindSelect(fillSelect("ccSize", allSizes.map((s) => ({
            value: s, label: requestLabel(allCells.find((c) => c.size === s)),
        })), state.ccSize), "ccSize");
        const sizeCells = allCells.filter((c) => c.size === state.ccSize);
        document.getElementById("ccTitle2").textContent = "By slot count";
        concChart("ccSlotsChart",
            concDatasets(sizeCells, "slots", (g) => `${g} slot${Number(g) === 1 ? "" : "s"}`, levels, state.ccMeasure, (g) => colorFor("slots:" + g)),
            levels, state.ccMeasure);

        // the numbers behind chart 1
        const head = document.querySelector("#ccTable thead tr");
        head.innerHTML = "";
        for (const h of ["request", "streams", "slots", "aggregate tok/s", "vs one stream", "per-stream tok/s", "first token p50", "first token p95", "round wall", "failed"]) {
            head.append(el("th", null, h));
        }
        const body = document.querySelector("#ccTable tbody");
        body.innerHTML = "";
        const ordered = slotCells.slice().sort((a, b) => sizeIndex(a.size) - sizeIndex(b.size) || a.concurrency - b.concurrency);
        for (const c of ordered) {
            const tr = el("tr");
            const speed = concValue(c, "speedup", slotCells);
            const cols = [
                sizeLabels.get(c.size), c.concurrency, c.slots, c.agg_tps.toFixed(0),
                speed === null ? "-" : `${speed.toFixed(2)}x`, c.decode_tps.toFixed(0),
                `${c.ttft_p50.toFixed(2)} s`, `${c.ttft_p95.toFixed(2)} s`, `${c.wall_s.toFixed(1)} s`, c.failures,
            ];
            for (const v of cols) tr.append(el("td", null, String(v)));
            body.append(tr);
        }
    }

    // ---- conclusions tab -----------------------------------------------------

    function el(tag, cls, text) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    }

    // The numbers on this tab come from the rows, not from the prose: the newest row for a
    // variant on one engine and machine, at one prompt size. The filter pane does not apply.
    function conclusionRow(machine, variant, engine, size) {
        let best = null;
        for (const r of state.rows) {
            if (r.machine !== machine || r.variant !== variant || r.engine !== engine) continue;
            if (size && r.size !== size) continue;
            if (!best || r.date > best.date) best = r;
        }
        return best;
    }

    function conclusionMetrics(machine, variant, engine) {
        const at = (size) => conclusionRow(machine, variant, engine, size);
        const any = at("4000tok") || conclusionRow(machine, variant, engine);
        const n = (v, d = 0) => (isNum(v) ? v.toFixed(d) : null);
        const secs = (v) => (isNum(v) ? (v >= 10 ? v.toFixed(0) : v.toFixed(1)) + " s" : null);
        const long = at("128000tok");
        return {
            decode4k: at("4000tok") && n(at("4000tok").gen_tps) ? `${n(at("4000tok").gen_tps)} tok/s` : null,
            decode16k: at("16000tok") && n(at("16000tok").gen_tps) ? `${n(at("16000tok").gen_tps)} tok/s` : null,
            first4k: at("4000tok") ? secs(at("4000tok").ttft) : null,
            first100k: long ? secs(long.ttft) : null,
            quality: any && n(any.quality_pct, 1) ? `${n(any.quality_pct, 1)}%` : null,
            code: any && n(any.quality_code_16k, 1) ? `${n(any.quality_code_16k, 1)}%` : null,
        };
    }

    const CONCLUSION_CHIPS = [
        ["decode4k", "decode, 4k prompt"],
        ["first100k", "first token, 100k prompt"],
        ["quality", "GSM8K + MMLU"],
        ["code", "LiveCodeBench, 16k"],
    ];

    function evidenceLink(f) {
        const p = el("p", "evidence");
        p.append("See ");
        const a = el("a", null, f.tab_label);
        a.onclick = () => { state.tab = f.tab; renderAll(); };
        p.append(a, ".");
        return p;
    }

    // ---- mail index quality tab ---------------------------------------------
    // How the local models do on westmarch's mail jobs, from the newest
    // results/<date>/mailindex-quality*.json. Aggregates only. The filter pane
    // does not apply.

    const MAIL_DIGEST_COLS = [
        ["model", "Model"], ["engine", "Engine"], ["concurrency", "In flight"],
        ["median_s", "Median s/thread"], ["mean_s", "Mean s/thread"],
        ["completion_tokens", "Out tokens"], ["summary_words", "Summary words"],
        ["open_questions", "Open questions"], ["first_person_slips", "Not first person"],
        ["with_also", "With 'also'"], ["people_mean", "People/thread"], ["failures", "Failures"],
    ];
    const MAIL_OCR_COLS = [
        ["model", "Model"], ["engine", "Engine"], ["median_s", "Median s/attachment"],
        ["chars", "Characters"], ["empty", "Empty"], ["repetition_loops", "Repetition loops"],
    ];

    function mailTable(models, cols) {
        const wrap = el("div", "table-wrap");
        const table = el("table");
        const tr = el("tr");
        for (const [key, label] of cols) {
            const numeric = models.some((m) => typeof m[key] === "number");
            tr.append(el("th", numeric ? "num" : "txt", label));
        }
        table.append(el("thead"));
        table.tHead.append(tr);
        const body = el("tbody");
        for (const m of models) {
            const row = el("tr");
            for (const [key] of cols) {
                const v = m[key];
                row.append(el("td", typeof v === "number" ? "num" : "txt",
                    v === undefined || v === null ? "" : typeof v === "number" ? v.toLocaleString() : String(v)));
            }
            body.append(row);
        }
        table.append(body);
        wrap.append(table);
        const notes = models.filter((m) => m.note).map((m) => `${m.model}: ${m.note}`);
        return notes.length ? [wrap, ...notes.map((n) => el("p", "hint", n))] : [wrap];
    }

    function mailFindings(title, items) {
        const box = el("div");
        box.append(el("h2", null, title));
        const ul = el("ul");
        for (const t of items) ul.append(el("li", null, t));
        box.append(ul);
        return box;
    }

    function renderMailTab() {
        const body = document.getElementById("mailBody");
        body.innerHTML = "";
        const d = state.mail;
        if (!d || !d.digest) {
            body.append(el("p", "hint", "No results/<date>/mailindex-quality.json yet."));
            return;
        }
        body.append(el("div", "headline", d.headline));
        body.append(el("div", "asof", `Measured on ${d.machine}, ${d.date}. ${d.source}`));
        body.append(mailFindings("Recommendation", d.recommendation));

        const g = d.digest;
        body.append(el("h2", null, `Thread summaries: ${g.threads} threads, prompt ${g.prompt_version}`));
        body.append(el("p", "hint", `${g.task} Sample: ${g.sample}.`));
        const cw = el("div", "chart-wrap");
        cw.style.height = "220px";
        const canvas = el("canvas");
        canvas.id = "mailSpeedChart";
        cw.append(canvas);
        body.append(cw);
        body.append(...mailTable(g.models, MAIL_DIGEST_COLS));
        const a = g.agreement;
        body.append(el("p", "hint",
            `Same main topic on ${a.same_topic} of ${a.of} threads; a topic in common (main or 'also') on ${a.any_topic_shared} of ${a.of}.`));
        body.append(mailFindings("What differed", g.findings));
        for (const e of g.earlier || []) {
            const medians = Object.entries(e.median_s).map(([m, s]) => `${m} ${s}s`).join(", ");
            body.append(el("p", "hint", `Earlier: ${e.what}. Median ${medians}; same topic on ${e.same_topic} of ${e.of}. ${e.outcome}`));
        }

        const o = d.ocr;
        body.append(el("h2", null, `Attachment OCR: ${o.attachments} attachments read by both models`));
        const types = Object.entries(o.by_type).map(([t, n]) => `${n} ${t}`).join(", ");
        const w = o.word_similarity;
        body.append(el("p", "hint", `${o.task} Types: ${types}. Word-level similarity between the two readings: median ${w.median}; ` +
            `${w.at_least_0_9} at 0.9 or more, ${w["0_6_to_0_9"]} from 0.6 to 0.9, ${w.below_0_6} below 0.6. Times from ${o.timing_sample} attachments read by each model in turn.`));
        body.append(...mailTable(o.models, MAIL_OCR_COLS));
        body.append(mailFindings("What differed", o.findings));

        const models = [...new Set([...g.models, ...o.models].map((m) => m.model))];
        const lookup = (list, m) => (list.find((x) => x.model === m) || {}).median_s ?? null;
        drawChart("mailSpeedChart", {
            type: "bar",
            data: {
                labels: ["Summary, s per thread", "OCR, s per attachment"],
                datasets: models.map((m) => ({
                    label: m, backgroundColor: colorFor(m),
                    data: [lookup(g.models, m), lookup(o.models, m)],
                })),
            },
            options: {
                indexAxis: "y", maintainAspectRatio: false, animation: false,
                plugins: { title: { display: true, text: "Median seconds per item (lower is better)" } },
                scales: { x: { beginAtZero: true, title: { display: true, text: "seconds" } } },
            },
        });
    }

    function renderConclusionsTab() {
        const data = state.options.conclusions;
        const toggle = document.getElementById("conclusionsLayout");
        const body = document.getElementById("conclusionsBody");
        toggle.innerHTML = "";
        body.innerHTML = "";
        if (!data) { body.append(el("p", "hint", "No conclusions in options.json yet.")); return; }
        for (const [key, label] of [["cards", "Cards"], ["report", "Report"]]) {
            const b = el("button", state.cLayout === key ? "active" : "", label);
            b.type = "button";
            b.onclick = () => { state.cLayout = key; renderAll(); };
            toggle.append(b);
        }
        const root = el("div", "concl");
        body.append(root);
        root.append(el("div", "headline", data.headline));
        root.append(el("div", "asof",
            `Measured on ${data.machine}; updated ${data.updated}. The numbers are read from the results, and the filter pane does not apply here.`));
        (state.cLayout === "report" ? renderReportLayout : renderCardsLayout)(root, data);
    }

    function listSection(root, title, items) {
        const box = el("div");
        box.append(el("h2", null, title));
        const ul = el("ul");
        for (const t of items) ul.append(el("li", null, t));
        box.append(ul);
        return box;
    }

    function renderCardsLayout(root, data) {
        root.append(el("h2", null, "What to run"));
        const cards = el("div", "pick-cards");
        for (const pick of data.picks) {
            const card = el("div", "pick-card");
            card.append(el("div", "role", pick.role));
            card.append(el("div", "name", pick.name));
            card.append(el("div", "engine", pick.engine_name));
            const m = conclusionMetrics(data.machine, pick.variant, pick.engine);
            const chips = el("div", "chips");
            for (const [key, label] of CONCLUSION_CHIPS) {
                if (!m[key]) continue;
                const chip = el("div", "chip");
                chip.append(el("b", null, m[key]), el("span", null, label));
                chips.append(chip);
            }
            card.append(chips);
            card.append(el("p", null, `Used by: ${pick.used_by}.`));
            card.append(el("p", null, pick.why));
            cards.append(card);
        }
        root.append(cards);

        root.append(el("h2", null, "What we learned"));
        const grid = el("div", "finding-cards");
        for (const f of data.findings) {
            const card = el("div", "finding-card");
            card.append(el("h3", null, f.title), el("p", null, f.body), evidenceLink(f));
            grid.append(card);
        }
        root.append(grid);

        const two = el("div", "two-col");
        two.append(listSection(root, "Read these with care", data.caveats), listSection(root, "Still open", data.open));
        root.append(two);
    }

    function renderReportLayout(root, data) {
        const report = el("div", "report");
        root.append(report);
        report.append(el("h2", null, "The picks"));
        for (const pick of data.picks) {
            const p = el("p");
            p.append(el("b", null, `${pick.role}: ${pick.name} on ${pick.engine_name}. `));
            p.append(`${pick.why} Used by ${pick.used_by}.`);
            report.append(p);
        }

        report.append(el("h2", null, "The numbers"));
        const table = el("table", "cmp");
        const head = el("tr");
        for (const h of ["", "Decode, 4k", "Decode, 16k", "First token, 4k", "First token, 100k", "GSM8K + MMLU", "LiveCodeBench 16k"]) head.append(el("th", null, h));
        const thead = el("thead"); thead.append(head); table.append(thead);
        const tbody = el("tbody");
        for (const c of data.compare) {
            const m = conclusionMetrics(data.machine, c.variant, c.engine);
            const tr = el("tr");
            tr.append(el("td", null, c.label));
            for (const k of ["decode4k", "decode16k", "first4k", "first100k", "quality", "code"]) tr.append(el("td", null, m[k] || "–"));
            tbody.append(tr);
        }
        table.append(tbody);
        report.append(table);

        report.append(el("h2", null, "What we learned"));
        const ol = el("ol", "findings");
        for (const f of data.findings) {
            const li = el("li");
            li.append(el("b", null, `${f.title}. `), f.body, " ");
            const a = el("a", null, `(${f.tab_label})`);
            a.style.cursor = "pointer"; a.style.color = "#1d4ed8";
            a.onclick = () => { state.tab = f.tab; renderAll(); };
            li.append(a);
            ol.append(li);
        }
        report.append(ol);
        report.append(listSection(root, "Read these with care", data.caveats));
        report.append(listSection(root, "Still open", data.open));
    }

    function renderAll(push = true) {
        showActiveTab();
        const rows = filteredRows();
        // What actually varies in the current view decides how long a label has to be.
        state.view = {};
        for (const dim of ["engine", "temp", "machine"]) state.view[dim] = new Set(rows.map((r) => r[dim]));
        if (state.tab === "concurrency") {
            renderConcurrencyTab();
        } else if (state.tab === "mail") {
            renderMailTab();
        } else if (state.tab === "conclusions") {
            renderConclusionsTab();
        } else if (state.tab === "config") {
            renderConfigTab(rows);
        } else if (state.tab === "quality") {
            renderQualityChart(rows);
        } else if (state.tab === "archive") {
            renderCandidatesTab();
            renderTodayChart(rows);
            renderPublishedChart(rows);
            renderClaudeChart();
        } else if (state.tab === "speed") {
            renderMainChart(rows);
            renderCompareChart(rows);
        } else {
            renderTable(rows);
        }
        writeStateToURL(push);
    }

    // The filter pane can be hidden to give the charts and tables the full width;
    // the choice is remembered per browser.
    function setupFiltersToggle() {
        const btn = document.getElementById("filtersToggle");
        const apply = (collapsed) => {
            document.body.classList.toggle("filters-collapsed", collapsed);
            btn.setAttribute("aria-expanded", String(!collapsed));
            // Chart.js sizes from its container; nudge it to re-measure.
            window.dispatchEvent(new Event("resize"));
        };
        let collapsed = false;
        try { collapsed = localStorage.getItem("filtersCollapsed") === "1"; } catch (e) { /* storage blocked */ }
        apply(collapsed);
        btn.addEventListener("click", () => {
            collapsed = !collapsed;
            apply(collapsed);
            try { localStorage.setItem("filtersCollapsed", collapsed ? "1" : "0"); } catch (e) { /* storage blocked */ }
        });
    }

    async function init() {
        applyThemeDefaults();
        setupFiltersToggle();
        setupTabs();
        renderTableHeader();
        await loadData();
        renderFilters();
        renderControls();
        renderAll(false);
        window.addEventListener("popstate", () => {
            readStateFromURL();
            renderFilters();
            renderControls();
            renderAll(false);
        });
    }

    init().catch(console.error);
})();
