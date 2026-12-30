/* Interactive Titanic EDA — client-side data replacement, editing & recomputation */
(function () {
  "use strict";

  const CORE_COLS = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"];
  const NUMERIC_COLS = ["survived", "pclass", "age", "sibsp", "parch", "fare"];
  // Exact age bands from the InternCircle Project 01 guide (pd.cut bins).
  const AGE_BINS = [0, 12, 18, 40, 60, 100];
  const AGE_LABELS = ["Child", "Teen", "Adult", "Middle-aged", "Senior"];
  const CHART_COLORS = ["#1f5f8b", "#2e8b7a", "#c44e52", "#8172b3", "#d98c3f"];

  let rawRows = [];
  let showAllRows = false;

  function status(msg, warn) {
    const el = document.getElementById("data-status");
    if (!el) return;
    el.textContent = msg;
    el.className = "status" + (warn ? " warn" : "");
  }

  /* ---------- CSV parsing / writing ---------- */
  function parseCSV(text) {
    const rows = [];
    let row = [];
    let cell = "";
    let inQuotes = false;
    text = text.replace(/^\uFEFF/, "");
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') { inQuotes = false; }
        else { cell += ch; }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        row.push(cell); cell = "";
      } else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(cell); cell = "";
        if (row.some(c => c.trim() !== "")) rows.push(row);
        row = [];
      } else {
        cell += ch;
      }
    }
    row.push(cell);
    if (row.some(c => c.trim() !== "")) rows.push(row);
    if (rows.length < 2) throw new Error("CSV must contain a header and at least one data row.");
    const headers = rows[0].map(h => h.trim().toLowerCase());
    const required = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"];
    const missing = required.filter(c => !headers.includes(c));
    if (missing.length) throw new Error("Missing required column(s): " + missing.join(", "));
    return rows.slice(1).map(r => {
      const obj = {};
      headers.forEach((h, j) => { obj[h] = (r[j] === undefined ? "" : r[j]).trim(); });
      return obj;
    });
  }

  function toCSV(rows, cols) {
    const esc = v => {
      const s = v === null || v === undefined ? "" : String(v);
      return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    return [cols.join(",")].concat(rows.map(r => cols.map(c => esc(r[c])).join(","))).join("\r\n");
  }

  /* ---------- numeric helpers ---------- */
  function num(v) {
    if (v === null || v === undefined) return null;
    const s = String(v).trim();
    if (s === "" || s.toLowerCase() === "nan" || s.toLowerCase() === "na") return null;
    const n = Number(s);
    return Number.isFinite(n) ? n : null;
  }
  function median(arr) {
    if (!arr.length) return null;
    const s = arr.slice().sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  }
  function quantile(arr, q) {
    if (!arr.length) return null;
    const s = arr.slice().sort((a, b) => a - b);
    const pos = (s.length - 1) * q;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function modeVal(arr) {
    const counts = {};
    arr.forEach(v => { if (v !== "" && v !== null && v !== undefined) counts[v] = (counts[v] || 0) + 1; });
    let best = null, bestN = 0;
    Object.keys(counts).forEach(k => { if (counts[k] > bestN) { best = k; bestN = counts[k]; } });
    return best;
  }
  function fmtNum(n) {
    if (n === null || n === undefined || Number.isNaN(n)) return "";
    return Number.isInteger(n) ? String(n) : String(Number(n.toFixed(6)));
  }

  /* ---------- cleaning + derived features (mirrors src/data_cleaning.py & src/analysis.py) ---------- */
  function cleanRows(rows) {
    const cleaned = rows.map(r => Object.assign({}, r));
    delete cleaned.deck;

    // Ensure numeric parsing
    cleaned.forEach(r => {
      NUMERIC_COLS.forEach(c => { r[c] = num(r[c]); });
      r.sex = String(r.sex || "").trim();
      r.embarked = String(r.embarked || "").trim();
    });

    // Age: median by (pclass, sex), then global median fallback
    const byGroup = {};
    cleaned.forEach(r => {
      if (r.age !== null) {
        const key = r.pclass + "|" + r.sex;
        (byGroup[key] = byGroup[key] || []).push(r.age);
      }
    });
    const groupMed = {};
    Object.keys(byGroup).forEach(k => { groupMed[k] = median(byGroup[k]); });
    const globalAgeMed = median(cleaned.map(r => r.age).filter(v => v !== null));
    cleaned.forEach(r => {
      if (r.age === null) {
        const m = groupMed[r.pclass + "|" + r.sex];
        r.age = m !== null && m !== undefined ? m : globalAgeMed;
      }
    });

    // Embarked: mode (and keep embark_town consistent, matching src/data_cleaning.py)
    const embMode = modeVal(cleaned.map(r => r.embarked));
    const townMap = { C: "Cherbourg", Q: "Queenstown", S: "Southampton" };
    cleaned.forEach(r => {
      if (!r.embarked && embMode) {
        r.embarked = embMode;
        if ("embark_town" in r && townMap[embMode]) r.embark_town = townMap[embMode];
      }
    });

    // Derived features
    cleaned.forEach(r => {
      r.family_size = (r.sibsp || 0) + (r.parch || 0) + 1;
      r.is_alone = r.family_size === 1 ? "Alone" : "With Family";
      r.age_band = null;
      if (r.age !== null && r.age > 0 && r.age <= AGE_BINS[AGE_BINS.length - 1]) {
        for (let i = 0; i < AGE_LABELS.length; i++) {
          if (r.age <= AGE_BINS[i + 1]) { r.age_band = AGE_LABELS[i]; break; }
        }
      }
    });

    // Fare quartiles (qcut-like)
    const fares = cleaned.map(r => r.fare).filter(v => v !== null);
    const q1 = quantile(fares, 0.25), q2 = quantile(fares, 0.5), q3 = quantile(fares, 0.75);
    cleaned.forEach(r => {
      if (r.fare === null) { r.fare_group = null; return; }
      if (r.fare <= q1) r.fare_group = "Q1 (lowest)";
      else if (r.fare <= q2) r.fare_group = "Q2";
      else if (r.fare <= q3) r.fare_group = "Q3";
      else r.fare_group = "Q4 (highest)";
    });

    return { rows: cleaned, ageMedian: globalAgeMed, embarkedMode: embMode, fareCuts: [q1, q2, q3] };
  }

  function groupStats(rows, keyFn, order) {
    const groups = {};
    rows.forEach(r => {
      const k = keyFn(r);
      if (k === null || k === undefined || k === "") return;
      if (!groups[k]) groups[k] = { key: k, passengers: 0, survivors: 0 };
      groups[k].passengers++;
      if (r.survived === 1) groups[k].survivors++;
    });
    let list = Object.keys(groups).map(k => {
      const g = groups[k];
      return { key: g.key, passengers: g.passengers, survivors: g.survivors, pct: g.passengers ? (g.survivors / g.passengers) * 100 : 0 };
    });
    if (order) {
      list.sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
      list = list.filter(d => order.includes(d.key));
    } else {
      list.sort((a, b) => String(a.key).localeCompare(String(b.key), undefined, { numeric: true }));
    }
    return list;
  }

  function countDuplicates(rows, columns) {
    const seen = new Set();
    let dup = 0;
    rows.forEach(r => {
      // Format imputed/numeric age consistently with the original CSV ("28.0" style).
      const sig = columns.map(c => {
        const v = r[c] === undefined ? "" : r[c];
        if (c === "age" && v !== "" && v !== null && Number.isFinite(Number(v))) return Number(v).toFixed(1);
        return String(v);
      }).join("\u0001");
      if (seen.has(sig)) dup++; else seen.add(sig);
    });
    return dup;
  }

  function pearson(xs, ys) {
    const n = Math.min(xs.length, ys.length);
    if (n < 2) return null;
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
    mx /= n; my /= n;
    let sx = 0, sy = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx, dy = ys[i] - my;
      sx += dx * dx; sy += dy * dy; sxy += dx * dy;
    }
    return (sx && sy) ? sxy / Math.sqrt(sx * sy) : null;
  }

  /* ---------- rendering ---------- */
  function pctStr(v) { return v === null || Number.isNaN(v) ? "—" : v.toFixed(2) + "%"; }

  function renderStats(cleaned, raw) {
    const rows = cleaned.rows;
    const total = rows.length;
    const survivors = rows.filter(r => r.survived === 1).length;
    const overall = total ? (survivors / total) * 100 : 0;
    const gender = groupStats(rows, r => r.sex);
    const cls = groupStats(rows, r => r.pclass, [1, 2, 3]);
    const age = groupStats(rows, r => r.age_band, AGE_LABELS);
    const alone = groupStats(rows, r => r.is_alone, ["Alone", "With Family"]);
    const fare = groupStats(rows, r => r.fare_group, ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]);

    const get = (list, key) => list.find(d => String(d.key) === String(key));
    const f = get(gender, "female"), m = get(gender, "male");
    const c1 = get(cls, 1), c2 = get(cls, 2), c3 = get(cls, 3);
    const aBest = age.length ? age.reduce((a, b) => a.pct >= b.pct ? a : b) : null;
    const aWorst = age.length ? age.reduce((a, b) => a.pct <= b.pct ? a : b) : null;

    const stats = [
      ["Overall survival rate", pctStr(overall)],
      ["Female survival rate", f ? pctStr(f.pct) : "—"],
      ["Male survival rate", m ? pctStr(m.pct) : "—"],
      ["1st class survival rate", c1 ? pctStr(c1.pct) : "—"],
      ["2nd class survival rate", c2 ? pctStr(c2.pct) : "—"],
      ["3rd class survival rate", c3 ? pctStr(c3.pct) : "—"],
      ["Best age-band survival", aBest ? aBest.key + " (" + pctStr(aBest.pct) + ")" : "—"],
      ["Worst age-band survival", aWorst ? aWorst.key + " (" + pctStr(aWorst.pct) + ")" : "—"]
    ];
    document.getElementById("stat-cards").innerHTML = stats.map(s =>
      '<div class="stat"><div class="value">' + s[1] + '</div><div class="label">' + s[0] + '</div></div>'
    ).join("");

    const qRows = [
      ["Did women survive more frequently than men?", (f ? pctStr(f.pct) : "—") + " vs " + (m ? pctStr(m.pct) : "—"),
        (f && m) ? (f.pct > m.pct ? "Yes — female survival is higher" : "No — male survival is higher or equal") : "Insufficient data"],
      ["Did first-class passengers have a higher survival rate?",
        (c1 ? pctStr(c1.pct) : "—") + " vs " + (c2 ? pctStr(c2.pct) : "—") + " / " + (c3 ? pctStr(c3.pct) : "—"),
        (c1 && c2 && c3) ? (c1.pct > c2.pct && c1.pct > c3.pct ? "Yes — 1st class highest" : "Not in this dataset") : "Insufficient data"],
      ["Was age associated with survival?",
        (aBest ? aBest.key + " " + pctStr(aBest.pct) : "—") + " vs " + (aWorst ? aWorst.key + " " + pctStr(aWorst.pct) : "—"),
        age.length > 1 ? "Rates vary by age group (association, not causation)" : "Insufficient data"],
      ["Family size (additional)",
        (get(alone, "Alone") ? pctStr(get(alone, "Alone").pct) : "—") + " alone vs " + (get(alone, "With Family") ? pctStr(get(alone, "With Family").pct) : "—") + " with family",
        "Computed from current data"],
      ["Fare (additional)",
        (fare.length ? pctStr(fare[0].pct) : "—") + " lowest quartile vs " + (fare.length ? pctStr(fare[fare.length - 1].pct) : "—") + " highest quartile",
        "Computed from current data"]
    ];
    document.getElementById("questions-body").innerHTML = qRows.map(r =>
      "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td><td>" + r[2] + "</td></tr>"
    ).join("");

    const classColors = { "1": "green", "2": "", "3": "red" };
    renderChart("chart-gender", "Survival Rate by Gender", gender.map(d => ({ label: d.key, pct: d.pct, n: d.passengers })));
    renderChart("chart-class", "Survival Rate by Passenger Class", cls.map(d => ({ label: d.key + (d.key == 1 ? "st" : d.key == 2 ? "nd" : "rd") + " Class", pct: d.pct, n: d.passengers })));
    renderChart("chart-age", "Survival Rate by Age Band (0-12, 12-18, 18-40, 40-60, 60-100)", age.map(d => ({ label: d.key, pct: d.pct, n: d.passengers })));
    renderChart("chart-family", "Travelling Alone vs With Family", alone.map(d => ({ label: d.key, pct: d.pct, n: d.passengers })));
    renderChart("chart-fare", "Survival Rate by Fare Quartile", fare.map(d => ({ label: d.key, pct: d.pct, n: d.passengers })));

    document.getElementById("overall-line").textContent =
      "Survived: " + survivors + " (" + pctStr(overall) + ")   |   Did not survive: " + (total - survivors) + " (" + pctStr(total ? 100 - overall : 0) + ")   |   Rows: " + total;

    // Data quality table (dynamic)
    const rawCols = Object.keys(raw[0] || {});
    const miss = c => raw.filter(r => !r[c] || String(r[c]).trim() === "" || String(r[c]).toLowerCase() === "nan").length;
    const rawDup = countDuplicates(raw, rawCols);
    const analyticCols = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "class", "who", "adult_male", "embark_town", "alive", "alone"]
      .filter(c => rows.length && c in rows[0]);
    const cleanDup = countDuplicates(rows, analyticCols);
    const quality = [
      ["Missing age", miss("age") + " before cleaning → 0 after; median age by (pclass, sex)"],
      ["Missing embarked", miss("embarked") + " before cleaning → 0 after; mode (" + (cleaned.embarkedMode || "—") + ")"],
      ["Deck column", rawCols.includes("deck") ? "Dropped: " + miss("deck") + " missing (" + (raw.length ? (miss("deck") / raw.length * 100).toFixed(2) : "0.00") + "%)" : "Not present in uploaded CSV"],
      ["Duplicates", rawDup + " exact duplicate rows in raw data (" + cleanDup + " after imputation/cleaning); inspected and kept"],
      ["Final shape", rows.length + " rows × " + (Object.keys(raw[0] || {}).length - (rawCols.includes("deck") ? 1 : 0)) + " core columns (cleaned) + 4 derived features"]
    ];
    document.getElementById("quality-body").innerHTML = quality.map(r =>
      "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td></tr>"
    ).join("");

    renderHeatmap(rows);
  }

  function renderChart(id, title, data) {
    const el = document.getElementById(id);
    if (!el) return;
    if (!data.length) { el.innerHTML = "<h3>" + title + "</h3><p class='note'>No data available.</p>"; return; }
    const bars = data.map((d, i) => {
      const w = Math.max(0, Math.min(100, d.pct));
      const color = i === 0 && data.length === 2 && d.pct >= 50 ? " green" : "";
      return '<div class="bar-row"><span class="bar-label" title="' + d.label + '">' + d.label +
        '</span><div class="bar-track"><div class="bar-fill' + color + '" style="width:' + w.toFixed(2) + '%"></div></div>' +
        '<span class="bar-val">' + d.pct.toFixed(2) + "% (n=" + d.n + ")</span></div>";
    }).join("");
    el.innerHTML = "<h3>" + title + "</h3>" + bars;
  }

  function renderHeatmap(rows) {
    const cols = ["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"].filter(c => rows.length && c in rows[0]);
    const series = {};
    cols.forEach(c => { series[c] = rows.map(r => num(r[c])).filter(v => v !== null); });
    let html = '<table class="heatmap"><thead><tr><th>Variable</th>' + cols.map(c => "<th>" + c + "</th>").join("") + "</tr></thead><tbody>";
    cols.forEach(a => {
      html += "<tr><td>" + a + "</td>";
      cols.forEach(b => {
        if (a === b) {
          html += '<td style="background:#2f4f6f;color:#fff">1.00</td>';
        } else {
          const xs = [], ys = [];
          rows.forEach(r => {
            const x = num(r[a]), y = num(r[b]);
            if (x !== null && y !== null) { xs.push(x); ys.push(y); }
          });
          const r = pearson(xs, ys);
          const bg = r === null ? "#f1f4f8" : r >= 0
            ? "rgba(196,78,82," + (Math.abs(r) * 0.75).toFixed(2) + ")"
            : "rgba(31,95,139," + (Math.abs(r) * 0.75).toFixed(2) + ")";
          const color = r !== null && Math.abs(r) > 0.55 ? "#fff" : "#16202c";
          html += '<td style="background:' + bg + ";color:" + color + '">' + (r === null ? "—" : r.toFixed(2)) + "</td>";
        }
      });
      html += "</tr>";
    });
    html += "</tbody></table>";
    document.getElementById("heatmap-wrap").innerHTML = html;
  }

  function renderEditor() {
    const wrap = document.getElementById("editor-wrap");
    const limit = showAllRows ? rawRows.length : Math.min(50, rawRows.length);
    let html = '<div class="scroll-table"><table><thead><tr><th>#</th>' +
      CORE_COLS.map(c => "<th>" + c + "</th>").join("") + "<th>Action</th></tr></thead><tbody>";
    for (let i = 0; i < limit; i++) {
      const r = rawRows[i];
      html += "<tr data-idx='" + i + "'><td>" + (i + 1) + "</td>";
      CORE_COLS.forEach(c => {
        const v = r[c] === null || r[c] === undefined ? "" : String(r[c]);
        html += '<td><input class="cell-input" data-col="' + c + '" value="' + v.replace(/"/g, "&quot;") + '"></td>';
      });
      html += '<td><button class="del-btn" title="Remove row">Delete</button></td></tr>';
    }
    html += "</tbody></table></div>";
    html += '<div class="actions" style="margin-top:12px"><button class="btn ghost" id="toggle-rows">' +
      (showAllRows ? "Show first 50 rows" : "Show all " + rawRows.length + " rows") + "</button>" +
      '<span class="note" style="align-self:center">Edit any cell and click outside to recalculate instantly.</span></div>';
    wrap.innerHTML = html;

    document.getElementById("toggle-rows").addEventListener("click", () => { showAllRows = !showAllRows; renderEditor(); });
    wrap.querySelectorAll(".cell-input").forEach(inp => {
      inp.addEventListener("change", e => {
        const tr = e.target.closest("tr");
        const idx = Number(tr.getAttribute("data-idx"));
        const col = e.target.getAttribute("data-col");
        rawRows[idx][col] = e.target.value.trim();
        recalculate("Updated row " + (idx + 1) + " — all results recalculated.");
      });
    });
    wrap.querySelectorAll(".del-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        const idx = Number(e.target.closest("tr").getAttribute("data-idx"));
        rawRows.splice(idx, 1);
        recalculate("Removed row " + (idx + 1) + " — all results recalculated.");
      });
    });
  }

  function recalculate(message) {
    if (!rawRows.length) {
      status("No rows loaded — upload a CSV or add a passenger row.", true);
      return;
    }
    const cleaned = cleanRows(rawRows);
    renderStats(cleaned, rawRows);
    renderEditor();
    status(message || ("Live data: " + rawRows.length + " rows — all statistics and charts updated."));
  }

  async function loadDefault() {
    try {
      const resp = await fetch("data/titanic_raw.csv");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      rawRows = parseCSV(await resp.text());
      recalculate("Original Titanic dataset loaded (" + rawRows.length + " rows). Upload a CSV or edit rows to change the data.");
    } catch (err) {
      status("Could not load sample CSV (" + err.message + "). Upload a Titanic-style CSV to begin.", true);
    }
  }

  function bindControls() {
    document.getElementById("csv-upload").addEventListener("change", e => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = ev => {
        try {
          rawRows = parseCSV(String(ev.target.result));
          showAllRows = false;
          recalculate("Loaded '" + file.name + "' (" + rawRows.length + " rows) — all statistics and charts updated.");
        } catch (err) {
          status("Upload failed: " + err.message, true);
        }
      };
      reader.readAsText(file);
    });

    document.getElementById("add-form").addEventListener("submit", e => {
      e.preventDefault();
      const f = e.target;
      const row = {};
      CORE_COLS.forEach(c => { row[c] = f.elements[c].value.trim(); });
      rawRows.push(row);
      recalculate("Added 1 passenger row (" + rawRows.length + " total) — all statistics and charts updated.");
      f.reset();
    });

    document.getElementById("download-csv").addEventListener("click", () => {
      const cols = Object.keys(rawRows[0] || {});
      const blob = new Blob([toCSV(rawRows, cols)], { type: "text/csv;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "titanic_edited.csv";
      a.click();
      URL.revokeObjectURL(a.href);
      status("Downloaded current dataset as titanic_edited.csv");
    });

    document.getElementById("reset-data").addEventListener("click", () => {
      showAllRows = false;
      loadDefault();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindControls();
    loadDefault();
  });
})();
