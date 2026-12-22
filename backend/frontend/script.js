/**
 * AgroIntel AI — Frontend Application Script v4.1
 *
 * KEY RULES:
 *   - Crop Recommendation: State + District (district IS required)
 *   - Price Prediction:    Crop + State    (district is NOT used)
 *   - Price Prediction calls /api/predict ONLY — NOT /api/phase6/recommend
 *   - renderPredResults() uses predData ONLY (no p6Data cross-contamination)
 *   - Graph shows actual observation date + 30-day forecast series
 *   - SELL/HOLD/WAIT derived from real values + freshness + model uncertainty
 */

// ─── Global State ───────────────────────────────────────────────────────────
let activeChart = null;

/** Single source of truth: { "Karnataka": ["Bagalkot", "Ballari", ...], ... } */
let indianDistrictsMap = {};

/** Supported states list (from indianDistrictsMap keys after loading) */
let supportedStates = [];

/** Dynamic crop-state availability matrix from /api/availability */
let availabilityMatrix = null;

// ─── App Initialization ──────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initApp();
});

async function initApp() {
    await Promise.all([loadIndianDistricts(), loadAvailabilityMatrix()]);
    populateStateSelects();
    setDefaultSelections();
    const initialCrop = document.getElementById("predCrop")?.value || "wheat";
    populatePredStateDropdown(initialCrop, true);
    updateAdvAvailabilityUI();
    checkHealth();
    setupEventListeners();
}

async function loadAvailabilityMatrix() {
    try {
        const res = await fetch("/api/availability");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        availabilityMatrix = await res.json();
    } catch (err) {
        console.warn("[AgroIntel] Availability matrix fetch failed:", err);
        availabilityMatrix = null;
    }
}

function getAvailabilityRow(crop, state) {
    if (!availabilityMatrix || !crop || !state) return null;
    const block = availabilityMatrix.crops?.[String(crop).toLowerCase()];
    if (!block || !Array.isArray(block.states)) return null;
    const sl = String(state).trim().toLowerCase();
    return block.states.find(r => String(r.state).trim().toLowerCase() === sl) || null;
}

function populatePredStateDropdown(crop, preferDefault = false) {
    const sel = document.getElementById("predState");
    if (!sel) return;
    const prevValue = preferDefault ? (sel.value || "Karnataka") : sel.value;
    const block = availabilityMatrix?.crops?.[String(crop || "").toLowerCase()];

    if (!block || !Array.isArray(block.states) || block.states.length === 0) {
        sel.innerHTML = '<option value="">Select State</option>';
        supportedStates.forEach(state => {
            const opt = document.createElement("option");
            opt.value = state;
            opt.textContent = state;
            sel.appendChild(opt);
        });
        if (supportedStates.includes(prevValue)) sel.value = prevValue;
        updatePredAvailabilityUI();
        return;
    }

    const groups = [
        { key: "FORECAST_AVAILABLE", label: "State-Specific Forecast Available", suffix: "" },
        { key: "PRICE_ONLY", label: "Latest Price Only — Forecast Unavailable", suffix: " (Price Only)" },
        { key: "UNAVAILABLE", label: "Market Data Unavailable", suffix: " (Unavailable)" },
    ];

    sel.innerHTML = "";
    let firstForecastState = "";

    groups.forEach(g => {
        const items = block.states.filter(r => r.status === g.key);
        if (items.length === 0) return;
        const og = document.createElement("optgroup");
        og.label = `${g.label} (${items.length})`;
        items.forEach(item => {
            if (!firstForecastState && g.key === "FORECAST_AVAILABLE") firstForecastState = item.state;
            const opt = document.createElement("option");
            opt.value = item.state;
            opt.textContent = `${item.state}${g.suffix}`;
            opt.dataset.availabilityStatus = item.status;
            og.appendChild(opt);
        });
        sel.appendChild(og);
    });

    const allVals = block.states.map(r => r.state);
    if (prevValue && allVals.includes(prevValue)) {
        sel.value = prevValue;
    } else if (firstForecastState) {
        sel.value = firstForecastState;
    }
    updatePredAvailabilityUI();
}

function updatePredAvailabilityUI() {
    const crop = document.getElementById("predCrop")?.value || "";
    const state = document.getElementById("predState")?.value || "";
    const noteEl = document.getElementById("predAvailabilityNote");
    const btn = document.getElementById("btnPred");
    const btnLabel = btn?.querySelector(".btn-label");
    const row = getAvailabilityRow(crop, state);

    if (!noteEl) return;
    if (!row) {
        noteEl.innerHTML = "";
        if (btn) btn.disabled = false;
        if (btnLabel) btnLabel.textContent = "Generate Price Forecast";
        return;
    }

    if (row.status === "FORECAST_AVAILABLE") {
        noteEl.style.color = "var(--accent-pos)";
        noteEl.textContent = `✓ State-specific forecast available (latest obs: ${formatDate(row.latest_observation_date)}).`;
        if (btn) btn.disabled = false;
        if (btnLabel) btnLabel.textContent = "Generate Price Forecast";
    } else if (row.status === "PRICE_ONLY") {
        noteEl.style.color = "var(--accent-warn)";
        noteEl.textContent = `⚠ Latest/historical price available (${row.latest_observation_date ? formatDate(row.latest_observation_date) : "archive"}), but forecasting is disabled: ${row.reason}`;
        if (btn) btn.disabled = false;
        if (btnLabel) btnLabel.textContent = "View Latest Market Price";
    } else {
        noteEl.style.color = "var(--text-muted)";
        noteEl.textContent = `— Market data unavailable for ${capitalize(crop)} in ${state}: ${row.reason}`;
        if (btn) btn.disabled = true;
        if (btnLabel) btnLabel.textContent = "Market Data Unavailable";
    }
}

function updateAdvAvailabilityUI() {
    const crop = document.getElementById("advCrop")?.value || "";
    const state = document.getElementById("advState")?.value || "";
    const noteEl = document.getElementById("advAvailabilityNote");
    if (!noteEl) return;
    if (!crop || !state) {
        noteEl.innerHTML = "";
        return;
    }
    const row = getAvailabilityRow(crop, state);
    if (!row) {
        noteEl.innerHTML = "";
        return;
    }
    if (row.status === "FORECAST_AVAILABLE") {
        noteEl.style.color = "var(--accent-pos)";
        noteEl.textContent = `✓ ${capitalize(crop)} forecast available for ${state} (latest obs: ${formatDate(row.latest_observation_date)}).`;
    } else if (row.status === "PRICE_ONLY") {
        noteEl.style.color = "var(--accent-warn)";
        noteEl.textContent = `⚠ ${capitalize(crop)} in ${state}: price only (forecast unavailable — advisory will return WAIT).`;
    } else {
        noteEl.style.color = "var(--text-muted)";
        noteEl.textContent = `— ${capitalize(crop)} market data unavailable in ${state}. Crop recommendations remain fully available.`;
    }
}

function setupEventListeners() {
    const markPredStale = () => {
        if (activeChart) {
            activeChart.destroy();
            activeChart = null;
        }
        lastPriceChartArgs = null;
        const el = document.getElementById("predResults");
        if (el && el.innerHTML.trim()) {
            el.classList.add("results-stale");
        }
    };
    document.getElementById("predCrop")?.addEventListener("change", (e) => {
        populatePredStateDropdown(e.target.value, false);
        markPredStale();
    });
    document.getElementById("predState")?.addEventListener("change", () => {
        updatePredAvailabilityUI();
        markPredStale();
    });
    document.getElementById("predHorizon")?.addEventListener("change", markPredStale);
    document.getElementById("advState")?.addEventListener("change", updateAdvAvailabilityUI);
    document.getElementById("advCrop")?.addEventListener("change", updateAdvAvailabilityUI);
}

// ─── Load indian_districts.json (Single Load, Single Source) ─────────────────
async function loadIndianDistricts() {
    try {
        const res = await fetch("/indian_districts.json");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        indianDistrictsMap = {};
        if (data && Array.isArray(data.states)) {
            data.states.forEach(stateObj => {
                if (stateObj.state && Array.isArray(stateObj.districts)) {
                    indianDistrictsMap[stateObj.state] = stateObj.districts.slice().sort();
                }
            });
        }

        supportedStates = Object.keys(indianDistrictsMap).sort();
        console.log(`[AgroIntel] Loaded ${supportedStates.length} states, ${Object.values(indianDistrictsMap).reduce((a,b)=>a+b.length,0)} districts.`);

    } catch (err) {
        console.error("[AgroIntel] Failed to load indian_districts.json:", err);
        showToast("Unable to load districts. Please refresh the page.", "error");
        indianDistrictsMap = {};
        supportedStates = [];
    }
}

// ─── Populate State Selects ──────────────────────────────────────────────────
function populateStateSelects() {
    // State select dropdowns across Recommendation, Prediction, and Advisory
    const stateSelectIds = ["recState", "predState", "advState"];
    stateSelectIds.forEach(id => {
        const sel = document.getElementById(id);
        if (!sel) return;
        sel.innerHTML = '<option value="">Select State</option>';

        if (supportedStates.length === 0) {
            sel.innerHTML = '<option value="">Unable to load states</option>';
            return;
        }

        supportedStates.forEach(state => {
            const opt = document.createElement("option");
            opt.value = state;
            opt.textContent = state;
            sel.appendChild(opt);
        });
    });
}

// ─── State → District: Crop Recommendation and Advisory ONLY ─────────────────
function onStateChange(stateSelectId, districtSelectId) {
    const stateEl = document.getElementById(stateSelectId);
    const distEl  = document.getElementById(districtSelectId);
    if (!stateEl || !distEl) return;

    const selectedState = stateEl.value;
    distEl.innerHTML = '<option value="">Select District</option>';
    if (!selectedState) return;

    const districts = indianDistrictsMap[selectedState];
    if (!districts || districts.length === 0) {
        distEl.innerHTML = '<option value="">No districts found</option>';
        console.warn(`[AgroIntel] No districts found for state: "${selectedState}"`);
        return;
    }

    districts.forEach(district => {
        const opt = document.createElement("option");
        opt.value  = district;
        opt.textContent = district;
        distEl.appendChild(opt);
    });

    if (districts.length > 0) {
        distEl.value = districts[0];
    }
}

// ─── Default Selections on Load ─────────────────────────────────────────────
function setDefaultSelections() {
    const defaultState = "Maharashtra";

    // Crop Recommendation — needs state + district
    ["recState", "advState"].forEach(id => {
        const distId = id === "recState" ? "recDistrict" : "advDistrict";
        const sel = document.getElementById(id);
        if (!sel) return;
        if (supportedStates.includes(defaultState)) {
            sel.value = defaultState;
            onStateChange(id, distId);
        } else if (supportedStates.length > 0) {
            sel.value = supportedStates[0];
            onStateChange(id, distId);
        }
    });

    // Price Prediction — needs state only (NO district)
    const predStateSel = document.getElementById("predState");
    if (predStateSel) {
        predStateSel.value = supportedStates.includes(defaultState) ? defaultState : (supportedStates[0] || "");
    }
}

// ─── Page Navigation ─────────────────────────────────────────────────────────
function showPage(pageId) {
    let cleanId = pageId.replace(/^(view-|page-)/, "");
    if (cleanId === "news") {
        cleanId = "landing";
    }

    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    const target = document.getElementById(`page-${cleanId}`) || document.getElementById(`view-${cleanId}`);
    if (target) {
        target.classList.add("active");
    } else {
        console.warn(`[AgroIntel] Navigation target not found: "page-${cleanId}" or "view-${cleanId}"`);
    }

    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("nav-active"));
    const navMap = { recommendation: "navRecommend", prediction: "navPrediction", advisory: "navAdvisory" };
    if (navMap[cleanId]) document.getElementById(navMap[cleanId])?.classList.add("nav-active");

    window.scrollTo({ top: 0, behavior: "smooth" });
}

const showView   = showPage;
const navigate   = showPage;
const switchPage = showPage;
const openPage   = showPage;

// ─── Theme Toggle ────────────────────────────────────────────────────────────
let lastPriceChartArgs = null;

function toggleTheme() {
    const html = document.documentElement;
    const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    document.getElementById("themeIcon").textContent = next === "dark" ? "dark_mode" : "light_mode";
    // Re-render active chart immediately so legend, axis labels & grid lines adapt to the new theme
    if (activeChart && lastPriceChartArgs && document.getElementById("priceChart")) {
        renderPriceChart(...lastPriceChartArgs);
    }
}

// ─── Health Check ────────────────────────────────────────────────────────────
async function checkHealth() {
    const badge = document.getElementById("sysBadge");
    const text  = document.getElementById("sysText");
    try {
        const res = await fetch("/health");
        if (res.ok) {
            const data = await res.json();
            const ok = data.status === "healthy";
            text.textContent = ok ? "System Ready" : "System Degraded";
            badge.classList.toggle("badge-warn", !ok);
        } else {
            text.textContent = "API Unavailable";
            badge.classList.add("badge-warn");
        }
    } catch {
        text.textContent = "Offline";
        badge.classList.add("badge-warn");
    }
}

// ─── Crop Recommendation ─────────────────────────────────────────────────────
async function submitCropRec(event) {
    event.preventDefault();
    const btn   = document.getElementById("btnRec");
    const spin  = document.getElementById("recSpin");
    setLoading(btn, spin, true);

    const state    = document.getElementById("recState").value;
    const district = document.getElementById("recDistrict").value;
    const season   = document.getElementById("recSeason").value;

    if (!state || !district) {
        showToast("Please select both a State and a District.", "error");
        setLoading(btn, spin, false);
        return;
    }

    const payload = { state, district, season };

    const n        = parseFloat(document.getElementById("recN").value);
    const p        = parseFloat(document.getElementById("recP").value);
    const k        = parseFloat(document.getElementById("recK").value);
    const ph       = parseFloat(document.getElementById("recPh").value);
    const temp     = parseFloat(document.getElementById("recTemp")?.value);
    const humidity = parseFloat(document.getElementById("recHumidity")?.value);
    const rainfall = parseFloat(document.getElementById("recRainfall")?.value);
    const prev     = document.getElementById("recPrevCrop")?.value?.trim();

    if (!isNaN(n))        payload.n = n;
    if (!isNaN(p))        payload.p = p;
    if (!isNaN(k))        payload.k = k;
    if (!isNaN(ph))       payload.soil_ph = ph;
    if (!isNaN(temp))     payload.temperature = temp;
    if (!isNaN(humidity)) payload.humidity = humidity;
    if (!isNaN(rainfall)) payload.rainfall = rainfall;
    if (prev)             payload.previous_crop = prev;

    try {
        const res = await fetch("/api/phase6/recommend", {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(payload),
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: "Request failed" }));
            throw new Error(err.detail || "Recommendation failed. Please try again.");
        }
        const data = await res.json();
        renderRecResults(data);
    } catch (err) {
        showToast(err.message, "error");
        document.getElementById("recResults").innerHTML = errorCard(err.message);
    } finally {
        setLoading(btn, spin, false);
    }
}

// ─── Season Display Mapping & Sanitization ──────────────────────────────────
const SEASON_DISPLAY_MAP = {
    "Kharif": "Rainy Season",
    "Rabi": "Winter Season",
    "Zaid": "Summer Season",
    "Summer": "Summer Season",
    "Rainy": "Rainy Season",
    "Winter": "Winter Season",
    "Whole Year": "Whole Year / Perennial"
};

function formatSeasonLabel(season) {
    if (!season) return "";
    return SEASON_DISPLAY_MAP[season] || season;
}

function sanitizeSeasonText(text) {
    if (!text || typeof text !== 'string') return text;
    return text
        .replace(/\bKharif\b/gi, "Rainy Season")
        .replace(/\bRabi\b/gi, "Winter Season")
        .replace(/\bZaid\b/gi, "Summer Season");
}

function getWaterNeed(cropName, rec) {
    const c = (cropName || '').toLowerCase();
    const mm = (rec.water_requirement_mm || rec.water_notes || '').toLowerCase().replace(/,/g, '');
    if (mm.includes('high') || /\b(1[0-9]{3}|[2-4][0-9]{3})\s*mm\b/.test(mm) || mm.includes('1000') || mm.includes('1200') || mm.includes('1500') || mm.includes('2000')) {
        return 'High';
    }
    if (mm.includes('low') || /\b([2-4][0-9]{2})\s*mm\b/.test(mm) || mm.includes('300') || mm.includes('200') || mm.includes('400')) {
        return 'Low';
    }
    const highWaterCrops = ['rice', 'paddy', 'sugarcane', 'banana', 'jute'];
    const lowWaterCrops = ['jowar', 'bajra', 'ragi', 'millet', 'gram', 'chickpea', 'moong', 'urad', 'horse-gram', 'moth', 'mustard', 'lentil', 'castor'];
    if (highWaterCrops.some(h => c.includes(h))) return 'High';
    if (lowWaterCrops.some(l => c.includes(l))) return 'Low';
    return 'Medium';
}

function getCleanReasons(rec) {
    let reasons = [];
    if (Array.isArray(rec.reasons) && rec.reasons.length > 0) {
        reasons = rec.reasons.slice();
    } else if (rec.explanation) {
        reasons = [rec.explanation];
    } else if (rec.nlp_explanation?.why_recommended) {
        reasons = [rec.nlp_explanation.why_recommended];
    } else if (rec.crop_information?.why_grown) {
        reasons = [rec.crop_information.why_grown];
    }

    const cleaned = reasons
        .map(r => sanitizeSeasonText(r)
            .replace(/\bSignature Local Crop\b/gi, 'Historical local crop')
            .replace(/\bguaranteed\b/gi, 'favorable')
            .replace(/\bbest crop\b/gi, 'suitable crop')
            .trim()
        )
        .filter(r => r.length > 0);

    if (cleaned.length === 0) {
        cleaned.push('Agronomically well-suited to local soil texture, rainfall and temperature patterns.');
    }
    return cleaned.slice(0, 2);
}

function renderRecResults(data) {
    const loc  = data.location || {};
    const districtName = loc.district || data.district || '';
    const stateName = loc.state || data.state || '';
    const displaySeason = formatSeasonLabel(data.season);
    const rawRecs = data.recommendations || [];

    if (rawRecs.length === 0) {
        const msg = sanitizeSeasonText(data.message || "No suitable candidate crops found for the specified conditions.");
        document.getElementById("recResults").innerHTML = `
            <div class="placeholder-card glass-card">
                <span class="material-symbols-rounded ph-icon-sym">grass</span>
                <h3>No Crops Recommended</h3>
                <p>${msg}</p>
                <p style="font-size:0.78rem;opacity:0.65;margin-top:8px">Try adjusting seasonal or soil parameters.</p>
            </div>`;
        return;
    }

    // 1. Deduplicate Paddy and Rice & filter duplicate entries
    const seenCrops = new Set();
    const dedupedRecs = [];
    for (const rec of rawRecs) {
        let cropName = (rec.crop || '').trim();
        if (cropName.toLowerCase() === 'paddy') {
            cropName = 'Rice';
        }
        const key = cropName.toLowerCase();
        if (seenCrops.has(key)) {
            continue;
        }
        seenCrops.add(key);
        rec.displayCrop = cropName;
        dedupedRecs.push(rec);
    }

    const recs = dedupedRecs.slice(0, 5);
    const rankColors = ["first-rank", "second-rank", "third-rank", "", ""];

    const recHtml = recs.map((rec, i) => {
        const rank = i + 1;
        const cropTitle = rec.displayCrop || rec.crop;

        // Suitability score (calibrated final score or agronomic score)
        let suitabilityScore = null;
        if (typeof rec.final_score === 'number') {
            suitabilityScore = Math.round(rec.final_score);
        } else if (typeof rec.agronomic_suitability_score === 'number') {
            suitabilityScore = Math.round(rec.agronomic_suitability_score);
        }
        const suitabilityDisplay = suitabilityScore !== null ? `${suitabilityScore}%` : 'High Match';

        // Water requirement: Low, Medium, High
        const waterNeed = getWaterNeed(cropTitle, rec);
        const waterColor = waterNeed === 'Low' ? 'var(--accent-sky)' : waterNeed === 'Medium' ? 'var(--accent-lime)' : 'var(--accent-pos)';

        // 1-2 Clean, evidence-based reasons
        const cleanReasons = getCleanReasons(rec);
        const reasonsHtml = cleanReasons.map(r => `
            <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:4px">
                <span style="color:#22c55e;font-weight:700;line-height:1.4">✓</span>
                <span style="color:var(--text-secondary);line-height:1.4">${r}</span>
            </div>
        `).join('');

        // Local production evidence
        const dev = rec.district_cultivation_evidence;
        let evidenceHtml = '';
        if (dev && dev.geographic_level === 'DISTRICT_LEVEL' && (dev.annual_average_area_ha || dev.annual_average_production_tonnes || dev.season_reported_annual_area_ha)) {
            const hasSeasonal = typeof dev.season_reported_annual_area_ha === 'number' && dev.season_reported_annual_area_ha > 0;
            const areaNum = hasSeasonal ? dev.season_reported_annual_area_ha : dev.annual_average_area_ha;
            const prodNum = (hasSeasonal && typeof dev.season_reported_annual_production_tonnes === 'number' && dev.season_reported_annual_production_tonnes > 0)
                ? dev.season_reported_annual_production_tonnes
                : dev.annual_average_production_tonnes;
            const area = areaNum ? `${Math.round(areaNum).toLocaleString('en-IN')} ha/yr` : '';
            const prod = prodNum ? `${Math.round(prodNum).toLocaleString('en-IN')} tonnes/yr` : '';
            const scopeLbl = hasSeasonal ? `${displaySeason} avg.` : 'Annual avg. (all seasons)';
            const period = dev.latest_verified_year ? `DES records through ${dev.latest_verified_year}` : (dev.historical_period_label || 'Verified records');
            const parts = [area, prod].filter(Boolean).join(' • ');
            evidenceHtml = `
                <div style="font-size:0.75rem;color:var(--accent-sky);display:flex;align-items:center;gap:6px;margin-top:10px;padding-top:8px;border-top:1px solid var(--border-divider)">
                    <span class="material-symbols-rounded" style="font-size:1rem;color:var(--accent-sky)">verified</span>
                    <span><strong>District Production Evidence (${scopeLbl}):</strong> ${parts} (${period})</span>
                </div>`;
        } else {
            evidenceHtml = `
                <div style="font-size:0.75rem;color:var(--text-muted);display:flex;align-items:center;gap:6px;margin-top:10px;padding-top:8px;border-top:1px solid var(--border-divider)">
                    <span class="material-symbols-rounded" style="font-size:1rem;color:var(--text-muted)">info</span>
                    <span>Local production data unavailable</span>
                </div>`;
        }

        return `
        <div class="rec-card glass-card ${rankColors[i] || ''}" style="margin-bottom:14px;padding:16px 20px">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">
                <div style="display:flex;align-items:center;gap:12px">
                    <span class="rec-rank" style="font-size:1.1rem;font-weight:800;color:var(--accent-lime);background:rgba(163,230,53,0.12);border:1px solid rgba(163,230,53,0.3);padding:3px 10px;border-radius:18px">#${rank}</span>
                    <div>
                        <h3 class="rec-crop-name" style="margin:0;font-size:1.25rem;color:var(--text-primary)">${cropTitle}</h3>
                        <div style="font-size:0.78rem;color:var(--text-muted);margin-top:2px">
                            Season: <strong style="color:var(--text-secondary)">${displaySeason}</strong> • 
                            Water Need: <strong style="color:${waterColor}">${waterNeed}</strong>
                        </div>
                    </div>
                </div>
                <div style="text-align:right">
                    <div style="font-size:0.7rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.04em">Suitability</div>
                    <div style="font-size:1.25rem;font-weight:800;color:var(--accent-lime)">${suitabilityDisplay}</div>
                </div>
            </div>

            <!-- Why Recommended -->
            <div style="margin-top:12px;padding:10px 12px;background:var(--surface-subtle);border:1px solid var(--border-divider);border-radius:6px;font-size:0.82rem">
                <div style="font-size:0.72rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.04em;font-weight:700;margin-bottom:6px">Why Recommended:</div>
                ${reasonsHtml}
            </div>

            <!-- Local Production Evidence -->
            ${evidenceHtml}
        </div>`;
    }).join('');

    document.getElementById("recResults").innerHTML = `
        <div class="rec-header-row" style="margin-bottom:16px">
            <h3 style="margin:0;font-size:1.25rem;color:var(--text-primary)">Recommended Crops for <strong>${districtName}</strong>, ${stateName}</h3>
            <p class="rec-season-tag" style="font-size:0.8rem;color:var(--text-muted);margin-top:4px">Growing Season: ${displaySeason} • Ranked by agronomic and climate suitability</p>
        </div>
        ${recHtml}`;
}



// ─── Price Prediction ─────────────────────────────────────────────────────────
// IMPORTANT: This function calls ONLY /api/predict — never /api/phase6/recommend
// District is NOT used in price prediction.
let currentPredRequestId = 0;

async function submitPricePred(event) {
    if (event && event.preventDefault) event.preventDefault();
    const btn  = document.getElementById("btnPred");
    const spin = document.getElementById("predSpin");
    if (btn && spin) setLoading(btn, spin, true);

    const cropSelect    = document.getElementById("predCrop");
    const stateSelect   = document.getElementById("predState");
    const horizonSelect = document.getElementById("predHorizon");

    const crop    = cropSelect ? cropSelect.value : "wheat";
    const state   = stateSelect ? stateSelect.value : "";
    const horizon = horizonSelect ? horizonSelect.value : "30";

    if (!crop) {
        showToast("Please select a crop.", "error");
        if (btn && spin) setLoading(btn, spin, false);
        return;
    }

    const availRow = getAvailabilityRow(crop, state);
    if (availRow && availRow.status === "UNAVAILABLE") {
        showToast(`Market data unavailable for ${capitalize(crop)} in ${state}.`, "info");
        if (btn && spin) setLoading(btn, spin, false);
        return;
    }

    const requestId = ++currentPredRequestId;
    const predResultsEl = document.getElementById("predResults");
    if (activeChart) {
        activeChart.destroy();
        activeChart = null;
    }
    lastPriceChartArgs = null;
    if (predResultsEl && predResultsEl.innerHTML.trim()) {
        predResultsEl.classList.add("results-stale");
    }

    try {
        let predUrl = `/api/predict?crop=${encodeURIComponent(crop)}&horizon_days=${horizon}`;
        if (state) predUrl += `&state=${encodeURIComponent(state)}`;

        const predRes = await fetch(predUrl);
        if (!predRes.ok) {
            const err = await predRes.json().catch(() => ({ detail: "Prediction request failed." }));
            throw new Error(err.detail || "Price forecast could not be retrieved.");
        }
        const predData = await predRes.json();

        if (requestId !== currentPredRequestId) {
            return;
        }

        renderPredResults(predData, crop, parseInt(horizon), state);
        if (predResultsEl) predResultsEl.classList.remove("results-stale");

    } catch (err) {
        if (requestId === currentPredRequestId) {
            showToast(err.message, "error");
            if (predResultsEl) {
                predResultsEl.classList.remove("results-stale");
                predResultsEl.innerHTML = errorCard(err.message);
            }
        }
    } finally {
        if (requestId === currentPredRequestId && btn && spin) {
            setLoading(btn, spin, false);
        }
    }
}

window.selectHorizon = function(newHorizon) {
    const horizonSelect = document.getElementById("predHorizon");
    if (horizonSelect) {
        horizonSelect.value = newHorizon;
    }
    submitPricePred();
};

/**
 * renderPredResults — Farmer-Friendly Clean Forecast Results
 * Preserves ONLY:
 * 1. Farmer-friendly 3-stat summary (Current Mandi Price, Expected Price, Expected Change)
 * 2. Horizon tab selector & simplified, obvious-boundary Price Chart
 * 3. Official Agmarknet Mandi & Variety Breakdown (preserved exactly)
 */
function renderPredResults(predData, crop, horizon, inputState) {
    const isPredAvailable = predData.available === true &&
                            typeof predData.predicted_price === 'number';

    const curPriceNum  = typeof predData.current_price === 'number'   ? predData.current_price   : null;
    const predPriceNum = typeof predData.predicted_price === 'number' ? predData.predicted_price : null;
    const isMandiAvailable = typeof curPriceNum === 'number';

    const obsDate = predData.observation_date || predData.price_cached_time?.split('T')[0] || '—';
    const mktName = predData.market_name || predData.market?.market_name || predData.market || inputState || '—';

    // State context resolution
    const activeState = (inputState && inputState.toLowerCase() !== 'all')
        ? inputState
        : (predData.state && predData.state.toLowerCase() !== 'all' ? predData.state : 'National Benchmark');
    const isNationalScope = !inputState || inputState.toLowerCase() === 'all' || activeState.toLowerCase().includes('national');
    const stateLabel = isNationalScope ? 'National Benchmark' : activeState;

    const pt = predData.price_transparency || predData.market?.price_transparency || {};
    const ptObsDate = pt.observation_date || obsDate || '—';

    // Multi-tier prices resolution
    const farmGatePrice = (typeof pt.farm_gate_modal_price === 'number')
        ? pt.farm_gate_modal_price
        : ((typeof predData.farm_gate_modal_price === 'number')
            ? predData.farm_gate_modal_price
            : ((typeof predData.market?.farm_gate_modal_price === 'number') ? predData.market.farm_gate_modal_price : curPriceNum));

    const displaySpotNum = farmGatePrice != null ? farmGatePrice : curPriceNum;

    const diffVal = (displaySpotNum != null && predPriceNum != null) ? (predPriceNum - displaySpotNum) : null;
    const changePct = (displaySpotNum != null && predPriceNum != null && displaySpotNum > 0)
        ? (((predPriceNum - displaySpotNum) / displaySpotNum) * 100.0)
        : null;

    // Filter district records strictly by requested state
    const rawDistrictRecs = (Array.isArray(pt.district_breakdown) && pt.district_breakdown.length > 0)
        ? pt.district_breakdown
        : ((Array.isArray(predData.district_breakdown) && predData.district_breakdown.length > 0)
            ? predData.district_breakdown
            : ((Array.isArray(pt.contributing_records) && pt.contributing_records.length > 0)
                ? pt.contributing_records
                : (Array.isArray(predData.contributing_records) ? predData.contributing_records : [])));

    const districtRecs = rawDistrictRecs.filter(r => {
        if (isNationalScope) return true;
        const rState = (r.state || '').trim().toLowerCase();
        const reqStateLower = activeState.trim().toLowerCase();
        return !rState || rState === reqStateLower || rState === 'all';
    });

    const isStateAggregateOnly = districtRecs.length === 0 || districtRecs.every(r => !r.district || r.market_type === 'State-Level Aggregate' || String(r.market || '').includes('State Composite') || String(r.market || '').includes('State-Level Aggregated'));
    const districtRows = isStateAggregateOnly ? '' : districtRecs.map(r => `
        <tr style="border-bottom:1px solid var(--border-divider)">
            <td style="padding:8px 10px;font-weight:600;color:var(--text-primary)">${r.district || '—'}</td>
            <td style="color:var(--text-secondary)">${r.market || 'APMC Yard'}</td>
            <td style="color:var(--text-muted)">${r.variety || 'Standard'}</td>
            <td class="num" style="color:var(--text-primary);font-weight:700">₹${Math.round(r.modal_price || r.price || 0).toLocaleString('en-IN')}</td>
            <td class="num" style="color:var(--text-muted)">${r.arrival_tonnes != null ? r.arrival_tonnes + ' MT' : (r.arrival_quantity_qtl != null ? r.arrival_quantity_qtl + ' q' : '—')}</td>
            <td class="num" style="color:var(--text-muted)">${formatDate(r.observation_date || ptObsDate)}</td>
            <td><span class="scope-pill ${(r.market_type || '').includes('Terminal') ? 'terminal' : ''}">${r.market_type || 'Production APMC'}</span></td>
        </tr>
    `).join('');

    const cropDisplay = capitalize(crop);

    const recAction = predData.recommendation || predData.advisory?.decision || (isPredAvailable ? 'WAIT' : null);
    const recReason = predData.recommendation_reason || predData.advisory?.reason || 
        (recAction === 'HOLD' ? 'The forecast suggests the price may rise enough to justify waiting after estimated holding costs. Future prices are not guaranteed.' :
         recAction === 'SELL' ? 'The expected price increase may not cover the estimated cost of holding the crop, so selling now may be preferable under the configured rules.' :
         'The available price data is stale or insufficient for a reliable recommendation. Check again when updated market data is available.');

    const storageCostPct = typeof predData.storage_cost_pct === 'number' 
        ? predData.storage_cost_pct 
        : (typeof predData.decision_score?.estimated_storage_cost_percent === 'number' 
            ? predData.decision_score.estimated_storage_cost_percent 
            : null);

    const recColor = recAction === 'HOLD' ? 'var(--accent-pos)' : (recAction === 'SELL' ? 'var(--accent-neg)' : 'var(--accent-warn)');
    const recBg = recAction === 'HOLD' ? 'rgba(34,197,94,0.14)' : (recAction === 'SELL' ? 'rgba(239,68,68,0.14)' : 'rgba(245,158,11,0.14)');
    const recBorder = recAction === 'HOLD' ? '#22c55e' : (recAction === 'SELL' ? '#ef4444' : '#f59e0b');

    const formattedDiff = (diffVal !== null && changePct !== null)
        ? `${diffVal >= 0 ? '+' : '−'}₹${Math.round(Math.abs(diffVal)).toLocaleString('en-IN')}`
        : null;
    const formattedPct = (diffVal !== null && changePct !== null)
        ? `${diffVal >= 0 ? '+' : '−'}${Math.abs(changePct).toFixed(1)}%`
        : null;
    const deltaColor = diffVal !== null && diffVal >= 0 ? 'var(--accent-pos)' : 'var(--accent-neg)';

    const rawSrc = String(predData.price_data_source || '').toLowerCase();
    const sourceDisplay = rawSrc === 'agmarknet_v2_live'
        ? 'Agmarknet 2.0 (Official Live APMC)'
        : (rawSrc === 'api_data_gov_in'
            ? 'data.gov.in (Official APMC)'
            : (rawSrc.includes('historical') || rawSrc.includes('tail')
                ? 'Agmarknet Official Historical Archive'
                : (rawSrc === 'cached_api'
                    ? 'Cached Official APMC Response'
                    : 'Official State APMC Rate Unavailable')));

    // ── Assemble Clean Institutional HTML ────────────────────────────────────
    const html = `
        <!-- 1. Price Summary Card -->
        <div class="glass-card" style="padding:20px 22px;margin-bottom:16px">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px;flex-wrap:wrap;gap:8px">
                <div>
                    <h3 style="margin:0;font-size:1.25rem;font-weight:700;letter-spacing:-0.015em;color:var(--text-primary)">${cropDisplay} Price Forecast</h3>
                    <div class="pro-meta-row" style="margin-top:5px;flex-wrap:wrap;gap:6px">
                        <span class="material-symbols-rounded pro-inline-icon">location_on</span>
                        <span>State: <strong style="color:var(--text-primary);font-weight:600">${stateLabel}</strong></span>
                        ${obsDate !== '—' ? `<span style="color:var(--text-muted)">•</span><span>Observed: <strong style="color:var(--text-primary);font-weight:600">${formatDate(obsDate)}</strong></span>` : ''}
                        ${typeof predData.data_age_days === 'number' ? `<span class="scope-pill ${predData.data_age_days <= 2 ? '' : 'terminal'}">${predData.data_age_days === 0 ? 'Live Today' : predData.data_age_days + 'd old'}</span>` : ''}
                    </div>
                    <div style="font-size:0.72rem;color:var(--text-muted);margin-top:4px">
                        Source: <strong style="color:var(--text-secondary)">${sourceDisplay}</strong>
                        ${typeof predData.data_age_days === 'number' && predData.data_age_days > 0 ? ' • Using latest reliable observation' : ''}
                    </div>
                </div>
            </div>

            <div class="pro-kpi-grid">
                <!-- Current Mandi Price -->
                <div class="pro-kpi-card">
                    <div class="pro-kpi-label">Current Mandi Price</div>
                    ${displaySpotNum != null ? `
                    <div class="pro-kpi-value" style="color:var(--text-primary)">₹${Math.round(displaySpotNum).toLocaleString('en-IN')}<span class="pro-kpi-unit">/ quintal</span></div>
                    <div class="pro-kpi-sub">Observed ${formatDate(obsDate)}</div>
                    ` : `
                    <div class="pro-kpi-value" style="font-size:1.05rem;color:var(--text-muted);font-style:italic">Price Unavailable</div>
                    `}
                </div>

                <!-- Expected Price at Selected Horizon -->
                <div class="pro-kpi-card">
                    <div class="pro-kpi-label">Expected Price (${horizon} Days)</div>
                    ${isPredAvailable ? `
                    <div class="pro-kpi-value" style="color:var(--accent-forecast)">₹${Math.round(predPriceNum).toLocaleString('en-IN')}<span class="pro-kpi-unit">/ quintal</span></div>
                    <div class="pro-kpi-sub" style="color:var(--accent-forecast);opacity:0.9">Estimated Forecast</div>
                    ` : `
                    <div class="pro-kpi-value" style="font-size:1.05rem;color:var(--text-muted);font-style:italic">Forecast Unavailable</div>
                    `}
                </div>

                <!-- Expected Change -->
                <div class="pro-kpi-card">
                    <div class="pro-kpi-label">Expected Change</div>
                    ${formattedDiff ? `
                    <div class="pro-kpi-value" style="color:${deltaColor}">
                        ${formattedDiff}
                        <span style="font-size:0.88rem;font-weight:600;margin-left:3px">(${formattedPct})</span>
                    </div>
                    <div class="pro-kpi-sub">Over ${horizon}-day horizon</div>
                    ` : `
                    <div class="pro-kpi-value" style="font-size:1.05rem;color:var(--text-muted)">—</div>
                    `}
                </div>
            </div>
        </div>

        <!-- 2. Market Recommendation (SELL / HOLD / WAIT) -->
        ${recAction ? `
        <div class="glass-card" style="padding:20px 22px;margin-bottom:16px;border-left:3px solid ${recBorder}">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:10px">
                <div style="display:flex;align-items:center;gap:10px">
                    <span class="pro-kpi-label">Market Recommendation</span>
                    <span style="font-size:0.82rem;font-weight:700;padding:4px 12px;border-radius:6px;background:${recBg};border:1px solid ${recBorder}55;color:${recColor};letter-spacing:0.06em">${recAction}</span>
                </div>
                <div style="font-size:0.75rem;color:var(--text-muted)">
                    Forecast Horizon: <strong style="color:var(--text-primary);font-weight:600">${horizon} Days</strong>
                </div>
            </div>

            <div style="font-size:0.9rem;color:var(--text-secondary);line-height:1.58;margin-bottom:14px">
                ${recReason}
            </div>
            ${predData.volatility_warning ? `
            <div style="margin-bottom:12px;padding:9px 12px;border-radius:6px;background:rgba(245,158,11,0.10);border:1px solid rgba(245,158,11,0.35);font-size:0.78rem;color:var(--accent-warn);display:flex;align-items:flex-start;gap:7px">
                <span class="material-symbols-rounded" style="font-size:1rem;flex-shrink:0">warning</span>
                <span>${predData.volatility_warning}</span>
            </div>` : ''}

            <!-- Decision Inputs Breakdown -->
            <div class="pro-rec-strip">
                <div>
                    <div class="pro-kpi-label" style="font-size:0.65rem">Current Mandi Price</div>
                    <div class="pro-rec-strip-val" style="color:var(--text-primary)">
                        ${displaySpotNum != null ? `₹${Math.round(displaySpotNum).toLocaleString('en-IN')} <span style="font-size:0.7rem;font-weight:500;color:var(--text-muted)">/ qtl</span>` : '—'}
                    </div>
                </div>
                <div>
                    <div class="pro-kpi-label" style="font-size:0.65rem">Expected Price (${horizon}d)</div>
                    <div class="pro-rec-strip-val" style="color:var(--accent-forecast)">
                        ${isPredAvailable ? `₹${Math.round(predPriceNum).toLocaleString('en-IN')} <span style="font-size:0.7rem;font-weight:500;color:var(--text-muted)">/ qtl</span>` : '—'}
                    </div>
                </div>
                <div>
                    <div class="pro-kpi-label" style="font-size:0.65rem">Expected Change</div>
                    <div class="pro-rec-strip-val" style="color:${deltaColor}">
                        ${formattedDiff ? `${formattedDiff} (${formattedPct})` : '—'}
                    </div>
                </div>
                ${storageCostPct != null ? `
                <div>
                    <div class="pro-kpi-label" style="font-size:0.65rem">Est. Holding Cost</div>
                    <div class="pro-rec-strip-val" style="color:var(--accent-warn)">${storageCostPct.toFixed(1)}%</div>
                </div>` : ''}
            </div>

            <div class="pro-meta-row" style="font-size:0.71rem;color:var(--text-muted)">
                <span class="material-symbols-rounded pro-inline-icon" style="font-size:0.9rem">info</span>
                <span>Model-based guidance using configured decision rules and estimated holding decay. Future prices and profits are not guaranteed.</span>
            </div>
        </div>` : ''}

        <!-- 3. Price Forecast Graph (1 Observed Starting Point + N Future Predictions) -->
        ${isPredAvailable ? `
        <div class="chart-box glass-card" style="margin-bottom:18px;padding:20px 22px">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:10px">
                <div>
                    <h4 style="margin:0;font-size:0.98rem;font-weight:700;color:var(--text-primary)">Price Forecast (${horizon} Days)</h4>
                    <div style="font-size:0.75rem;color:var(--text-muted);margin-top:2px">Starts at current observation (${formatDate(obsDate)}) • ${horizon} predicted daily points</div>
                </div>
                <div class="horizon-btn-group">
                    <button type="button" class="horizon-btn ${horizon === 7 ? 'active' : ''}" onclick="selectHorizon(7)">7 Days</button>
                    <button type="button" class="horizon-btn ${horizon === 15 ? 'active' : ''}" onclick="selectHorizon(15)">15 Days</button>
                    <button type="button" class="horizon-btn ${horizon === 30 ? 'active' : ''}" onclick="selectHorizon(30)">30 Days</button>
                    <button type="button" class="horizon-btn ${horizon === 60 ? 'active' : ''}" onclick="selectHorizon(60)">60 Days</button>
                    <button type="button" class="horizon-btn ${horizon === 90 ? 'active' : ''}" onclick="selectHorizon(90)">90 Days</button>
                </div>
            </div>
            <div style="height:360px;position:relative;padding-bottom:6px">
                <canvas id="priceChart"></canvas>
            </div>
            <div class="pro-meta-row" style="width:100%;justify-content:center;font-size:0.73rem;color:var(--text-muted);margin-top:14px;padding-top:10px;border-top:1px solid var(--border-divider);text-align:center">
                <span class="material-symbols-rounded pro-inline-icon" style="font-size:0.92rem">info</span>
                <span>Predicted prices are estimates based on historical market data and are intended for analysis and decision support. Actual market prices may vary.</span>
            </div>
        </div>` : `
        <div class="glass-card" style="margin-bottom:18px;padding:18px 22px">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px">
                <div>
                    <h4 style="margin:0;font-size:0.96rem;font-weight:700;color:var(--text-primary)">${predData.status === 'INSUFFICIENT_STATE_DATA' ? 'State-Specific Forecast Unavailable' : 'Live Forecast Temporarily Paused'}</h4>
                    <div style="font-size:0.76rem;color:var(--text-muted);margin-top:3px">${predData.status === 'INSUFFICIENT_STATE_DATA' ? `Insufficient official APMC price history for ${cropDisplay} in ${stateLabel}. No national estimate is shown as a state price. View a verified past out-of-sample demo instead.` : 'Recent historical reporting dates contain gaps for this state-crop series. View a verified past out-of-sample forecast demo (Predicted vs Actual) instead.'}</div>
                </div>
                <button type="button" class="horizon-btn active" onclick="loadDemoBacktest('${crop}', '${stateLabel}', ${Math.min(horizon, 30)})">View Historical Verification Demo</button>
            </div>
            <div id="demoBacktestContainer" style="margin-top:14px"></div>
        </div>`}

        <!-- 4. Official Agmarknet Mandi & Variety Breakdown -->
        <div class="glass-card mandi-breakdown-card" style="padding:20px 22px;margin-bottom:18px">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:6px">
                <span style="font-size:0.78rem;font-weight:700;color:var(--text-primary);text-transform:uppercase;letter-spacing:0.06em">Official Agmarknet Mandi & Variety Breakdown</span>
                <span style="font-size:0.73rem;color:var(--text-muted)">${isStateAggregateOnly ? 'State-Level Aggregate' : `${districtRecs.length} Reporting Mandi Yard${districtRecs.length !== 1 ? 's' : ''}`}</span>
            </div>
            ${districtRows ? `
            <div class="pro-table-wrap">
                <table class="pro-table">
                    <thead>
                        <tr>
                            <th>District</th>
                            <th>APMC Market Yard</th>
                            <th>Variety</th>
                            <th>Modal Rate</th>
                            <th>Arrival</th>
                            <th>Date</th>
                            <th>Market Scope</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${districtRows}
                    </tbody>
                </table>
            </div>` : `
            <div class="pro-table-wrap">
                <table class="pro-table">
                    <thead>
                        <tr>
                            <th>State</th>
                            <th>Market Scope</th>
                            <th>Variety</th>
                            <th>Modal Rate</th>
                            <th>Date</th>
                            <th>Source</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td style="font-weight:600;color:var(--text-primary)">${stateLabel}</td>
                            <td><span class="scope-pill">State-Level Aggregated Wholesale Price</span></td>
                            <td style="color:var(--text-muted)">${predData.variety || 'All Reporting Varieties'}</td>
                            <td class="num" style="color:var(--text-primary);font-weight:700">${displaySpotNum != null ? `₹${Math.round(displaySpotNum).toLocaleString('en-IN')} / qtl` : '—'}</td>
                            <td class="num" style="color:var(--text-muted)">${formatDate(obsDate)}</td>
                            <td style="color:var(--text-muted)">Agmarknet 2.0</td>
                        </tr>
                    </tbody>
                </table>
            </div>`}
        </div>
    `;

    document.getElementById("predResults").innerHTML = html;

    if (isPredAvailable) {
        renderPriceChart(predData, horizon, curPriceNum, obsDate);
    }
}

/**
 * renderPriceChart — Original Clean Green Line Chart
 * Preserves the exact original line/marker style while fixing X/Y axis label spacing and overlap.
 */
function renderPriceChart(data, horizon, curPriceFallback, obsDateStr) {
    lastPriceChartArgs = [data, horizon, curPriceFallback, obsDateStr];
    const ctx = document.getElementById("priceChart");
    if (!ctx) return;

    if (activeChart) {
        activeChart.destroy();
        activeChart = null;
    }

    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const chartLegendColor = isLight ? "#1e293b" : "rgba(255,255,255,0.85)";
    const chartTickColor = isLight ? "#334155" : "#94a3b8";
    const chartGridX = isLight ? "rgba(15,23,42,0.06)" : "rgba(255,255,255,0.04)";
    const chartGridY = isLight ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.05)";
    const pointBorder = isLight ? "#0f172a" : "#ffffff";

    const curPrice = typeof data.current_price === "number" ? data.current_price : (curPriceFallback || 2000.0);

    // 1. Exactly 1 Current Observed Starting Point + N Future Prediction Points (NO old Sep/Oct history!)
    const originDate = data.forecast_origin_date || obsDateStr || new Date().toISOString().split('T')[0];

    let rawFcast = Array.isArray(data.forecast_series) && data.forecast_series.length > 0
        ? data.forecast_series
        : (Array.isArray(data.forecast?.forecast_series) ? data.forecast.forecast_series : []);

    let fcastSeries = [];
    if (rawFcast.length > 0) {
        fcastSeries = rawFcast.slice(0, horizon);
    } else {
        const rawPreds = Array.isArray(data.predictions) ? data.predictions : (data.forecast?.raw_predictions || []);
        const dateLabels = Array.isArray(data.date_labels) ? data.date_labels : [];
        fcastSeries = rawPreds.slice(0, horizon).map((p, idx) => ({
            date: dateLabels[idx] || `Day ${idx + 1}`,
            price: p
        }));
    }

    // 2. Assemble exactly (1 + horizon) plotted points — final point matches predicted_price card exactly
    const labels = [formatDate(originDate)];
    const prices = [Math.round(curPrice)];

    fcastSeries.forEach((item, idx) => {
        labels.push(formatDate(item.date));
        const val = (idx === fcastSeries.length - 1 && typeof data.predicted_price === "number")
            ? Math.round(data.predicted_price)
            : Math.round(item.price);
        prices.push(val);
    });

    const markerRadius = horizon <= 15 ? 4 : horizon <= 30 ? 3 : (c => (c.dataIndex === 0 || c.dataIndex === prices.length - 1 ? 4 : 0));

    activeChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                {
                    label: "Price (₹/quintal)",
                    data: prices,
                    borderColor: "#22c55e",
                    backgroundColor: "rgba(34, 197, 94, 0.08)",
                    borderWidth: 2.5,
                    fill: false,
                    tension: 0,
                    pointRadius: markerRadius,
                    pointHoverRadius: 6,
                    pointBackgroundColor: "#22c55e",
                    pointBorderColor: pointBorder,
                    pointBorderWidth: 1.5,
                }
            ]
        },
        options: {
            animation: { duration: 400 },
            responsive: true,
            maintainAspectRatio: false,
            layout: {
                padding: { top: 6, right: 12, bottom: 10, left: 6 }
            },
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    display: true,
                    position: "top",
                    align: "end",
                    labels: {
                        color: chartLegendColor,
                        font: { size: 11.5, weight: "600" },
                        boxWidth: 14,
                        padding: 12
                    }
                },
                tooltip: {
                    backgroundColor: "rgba(15, 23, 42, 0.95)",
                    titleColor: "#94a3b8",
                    bodyColor: "#f8fafc",
                    borderColor: "rgba(255, 255, 255, 0.15)",
                    borderWidth: 1,
                    padding: 10,
                    callbacks: {
                        title: items => {
                            const idx = items[0].dataIndex;
                            return idx === 0
                                ? `Current Observation • ${items[0].label}`
                                : `Forecast Day ${idx} • ${items[0].label}`;
                        },
                        label: item => {
                            if (item.parsed.y == null) return null;
                            return `Price: ₹${item.parsed.y.toLocaleString('en-IN')} / quintal`;
                        }
                    },
                    filter: item => item.parsed.y != null
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Date",
                        color: chartTickColor,
                        font: { size: 11, weight: "600" },
                        padding: { top: 10 }
                    },
                    ticks: {
                        color: chartTickColor,
                        font: { size: 10.5 },
                        maxRotation: 0,
                        minRotation: 0,
                        autoSkip: true,
                        maxTicksLimit: 7,
                        padding: 6
                    },
                    grid: { color: chartGridX }
                },
                y: {
                    title: {
                        display: true,
                        text: "Price (₹/quintal)",
                        color: chartTickColor,
                        font: { size: 11, weight: "600" },
                        padding: { bottom: 10 }
                    },
                    ticks: {
                        color: chartTickColor,
                        font: { size: 11 },
                        padding: 8,
                        callback: v => `₹${Math.round(v).toLocaleString('en-IN')}`
                    },
                    grid: { color: chartGridY }
                }
            }
        }
    });
}

// ─── Verified Historical Forecasting Demo (Out-of-Sample, NOT Live) ─────────
window.loadDemoBacktest = async function(crop, state, horizon = 30) {
    const box = document.getElementById("demoBacktestContainer");
    if (!box) return;
    box.innerHTML = `<div style="font-size:0.78rem;color:var(--text-muted)">Loading verified historical out-of-sample forecast…</div>`;
    try {
        const res = await fetch(`/api/predict/demo-backtest?crop=${encodeURIComponent(crop)}&state=${encodeURIComponent(state)}&horizon_days=${horizon}`);
        const d = await res.json();
        if (!d.available) {
            box.innerHTML = `<div style="font-size:0.78rem;color:var(--text-muted)">${d.message || 'Demo unavailable.'}</div>`;
            return;
        }
        const m = d.metrics || {};
        box.innerHTML = `
            <div style="padding:12px 14px;border-radius:8px;background:var(--surface-inset);border:1px solid var(--border-subtle);margin-bottom:12px">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px">
                    <span class="scope-pill terminal">Historical Verification Demo (NOT Live Forecast)</span>
                    <span style="font-size:0.72rem;color:var(--text-muted)">Trained ≤ ${formatDate(d.train_cutoff)} • Origin: ${formatDate(d.origin_date)} (${d.state})</span>
                </div>
                <div style="font-size:0.76rem;color:var(--text-secondary)">
                    Origin: <strong>₹${Math.round(d.origin_price).toLocaleString('en-IN')}</strong> →
                    Predicted (${d.horizon_days}d): <strong style="color:var(--accent-forecast)">₹${Math.round(d.predicted_final_price).toLocaleString('en-IN')}</strong>
                    ${d.actual_final_price != null ? ` | Actual: <strong style="color:var(--accent-pos)">₹${Math.round(d.actual_final_price).toLocaleString('en-IN')}</strong>` : ''}
                    ${m.mape_pct != null ? ` • MAPE: <strong>${m.mape_pct}%</strong> (MAE ₹${m.mae})` : ''}
                </div>
            </div>
            <div style="height:300px;position:relative">
                <canvas id="demoBacktestChart"></canvas>
            </div>
        `;
        const ctx = document.getElementById("demoBacktestChart");
        const isLight = document.documentElement.getAttribute("data-theme") === "light";
        const tickC = isLight ? "#334155" : "#94a3b8";
        const labels = d.forecast_series.map(p => formatDate(p.date));
        new Chart(ctx, {
            type: "line",
            data: {
                labels,
                datasets: [
                    { label: "Actual Observed (₹/qtl)", data: d.actual_series.map(p => p.price), borderColor: "#22c55e", borderWidth: 2.2, tension: 0.15, pointRadius: 2.5 },
                    { label: "Out-of-Sample Forecast (₹/qtl)", data: d.forecast_series.map(p => p.price), borderColor: "#60a5fa", borderDash: [5, 4], borderWidth: 2.2, tension: 0.15, pointRadius: 2.5 }
                ]
            },
            options: {
                responsive: true, maintainAspectRatio: false,
                plugins: { legend: { labels: { color: tickC, font: { size: 11 } } } },
                scales: {
                    x: { ticks: { color: tickC, maxRotation: 0, autoSkip: true, maxTicksLimit: 7 }, grid: { display: false } },
                    y: { ticks: { color: tickC, callback: v => `₹${Math.round(v).toLocaleString('en-IN')}` }, grid: { color: isLight ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.05)" } }
                }
            }
        });
    } catch (e) {
        box.innerHTML = `<div style="font-size:0.78rem;color:var(--accent-neg)">Failed to load historical demo: ${e.message}</div>`;
    }
};

// ─── Farmer Advisory ─────────────────────────────────────────────────────────
let currentAdvRequestId = 0;

async function submitAdvisory(event) {
    if (event && event.preventDefault) event.preventDefault();
    const requestId = ++currentAdvRequestId;
    const btn  = document.getElementById("btnAdv");
    const spin = document.getElementById("advSpin");
    const advResultsEl = document.getElementById("advResults");
    if (advResultsEl) advResultsEl.classList.add("results-stale");
    setLoading(btn, spin, true);

    const payload = {
        state:    document.getElementById("advState").value,
        district: document.getElementById("advDistrict").value,
        season:   document.getElementById("advSeason").value,
    };
    const crop = document.getElementById("advCrop").value;
    if (crop) payload.crop = crop;

    try {
        const res = await fetch("/api/advisory", {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(payload),
        });
        if (requestId !== currentAdvRequestId) return;
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: "Request failed" }));
            throw new Error(err.detail || "Advisory failed. Please try again.");
        }
        const data = await res.json();
        if (requestId !== currentAdvRequestId) return;
        renderAdvisoryResults(data);
        if (advResultsEl) advResultsEl.classList.remove("results-stale");
    } catch (err) {
        if (requestId === currentAdvRequestId) {
            showToast(err.message, "error");
            if (advResultsEl) {
                advResultsEl.classList.remove("results-stale");
                advResultsEl.innerHTML = errorCard(err.message);
            }
        }
    } finally {
        if (requestId === currentAdvRequestId && btn && spin) {
            setLoading(btn, spin, false);
        }
    }
}

function renderAdvisoryResults(data) {
    const priceData = data.price_prediction || {};
    const rawDecision  = priceData.decision;
    const forecastAvail = priceData.forecast_available === true;
    const curPrice      = priceData.current_price;
    const avgPrice      = priceData.predicted_30d_avg;
    const obsDate       = priceData.observation_date;
    const decisionReason = priceData.decision_reason || priceData.farmer_message || "";
    const rawRecs       = data.crop_recommendations || [];

    // Deduplicate Paddy/Rice in recommended crops
    const seenCrops = new Set();
    const dedupedRecs = [];
    for (const rec of rawRecs) {
        let cropName = (rec.crop || '').trim();
        if (cropName.toLowerCase() === 'paddy') cropName = 'Rice';
        const key = cropName.toLowerCase();
        if (seenCrops.has(key)) continue;
        seenCrops.add(key);
        rec.displayCrop = cropName;
        dedupedRecs.push(rec);
    }
    const recs = dedupedRecs.slice(0, 3);

    // Format display values
    const curPriceDisplay  = typeof curPrice === 'number'
        ? `₹${Math.round(curPrice).toLocaleString('en-IN')}/qtl`
        : 'Not available';
    const predPriceDisplay = forecastAvail && typeof avgPrice === 'number'
        ? `₹${Math.round(avgPrice).toLocaleString('en-IN')}/qtl`
        : 'Currently unavailable';

    // Decision display
    let decDisplay = 'Not available';
    let decColor   = 'var(--text-muted)';
    if (rawDecision === 'SELL') { decDisplay = 'SELL'; decColor = 'var(--accent-neg)'; }
    else if (rawDecision === 'HOLD') { decDisplay = 'HOLD'; decColor = 'var(--accent-pos)'; }
    else if (rawDecision === 'WAIT') { decDisplay = 'WAIT'; decColor = 'var(--accent-warn)'; }

    const targetCropTitle = capitalize(data.target_price_crop || '');

    const html = `
        <div class="adv-summary glass-card" style="padding:16px 20px;margin-bottom:16px">
            <p class="adv-summary-text" style="margin:0;font-size:0.95rem;line-height:1.5;color:var(--text-primary)">${sanitizeSeasonText(data.combined_summary || "Advisory generated.")}</p>
        </div>

        ${recs.length > 0 ? `
        <div class="adv-section" style="margin-bottom:16px">
            <h4 style="font-size:0.95rem;color:var(--text-primary);margin-bottom:10px">🌱 Recommended Crops for ${data.district || ''}, ${data.state || ''}</h4>
            <div style="display:flex;flex-direction:column;gap:8px">
                ${recs.map((r, i) => {
                    const waterNeed = getWaterNeed(r.displayCrop || r.crop, r);
                    const cleanReasons = getCleanReasons(r);
                    const scorePct = Math.round(r.suitability_score || r.confidence_score || r.model_confidence || 80);
                    return `
                    <div class="glass-card" style="padding:12px 16px;border-radius:8px">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px">
                            <div style="display:flex;align-items:center;gap:10px">
                                <span style="font-weight:800;color:var(--accent-sky);font-size:0.9rem">#${i+1}</span>
                                <strong style="font-size:1.05rem;color:var(--text-primary)">${r.displayCrop || capitalize(r.crop)}</strong>
                                <span style="font-size:0.75rem;font-weight:700;color:var(--accent-sky);padding:2px 8px;border-radius:4px;background:rgba(56,189,248,0.12)">${scorePct}% Suitability</span>
                            </div>
                            <div style="display:flex;gap:6px;font-size:0.75rem">
                                <span style="padding:2px 7px;border-radius:4px;background:var(--surface-pill);color:var(--text-secondary)">Water: <strong>${waterNeed}</strong></span>
                            </div>
                        </div>
                        <div style="font-size:0.82rem;color:var(--text-muted);line-height:1.4">
                            ${cleanReasons[0] || 'Well-suited to local soil texture and regional seasonal conditions.'}
                        </div>
                    </div>`;
                }).join('')}
            </div>
        </div>` : ''}

        <div class="adv-market glass-card" style="padding:16px;border-radius:8px">
            <h4 style="margin:0 0 12px 0;font-size:0.95rem;color:var(--text-primary)">📈 Market Analysis — ${targetCropTitle}</h4>
            <div class="adv-market-grid">
                <div class="adv-metric">
                    <span class="adv-m-lbl">Current Mandi Price</span>
                    <span class="adv-m-val">${curPriceDisplay}</span>
                    ${obsDate ? `<div style="font-size:0.72rem;color:var(--text-muted);margin-top:2px">Observed: ${formatDate(obsDate)}</div>` : ''}
                </div>
                <div class="adv-metric">
                    <span class="adv-m-lbl">30-Day Forecast</span>
                    <span class="adv-m-val" style="color:${forecastAvail ? 'var(--accent-lime)' : 'var(--text-muted)'}">${predPriceDisplay}</span>
                    ${forecastAvail ? `<div style="font-size:0.72rem;color:var(--accent-lime);margin-top:2px">Estimated Forecast</div>` : ''}
                </div>
                <div class="adv-metric">
                    <span class="adv-m-lbl">Market Decision</span>
                    <span class="adv-m-val" style="color:${decColor};font-weight:700">${decDisplay}</span>
                </div>
            </div>
            ${(forecastAvail && rawDecision && decisionReason) ? `
            <div style="margin-top:12px;padding:10px 14px;background:var(--surface-subtle);border:1px solid var(--border-subtle);border-radius:8px;font-size:0.84rem;color:var(--text-secondary);line-height:1.45">
                💡 <strong>Advisory:</strong> ${decisionReason}
            </div>` : ''}
            ${!forecastAvail ? `
            <div style="margin-top:12px;padding:10px 14px;background:var(--surface-subtle);border:1px solid var(--border-subtle);border-radius:8px;font-size:0.83rem;color:var(--text-muted);line-height:1.5">
                ℹ️ ${decisionReason || 'A reliable 30-day price forecast is currently unavailable for this crop.'}
            </div>` : ''}
        </div>
    `;

    document.getElementById("advResults").innerHTML = html;
}

// ─── Utility: Format Date ────────────────────────────────────────────────────
function formatDate(dateStr) {
    if (!dateStr || dateStr === '—') return dateStr;
    try {
        const d = new Date(dateStr);
        if (isNaN(d.getTime())) return dateStr;
        return d.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
    } catch {
        return dateStr;
    }
}

// ─── UI Helpers ──────────────────────────────────────────────────────────────
function setLoading(btn, spin, on) {
    if (!btn) return;
    btn.disabled = on;
    btn.style.opacity = on ? "0.7" : "1";
    if (spin) spin.classList.toggle("hidden", !on);
}

function showToast(message, type = "info") {
    const box   = document.getElementById("toastBox");
    if (!box) return;
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    const icons = { success: "check_circle", error: "error", info: "info" };
    toast.innerHTML = `<span class="material-symbols-rounded toast-icon">${icons[type] || "info"}</span><span>${message}</span>`;
    box.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add("show"));
    setTimeout(() => {
        toast.classList.remove("show");
        setTimeout(() => toast.remove(), 350);
    }, 4500);
}

function capitalize(str) {
    return str ? str.charAt(0).toUpperCase() + str.slice(1).toLowerCase() : "";
}

function errorCard(msg) {
    return `<div class="placeholder-card glass-card error-card">
        <div class="ph-icon">⚠️</div>
        <h3>Something went wrong</h3>
        <p>${msg}</p>
    </div>`;
}

