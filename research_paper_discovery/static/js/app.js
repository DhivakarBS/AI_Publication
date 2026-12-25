
const API = "/api";

let currentPage = 0;
const pageSize = 10;
let totalPapers = 0;
let searchTimer = null;
let statusTimer = null;
let phaseTimer = null;
let currentPhase = 0;
let lastTargetCount = 30;


// ---------------- HELPER FUNCTIONS ----------------

function formatNumber(value) {
    return Number(value || 0).toLocaleString("en-IN");
}

function showMessage(message, type = "info") {
    const container = document.getElementById("discoveryMessage");
    container.className = `mt-3 alert alert-${type}`;
    container.textContent = message;
}

function clearMessage() {
    const container = document.getElementById("discoveryMessage");
    container.className = "mt-3";
    container.textContent = "";
}

async function apiRequest(url, options = {}) {
    const response = await fetch(url, options);

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(data.detail || "Something went wrong.");
    }

    return data;
}


// ---------------- DASHBOARD ----------------

async function loadDashboard() {
    try {
        const data = await apiRequest(`${API}/dashboard`);

        // Animated count-up values (real live API numbers only)
        animateCounter(document.getElementById("totalPapers"), Number(data.total_papers || 0));
        animateCounter(document.getElementById("downloadedPapers"), Number(data.downloaded_papers || 0));

        const status = data.pdf_status || {};
        const unavailableCount = status.not_available || 0;
        const failedCount = (status.failed || 0) + (status.invalid || 0);
        const total = Math.max(Number(data.total_papers || 0), 1);

        animateCounter(document.getElementById("unavailablePapers"), unavailableCount);
        animateCounter(document.getElementById("failedPapers"), failedCount);

        const dlPct = Math.round((Number(data.downloaded_papers || 0) / total) * 100);
        const unPct = Math.round((unavailableCount / total) * 100);
        const failPct = Math.round((failedCount / total) * 100);

        const dlPctEl = document.getElementById("downloadedPct");
        if (dlPctEl) dlPctEl.textContent = `${dlPct}% PDF`;

        const donutCircle = document.getElementById("donutPdfCircle");
        const donutVal = document.getElementById("donutPdfValue");
        if (donutCircle) {
            const circumference = 289.03;
            donutCircle.style.strokeDashoffset = String(circumference * (1 - dlPct / 100));
        }
        if (donutVal) donutVal.textContent = `${dlPct}%`;

        const dlBar = document.getElementById("downloadedBar");
        const unBar = document.getElementById("unavailableBar");
        const failBar = document.getElementById("failedBar");
        if (dlBar) dlBar.style.width = `${dlPct}%`;
        if (unBar) unBar.style.width = `${unPct}%`;
        if (failBar) failBar.style.width = `${failPct}%`;

        renderSources(data.sources || []);
        renderStatusBreakdown(status, total);

    } catch (error) {
        console.error("Dashboard error:", error);
        document.getElementById("totalPapers").textContent = "Error";
    }
}


// ---------------- SOURCE BREAKDOWN ----------------

function renderSources(sources) {
    const container = document.getElementById("sourceList");
    container.replaceChildren();

    if (!sources.length) {
        container.textContent = "No source information available.";
        return;
    }

    const maximum = Math.max(...sources.map(s => s.count), 1);

    sources.forEach(source => {
        const item = document.createElement("div");
        item.className = "source-item";

        const name = document.createElement("strong");
        name.textContent = source.name;

        const count = document.createElement("span");
        count.textContent = `${formatNumber(source.count)} unique papers`;

        const bar = document.createElement("div");
        bar.className = "source-bar";

        const fill = document.createElement("div");
        fill.style.width = `${(source.count / maximum) * 100}%`;

        bar.appendChild(fill);
        item.append(name, count, bar);
        container.appendChild(item);
    });
}


// ---------------- PAPER LIBRARY ----------------

async function loadPapers() {
    const container = document.getElementById("paperList");

    container.textContent = "Loading research papers...";

    const search = document.getElementById("paperSearch").value.trim();
    const year = document.getElementById("paperYear").value.trim();
    const pdfStatus = document.getElementById("paperPdfStatus").value.trim();

    const params = new URLSearchParams({
        limit: pageSize,
        offset: currentPage * pageSize
    });

    if (search) params.set("search", search);
    if (year) params.set("year", year);
    if (pdfStatus) params.set("pdf_status", pdfStatus);

    try {
        const data = await apiRequest(`${API}/papers?${params}`);

        totalPapers = data.total;
        container.replaceChildren();

        if (!data.papers.length) {
            const empty = document.createElement("div");
            empty.className = "empty-state";

            const icon = document.createElement("i");
            icon.className = "bi bi-journal-x";

            const message = document.createElement("p");
            message.textContent = "No research papers found.";

            empty.append(icon, message);
            container.appendChild(empty);
        }

        data.papers.forEach((paper, idx) => {
            const card = createPaperCard(paper);
            card.style.animationDelay = `${Math.min(idx * 55, 440)}ms`;
            card.classList.add("stagger-in");
            container.appendChild(card);
        });

        updatePagination();

    } catch (error) {
        console.error("Paper loading error:", error);
        container.textContent = `Unable to load papers: ${error.message}`;
    }
}


// ---------------- PAPER CARD ----------------

function formatAuthors(authors) {
    if (!authors) return "Authors unavailable";
    let list = authors;
    if (typeof list === "string") {
        try {
            const parsed = JSON.parse(list);
            list = Array.isArray(parsed) ? parsed : [list];
        } catch {
            list = [list];
        }
    }
    if (!Array.isArray(list) || !list.length) return "Authors unavailable";
    const names = list.map(a => String(a || "").trim()).filter(Boolean);
    if (!names.length) return "Authors unavailable";
    if (names.length > 3) {
        return `${names.slice(0, 3).join(", ")} et al.`;
    }
    return names.join(", ");
}

function createPaperCard(paper) {
    const card = document.createElement("div");
    card.className = "paper-item";

    const title = document.createElement("h6");
    title.className = "paper-title";
    title.textContent = paper.title || "Untitled paper";

    const meta = document.createElement("div");
    meta.className = "paper-meta";

    const authors = document.createElement("span");
    authors.innerHTML = '<i class="bi bi-people"></i> ';
    authors.appendChild(document.createTextNode(formatAuthors(paper.authors)));

    const year = document.createElement("span");
    year.textContent = paper.year || "Year unavailable";

    const venue = document.createElement("span");
    venue.textContent = paper.venue || "Publication unavailable";

    meta.append(authors, year, venue);

    const badges = document.createElement("div");
    badges.className = "paper-badges";

    const pdfBadge = document.createElement("span");
    const isPdfReady = paper.pdf_status === "downloaded";
    pdfBadge.className = `paper-badge ${isPdfReady ? "badge-pdf-ready" : "badge-abstract-only"}`;
    pdfBadge.textContent = isPdfReady ? "PDF Ready" : "Abstract Only";
    badges.appendChild(pdfBadge);

    if (paper.open_access) {
        const oaBadge = document.createElement("span");
        oaBadge.className = "paper-badge badge-open-access";
        oaBadge.textContent = "OPEN ACCESS";
        badges.appendChild(oaBadge);
    }

    const abstractText = (paper.abstract || "").trim() || "No abstract available.";
    const abstract = document.createElement("p");
    abstract.className = "paper-abstract paper-abstract-clamped";
    abstract.textContent = abstractText;

    card.append(title, meta, badges, abstract);

    if (abstractText.length > 220) {
        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "abstract-toggle";
        toggleBtn.textContent = "Show more";
        toggleBtn.addEventListener("click", () => {
            const expanded = abstract.classList.toggle("paper-abstract-clamped") === false;
            toggleBtn.textContent = expanded ? "Show less" : "Show more";
        });
        card.appendChild(toggleBtn);
    }

    const footer = document.createElement("div");
    footer.className = "paper-footer";

    if (paper.landing_url) {
        try {
            const url = new URL(paper.landing_url);
            if (url.protocol === "https:" || url.protocol === "http:") {
                const link = document.createElement("a");
                link.href = url.href;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.className = "btn btn-sm btn-outline-primary";
                link.textContent = "View Paper";
                footer.appendChild(link);
            }
        } catch {
            // Ignore invalid landing URLs.
        }
    }

    if (paper.doi) {
        try {
            const doiHref = String(paper.doi).startsWith("http")
                ? String(paper.doi)
                : `https://doi.org/${String(paper.doi).replace(/^doi:\s*/i, "")}`;
            const doiUrl = new URL(doiHref);
            if (doiUrl.protocol === "https:" || doiUrl.protocol === "http:") {
                const doiLink = document.createElement("a");
                doiLink.href = doiUrl.href;
                doiLink.target = "_blank";
                doiLink.rel = "noopener noreferrer";
                doiLink.className = "btn btn-sm btn-outline-secondary";
                doiLink.textContent = "DOI";
                footer.appendChild(doiLink);
            }
        } catch {
            // Ignore invalid DOI URLs.
        }
    }

    const assessBtn = document.createElement("button");
    assessBtn.type = "button";
    assessBtn.className = "btn btn-sm btn-assess";
    const modeLabel = paper.has_pdf ? "Full PDF" : "Abstract Only";
    const assessIcon = document.createElement("i");
    assessIcon.className = paper.has_pdf ? "bi bi-file-earmark-check me-1" : "bi bi-stars me-1";
    assessBtn.append(assessIcon, document.createTextNode(`Assess Paper · ${modeLabel}`));
    assessBtn.addEventListener("click", () => {
        assessDiscoveredPaper(paper.id, paper.title || "Untitled paper", Boolean(paper.has_pdf));
    });
    footer.appendChild(assessBtn);

    if (footer.children.length) {
        card.appendChild(footer);
    }

    return card;
}


// ---------------- PAGINATION ----------------

function updatePagination() {
    const totalPages = Math.ceil(totalPapers / pageSize);

    document.getElementById("pageInfo").textContent =
        `Page ${totalPages ? currentPage + 1 : 0} of ${totalPages}`;

    document.getElementById("previousPage").disabled =
        currentPage === 0;

    document.getElementById("nextPage").disabled =
        (currentPage + 1) * pageSize >= totalPapers;
}


// ---------------- DISCOVERY ----------------

document.getElementById("discoveryForm").addEventListener(
    "submit",
    async function (event) {
        event.preventDefault();

        const topic = document.getElementById("topic").value.trim();
        const startYear = document.getElementById("startYear").value;
        const endYear = document.getElementById("endYear").value;
        const targetCount = document.getElementById("targetCount").value;
        const minCitations = document.getElementById("minCitations").value;
        const openAccess = document.getElementById("openAccess").checked;
        const topInstitutions = document.getElementById("topInstitutions").checked;

        if (!topic) {
            showMessage("Please enter a research topic.", "warning");
            return;
        }

        if (startYear && endYear && Number(startYear) > Number(endYear)) {
            showMessage("Start year cannot be greater than end year.", "warning");
            return;
        }

        const params = new URLSearchParams({ topic });

        if (startYear) params.set("start_year", startYear);
        if (endYear) params.set("end_year", endYear);
        if (targetCount) params.set("target_count", targetCount);
        if (minCitations !== "") params.set("min_citations", minCitations);

        params.set("open_access_only", openAccess);
        params.set("top_institutions_only", topInstitutions);

        const button = document.getElementById("discoverButton");

        button.disabled = true;
        button.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Searching...';

        clearMessage();
        const resultsCard = document.getElementById("discoveryResultsCard");
        if (resultsCard) resultsCard.classList.add("d-none");
        lastTargetCount = Number(targetCount || 30);

        try {
            const data = await apiRequest(`${API}/discover?${params}`, {
                method: "POST"
            });

            showMessage(data.message, "success");

            const progress = document.getElementById("discoveryProgress");
            progress.classList.remove("d-none");
            document.getElementById("progressText").textContent =
                `Scanning academic sources for "${topic}"...`;
            startPhaseAnimation();
            progress.scrollIntoView({ behavior: "smooth", block: "nearest" });

            startStatusPolling();

        } catch (error) {
            stopPhaseAnimation();
            showMessage(error.message, "danger");
            button.disabled = false;
            button.innerHTML = '<i class="bi bi-search"></i> Discover Papers';
        }
    }
);


// ---------------- DISCOVERY STATUS & INLINE RESULTS ----------------

function startPhaseAnimation() {
    if (phaseTimer) clearInterval(phaseTimer);
    currentPhase = 0;
    updatePhasePills();
    phaseTimer = setInterval(() => {
        currentPhase = (currentPhase + 1) % 4;
        updatePhasePills();
    }, 2400);
}

function stopPhaseAnimation() {
    if (phaseTimer) {
        clearInterval(phaseTimer);
        phaseTimer = null;
    }
}

function updatePhasePills() {
    document.querySelectorAll(".phase-pill").forEach(pill => {
        pill.classList.toggle("active", Number(pill.dataset.phase) === currentPhase);
    });
}

async function loadDiscoveryResults(topic, expectedCount) {
    const card = document.getElementById("discoveryResultsCard");
    const list = document.getElementById("discoveryResultsList");
    const title = document.getElementById("discoveryResultsTitle");
    const subtitle = document.getElementById("discoveryResultsSubtitle");
    const countBadge = document.getElementById("discoveryResultsCount");
    if (!card || !list) return;

    const limit = Math.min(Math.max(Number(expectedCount || lastTargetCount || 30), 1), 100);
    card.classList.remove("d-none");
    title.textContent = topic ? `Results for "${topic}"` : "Discovered Papers";
    subtitle.textContent = "Most recently collected and ranked papers";
    list.textContent = "Loading discovered papers...";

    try {
        const data = await apiRequest(`${API}/papers?limit=${limit}&offset=0`);
        list.replaceChildren();
        const papers = data.papers || [];
        countBadge.textContent = `${formatNumber(papers.length)} paper${papers.length === 1 ? "" : "s"}`;

        if (!papers.length) {
            const empty = document.createElement("div");
            empty.className = "empty-state";
            empty.textContent = "No papers matched the filters for this discovery run.";
            list.appendChild(empty);
            return;
        }

        papers.forEach((paper, idx) => {
            const pCard = createPaperCard(paper);
            pCard.style.animationDelay = `${Math.min(idx * 55, 440)}ms`;
            pCard.classList.add("stagger-in");
            list.appendChild(pCard);
        });
        card.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        list.textContent = `Unable to load results: ${error.message}`;
    }
}

function startStatusPolling() {
    if (statusTimer) clearInterval(statusTimer);

    checkDiscoveryStatus();

    statusTimer = setInterval(checkDiscoveryStatus, 3000);
}

async function checkDiscoveryStatus() {
    try {
        const status = await apiRequest(`${API}/discovery-status`);

        const button = document.getElementById("discoverButton");
        const progress = document.getElementById("discoveryProgress");
        const progressText = document.getElementById("progressText");

        if (status.running) {
            progress.classList.remove("d-none");
            progressText.textContent =
                `Scanning OpenAlex, OpenReview & Crossref for "${status.topic}"...`;
            if (!phaseTimer) startPhaseAnimation();
            button.disabled = true;
            return;
        }

        clearInterval(statusTimer);
        statusTimer = null;
        stopPhaseAnimation();

        progress.classList.add("d-none");
        button.disabled = false;
        button.innerHTML = '<i class="bi bi-search"></i> Discover Papers';

        if (status.error) {
            showMessage(`Discovery failed: ${status.error}`, "danger");
        } else if (status.completed) {
            showMessage(
                `Discovery completed! ${formatNumber(status.total)} unique papers collected.`,
                "success"
            );

            loadDashboard();
            await loadDiscoveryResults(status.topic, status.total || lastTargetCount);

            currentPage = 0;
            loadPapers();
        }

    } catch (error) {
        console.error("Status check error:", error);
    }
}


// ---------------- SEARCH AND FILTERS ----------------

document.getElementById("paperSearch").addEventListener(
    "input",
    function () {
        clearTimeout(searchTimer);

        searchTimer = setTimeout(() => {
            currentPage = 0;
            loadPapers();
        }, 400);
    }
);

document.getElementById("paperYear").addEventListener(
    "input",
    function () {
        currentPage = 0;
        loadPapers();
    }
);

document.getElementById("paperPdfStatus").addEventListener(
    "change",
    function () {
        currentPage = 0;
        loadPapers();
    }
);


// ---------------- PAGE NAVIGATION ----------------

document.getElementById("previousPage").addEventListener(
    "click",
    function () {
        if (currentPage > 0) {
            currentPage--;
            loadPapers();
        }
    }
);

document.getElementById("nextPage").addEventListener(
    "click",
    function () {
        if ((currentPage + 1) * pageSize < totalPapers) {
            currentPage++;
            loadPapers();
        }
    }
);


// ---------------- SIDEBAR NAVIGATION ----------------


document.querySelectorAll(".sidebar-nav .nav-link").forEach(link => {
    link.addEventListener("click", function (event) {
        event.preventDefault();

        // Get the section to display
        const targetId = this.getAttribute("data-section");

        // Update active sidebar item
        document.querySelectorAll(".sidebar-nav .nav-link")
            .forEach(item => item.classList.remove("active"));

        this.classList.add("active");

        // Show selected section and hide the others
        document.querySelectorAll(".content-section").forEach(section => {
            section.hidden = section.id !== targetId;
        });

        // Load data when opening the relevant section
        if (targetId === "dashboard") {
            loadDashboard();
        } else if (targetId === "library") {
            loadPapers();
        }
    });
});



function animateCounter(el, target) {
    if (!el) return;
    const end = Number(target || 0);
    const start = Number((el.dataset.value || "0").replace(/[^0-9]/g, "")) || 0;
    el.dataset.value = String(end);
    if (start === end || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        el.textContent = formatNumber(end);
        return;
    }
    const duration = 650;
    const t0 = performance.now();
    function step(now) {
        const p = Math.min((now - t0) / duration, 1);
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = formatNumber(Math.round(start + (end - start) * eased));
        if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

function renderStatusBreakdown(statusMap, total) {
    const container = document.getElementById("statusChartBars");
    if (!container) return;
    container.replaceChildren();

    const entries = Object.entries(statusMap || {});
    if (!entries.length) {
        container.textContent = "No PDF status data available yet.";
        return;
    }

    entries.forEach(([key, count]) => {
        const pct = Math.round((Number(count || 0) / Math.max(total, 1)) * 100);
        const row = document.createElement("div");
        row.className = "status-bar-row";

        const meta = document.createElement("div");
        meta.className = "status-bar-meta";
        const label = document.createElement("span");
        label.textContent = key.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
        const val = document.createElement("span");
        val.textContent = `${formatNumber(count)} (${pct}%)`;
        meta.append(label, val);

        const track = document.createElement("div");
        track.className = "status-bar-track";
        const fill = document.createElement("div");
        fill.className = "status-bar-fill";
        fill.style.width = `${pct}%`;
        track.appendChild(fill);

        row.append(meta, track);
        container.appendChild(row);
    });
}


// ---------------- INITIAL LOAD ----------------

const mobileMenuBtn = document.getElementById("mobileMenuBtn");
const sidebar = document.getElementById("sidebar");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");

function closeMobileSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.remove("show");
}

if (mobileMenuBtn && sidebar && sidebarBackdrop) {
    mobileMenuBtn.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        sidebarBackdrop.classList.toggle("show");
    });
    sidebarBackdrop.addEventListener("click", closeMobileSidebar);
    document.querySelectorAll(".sidebar-nav .nav-link").forEach(link => {
        link.addEventListener("click", closeMobileSidebar);
    });
}

const globalSearchForm = document.getElementById("globalSearchForm");
if (globalSearchForm) {
    globalSearchForm.addEventListener("submit", event => {
        event.preventDefault();
        const q = document.getElementById("globalSearchInput").value.trim();
        document.getElementById("paperSearch").value = q;
        const libLink = document.querySelector('[data-section="library"]');
        if (libLink) libLink.click();
        currentPage = 0;
        loadPapers();
    });
}

document.addEventListener("DOMContentLoaded", function () {
    loadDashboard();
    loadPapers();
    checkDiscoveryStatus();
});


// ---------------- OPENING SPLASH ANIMATION ----------------

(function initIntroSplash() {
    const splash = document.getElementById("introSplash");
    if (!splash) return;

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduceMotion) {
        splash.remove();
        return;
    }

    let dismissed = false;
    function dismissSplash() {
        if (dismissed) return;
        dismissed = true;
        splash.classList.add("is-hidden");
        setTimeout(() => splash.remove(), 650);
    }

    splash.addEventListener("click", dismissSplash);
    setTimeout(dismissSplash, 2050);
})();


// ---------------- AMBIENT NEURAL BACKGROUND CANVAS ----------------

(function initBackgroundCanvas() {
    const canvas = document.getElementById("bgCanvas");
    if (!canvas || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = 0;
    let height = 0;
    const pointer = { x: -9999, y: -9999 };
    const NODE_COUNT = 38;
    const LINK_DIST = 145;
    const nodes = [];
    const colors = ["#49318F", "#4569F5", "#75BDF7", "#8B5CF6"];

    function resize() {
        width = canvas.width = window.innerWidth;
        height = canvas.height = window.innerHeight;
    }

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("mousemove", e => {
        pointer.x = e.clientX;
        pointer.y = e.clientY;
    });
    window.addEventListener("mouseleave", () => {
        pointer.x = -9999;
        pointer.y = -9999;
    });

    for (let i = 0; i < NODE_COUNT; i++) {
        nodes.push({
            x: Math.random() * width,
            y: Math.random() * height,
            vx: (Math.random() - 0.5) * 0.42,
            vy: (Math.random() - 0.5) * 0.42,
            r: 1.8 + Math.random() * 2.2,
            color: colors[i % colors.length]
        });
    }

    function tick() {
        if (!document.hidden) {
            ctx.clearRect(0, 0, width, height);

            for (let i = 0; i < nodes.length; i++) {
                const a = nodes[i];
                a.x += a.vx;
                a.y += a.vy;

                if (a.x < 0 || a.x > width) a.vx *= -1;
                if (a.y < 0 || a.y > height) a.vy *= -1;

                // Subtle pointer link
                const pdx = pointer.x - a.x;
                const pdy = pointer.y - a.y;
                const pdist = Math.hypot(pdx, pdy);
                if (pdist < 160 && pdist > 1) {
                    ctx.beginPath();
                    ctx.moveTo(a.x, a.y);
                    ctx.lineTo(pointer.x, pointer.y);
                    ctx.strokeStyle = `rgba(69, 105, 245, ${(1 - pdist / 160) * 0.24})`;
                    ctx.lineWidth = 1;
                    ctx.stroke();
                }

                for (let j = i + 1; j < nodes.length; j++) {
                    const b = nodes[j];
                    const dx = a.x - b.x;
                    const dy = a.y - b.y;
                    const dist = Math.hypot(dx, dy);
                    if (dist < LINK_DIST) {
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.strokeStyle = `rgba(73, 49, 143, ${(1 - dist / LINK_DIST) * 0.14})`;
                        ctx.lineWidth = 1;
                        ctx.stroke();
                    }
                }

                ctx.beginPath();
                ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
                ctx.fillStyle = a.color;
                ctx.globalAlpha = 0.36;
                ctx.fill();
                ctx.globalAlpha = 1;
            }
        }
        requestAnimationFrame(tick);
    }

    requestAnimationFrame(tick);
})();


// ---------------- CUSTOM AI RESEARCH CURSOR ----------------

(function initCustomCursor() {
    const canHover = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const dot = document.getElementById("cursorDot");
    const ring = document.getElementById("cursorRing");
    if (!canHover || reduceMotion || !dot || !ring) return;

    document.body.classList.add("has-custom-cursor");

    let targetX = window.innerWidth / 2;
    let targetY = window.innerHeight / 2;
    let ringX = targetX;
    let ringY = targetY;

    const interactiveSelector = "a, button, .nav-link, .form-check-input, .form-select, .paper-item, .stat-card, .source-item";

    document.addEventListener("mousemove", e => {
        targetX = e.clientX;
        targetY = e.clientY;
        dot.style.left = `${targetX}px`;
        dot.style.top = `${targetY}px`;
        dot.classList.remove("is-off");
        ring.classList.remove("is-off");
        const hovered = Boolean(e.target && e.target.closest(interactiveSelector));
        ring.classList.toggle("is-hover", hovered);
        dot.classList.toggle("is-hover", hovered);
    });

    document.addEventListener("mousedown", () => ring.classList.add("is-down"));
    document.addEventListener("mouseup", () => ring.classList.remove("is-down"));
    document.addEventListener("mouseleave", () => {
        dot.classList.add("is-off");
        ring.classList.add("is-off");
    });

    function follow() {
        ringX += (targetX - ringX) * 0.16;
        ringY += (targetY - ringY) * 0.16;
        ring.style.left = `${ringX}px`;
        ring.style.top = `${ringY}px`;
        requestAnimationFrame(follow);
    }

    requestAnimationFrame(follow);
})();


// ---------------- RESEARCH INTELLIGENCE ASSESSMENT ----------------

let assessmentModalInstance = null;
let activeAssessmentController = null;
let activeAssessmentRequestId = 0;

function cancelActiveAssessment() {
    activeAssessmentRequestId += 1;
    if (activeAssessmentController) {
        activeAssessmentController.abort();
        activeAssessmentController = null;
    }
    const submitBtn = document.getElementById("assessUploadSubmit");
    if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="bi bi-cpu"></i> Run Assessment';
    }
}

function getAssessmentModal() {
    const el = document.getElementById("assessmentModal");
    if (!el || typeof bootstrap === "undefined") return null;
    if (!assessmentModalInstance) {
        assessmentModalInstance = new bootstrap.Modal(el);
        el.addEventListener("hidden.bs.modal", cancelActiveAssessment);
    }
    return assessmentModalInstance;
}

function resetAssessmentModal(titleText, modeHint) {
    const modal = getAssessmentModal();
    document.getElementById("assessmentPaperTitle").textContent = titleText || "";

    const modeBadge = document.getElementById("assessmentModeBadge");
    if (modeHint) {
        modeBadge.className = `paper-badge ${modeHint === "full_pdf" ? "badge-pdf-ready" : "badge-abstract-only"}`;
        modeBadge.textContent = modeHint === "full_pdf" ? "Full PDF" : "Abstract Only";
        modeBadge.classList.remove("d-none");
    } else {
        modeBadge.classList.add("d-none");
    }

    document.getElementById("assessmentLoadingText").textContent =
        modeHint === "full_pdf"
            ? "Extracting full-PDF facts and evaluating novelty, feasibility, and research gaps..."
            : "Evaluating novelty, feasibility, and research gaps from title/abstract/idea...";

    document.getElementById("assessmentLoading").classList.remove("d-none");
    document.getElementById("assessmentError").classList.add("d-none");
    document.getElementById("assessmentError").textContent = "";
    document.getElementById("assessmentResults").classList.add("d-none");
    document.getElementById("assessmentProviderMeta").textContent = "";

    const evidenceCollapse = document.getElementById("assessmentEvidenceCollapse");
    const factsCollapse = document.getElementById("assessmentFactsCollapse");
    const mdCollapse = document.getElementById("assessmentMarkdownCollapse");
    if (evidenceCollapse) evidenceCollapse.classList.remove("show");
    if (factsCollapse) factsCollapse.classList.remove("show");
    if (mdCollapse) mdCollapse.classList.remove("show");

    if (modal) modal.show();
}

function showAssessmentError(message) {
    document.getElementById("assessmentLoading").classList.add("d-none");
    document.getElementById("assessmentResults").classList.add("d-none");
    const errEl = document.getElementById("assessmentError");
    errEl.textContent = message || "Unable to complete paper assessment.";
    errEl.classList.remove("d-none");
}

function formatAssessmentLabel(value) {
    return String(value || "").replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

function renderBadgeVariant(el, label, variantClass) {
    if (!label) {
        el.classList.add("d-none");
        return;
    }
    el.className = `paper-badge ${variantClass}`;
    el.textContent = formatAssessmentLabel(label);
    el.classList.remove("d-none");
}

function renderRetrievedEvidence(evidence) {
    const countBadge = document.getElementById("assessmentEvidenceCount");
    const list = document.getElementById("assessmentEvidenceList");
    if (!list || !countBadge) return;
    list.replaceChildren();

    const items = Array.isArray(evidence) ? evidence : [];
    if (!items.length) {
        countBadge.textContent = "0";
        const empty = document.createElement("div");
        empty.className = "empty-state-sm";
        empty.textContent = "No evidence papers returned.";
        list.appendChild(empty);
        return;
    }

    // Group/deduplicate chunks by paper_id while preserving relevance order.
    const grouped = new Map();
    items.forEach(item => {
        if (!item || typeof item !== "object") return;
        const paperId = String(item.paper_id || "").trim() || "Unknown";
        if (!grouped.has(paperId)) {
            grouped.set(paperId, {
                paper_id: paperId,
                title: "",
                source: String(item.source || "").toLowerCase(),
                year: null,
                doi: "",
                sections: [],
                pages: [],
                similarity: null,
                rerank_score: null,
                rrf_score: null,
                text: ""
            });
        }
        const entry = grouped.get(paperId);
        if (!entry.title && item.title) entry.title = String(item.title).trim();
        if (!entry.source && item.source) entry.source = String(item.source).toLowerCase();
        if (entry.year === null && item.year !== undefined && item.year !== null && item.year !== "") {
            entry.year = item.year;
        }
        if (!entry.doi && item.doi) entry.doi = String(item.doi).trim();

        const sec = item.section ? formatAssessmentLabel(item.section) : "";
        if (sec && !entry.sections.includes(sec)) entry.sections.push(sec);

        if (item.page !== undefined && item.page !== null && item.page !== "") {
            const pageNum = Number(item.page);
            const pageKey = Number.isFinite(pageNum) ? pageNum : String(item.page);
            if (!entry.pages.includes(pageKey)) entry.pages.push(pageKey);
        }

        if (typeof item.similarity === "number" && (entry.similarity === null || item.similarity > entry.similarity)) {
            entry.similarity = item.similarity;
        }
        if (typeof item.rerank_score === "number" && (entry.rerank_score === null || item.rerank_score > entry.rerank_score)) {
            entry.rerank_score = item.rerank_score;
        }
        if (typeof item.rrf_score === "number" && (entry.rrf_score === null || item.rrf_score > entry.rrf_score)) {
            entry.rrf_score = item.rrf_score;
        }

        if (!entry.text && item.text) entry.text = String(item.text).trim();
    });

    const papers = Array.from(grouped.values());
    countBadge.textContent =
        items.length > papers.length
            ? `${papers.length} paper${papers.length === 1 ? "" : "s"} · ${items.length} chunks`
            : `${papers.length} paper${papers.length === 1 ? "" : "s"}`;

    papers.forEach(entry => {
        const card = document.createElement("div");
        card.className = "assess-evidence-item";

        const head = document.createElement("div");
        head.className = "d-flex flex-wrap align-items-start justify-content-between gap-2 mb-1";

        const titleEl = document.createElement("strong");
        titleEl.className = "assess-evidence-title";
        titleEl.textContent = entry.title || entry.paper_id;
        head.appendChild(titleEl);

        if (entry.source === "openalex" || entry.source === "chromadb") {
            const srcBadge = document.createElement("span");
            const isOpenAlex = entry.source === "openalex";
            srcBadge.className = `paper-badge ${isOpenAlex ? "badge-source-openalex" : "badge-source-chromadb"}`;
            srcBadge.textContent = isOpenAlex ? "OpenAlex" : "ChromaDB";
            head.appendChild(srcBadge);
        }

        card.appendChild(head);

        const metaParts = [];
        if (entry.title && entry.paper_id && entry.title !== entry.paper_id) {
            metaParts.push(entry.paper_id);
        }
        if (entry.year !== null) metaParts.push(String(entry.year));
        if (entry.sections.length) metaParts.push(entry.sections.join(", "));
        if (entry.pages.length) {
            const sortedPages = entry.pages.slice().sort((a, b) => {
                if (typeof a === "number" && typeof b === "number") return a - b;
                return String(a).localeCompare(String(b));
            });
            metaParts.push(`p. ${sortedPages.join(", ")}`);
        }
        if (entry.similarity !== null) metaParts.push(`Similarity: ${entry.similarity.toFixed(1)}%`);
        if (entry.rerank_score !== null) {
            metaParts.push(`Rerank: ${entry.rerank_score.toFixed(2)}`);
        } else if (entry.rrf_score !== null) {
            metaParts.push(`RRF: ${entry.rrf_score.toFixed(4)}`);
        }

        if (metaParts.length || entry.doi) {
            const meta = document.createElement("div");
            meta.className = "assess-evidence-meta";
            if (metaParts.length) {
                const span = document.createElement("span");
                span.textContent = metaParts.join(" · ");
                meta.appendChild(span);
            }
            if (entry.doi) {
                try {
                    const doiHref = entry.doi.startsWith("http")
                        ? entry.doi
                        : `https://doi.org/${entry.doi.replace(/^doi:\s*/i, "")}`;
                    const doiUrl = new URL(doiHref);
                    if (doiUrl.protocol === "https:" || doiUrl.protocol === "http:") {
                        const doiLink = document.createElement("a");
                        doiLink.href = doiUrl.href;
                        doiLink.target = "_blank";
                        doiLink.rel = "noopener noreferrer";
                        doiLink.className = "assess-evidence-doi";
                        doiLink.textContent = "DOI";
                        meta.appendChild(doiLink);
                    }
                } catch {
                    // Ignore invalid DOI URLs.
                }
            }
            card.appendChild(meta);
        }

        if (entry.text) {
            const snippet = document.createElement("p");
            snippet.className = "assess-evidence-snippet mb-0";
            const cleaned = entry.text.replace(/\s+/g, " ").trim();
            snippet.textContent = cleaned.length > 180 ? `${cleaned.slice(0, 177).trimEnd()}...` : cleaned;
            card.appendChild(snippet);
        }

        list.appendChild(card);
    });
}

function renderPaperFacts(facts) {
    const section = document.getElementById("assessmentFactsSection");
    const body = document.getElementById("assessmentFactsBody");
    body.replaceChildren();

    if (!facts || typeof facts !== "object") {
        section.classList.add("d-none");
        return;
    }

    const categories = [
        ["models_methods", "Models & Methods"],
        ["datasets", "Datasets"],
        ["metrics", "Metrics"],
        ["contributions", "Contributions"],
        ["limitations", "Limitations"]
    ];

    let renderedCount = 0;
    categories.forEach(([key, heading]) => {
        const items = Array.isArray(facts[key]) ? facts[key] : [];
        if (!items.length) return;
        renderedCount++;

        const group = document.createElement("div");
        group.className = "assess-fact-group";

        const title = document.createElement("h6");
        title.textContent = `${heading} (${items.length})`;
        group.appendChild(title);

        const list = document.createElement("ul");
        list.className = "assess-fact-list";

        items.forEach(item => {
            const li = document.createElement("li");
            if (item && typeof item === "object") {
                const valueText = document.createElement("strong");
                valueText.textContent = item.value || JSON.stringify(item);
                li.appendChild(valueText);

                const locParts = [];
                if (item.section) locParts.push(formatAssessmentLabel(item.section));
                if (item.page_number !== undefined && item.page_number !== null) {
                    locParts.push(`p. ${item.page_number}`);
                }
                if (locParts.length) {
                    const loc = document.createElement("span");
                    loc.className = "assess-fact-loc";
                    loc.textContent = ` (${locParts.join(", ")})`;
                    li.appendChild(loc);
                }

                if (item.evidence_quote) {
                    const quote = document.createElement("div");
                    quote.className = "assess-fact-quote";
                    quote.textContent = `"${item.evidence_quote}"`;
                    li.appendChild(quote);
                }
            } else {
                li.textContent = String(item);
            }
            list.appendChild(li);
        });

        group.appendChild(list);
        body.appendChild(group);
    });

    section.classList.toggle("d-none", renderedCount === 0);
}

function renderAssessmentResult(data, fallbackTitle) {
    document.getElementById("assessmentLoading").classList.add("d-none");
    document.getElementById("assessmentError").classList.add("d-none");
    document.getElementById("assessmentResults").classList.remove("d-none");

    const mode = data.assessment_mode === "full_pdf" ? "full_pdf" : "abstract_only";
    const modeBadge = document.getElementById("assessmentModeBadge");
    modeBadge.className = `paper-badge ${mode === "full_pdf" ? "badge-pdf-ready" : "badge-abstract-only"}`;
    modeBadge.textContent = mode === "full_pdf" ? "Full PDF" : "Abstract Only";
    modeBadge.classList.remove("d-none");

    if (fallbackTitle) {
        document.getElementById("assessmentPaperTitle").textContent = fallbackTitle;
    }

    const novelty = data.novelty_assessment || data.novelty || {};
    document.getElementById("assessNoveltyScore").textContent =
        novelty.novelty_score !== undefined && novelty.novelty_score !== null ? novelty.novelty_score : "—";
    renderBadgeVariant(
        document.getElementById("assessNoveltyTier"),
        novelty.novelty_tier,
        novelty.novelty_tier === "high" ? "badge-pdf-ready" : novelty.novelty_tier === "low" ? "badge-gap-high" : "badge-open-access"
    );
    document.getElementById("assessNoveltyVerdict").textContent =
        novelty.core_verdict || "No novelty verdict provided.";

    const feasibility = data.feasibility_assessment || data.feasibility || {};
    document.getElementById("assessFeasibilityScore").textContent =
        feasibility.feasibility_score !== undefined && feasibility.feasibility_score !== null ? feasibility.feasibility_score : "—";
    renderBadgeVariant(
        document.getElementById("assessFeasibilityTier"),
        feasibility.overall_feasibility,
        feasibility.overall_feasibility === "high" ? "badge-pdf-ready" : feasibility.overall_feasibility === "low" ? "badge-gap-high" : "badge-open-access"
    );
    const missingCount = Array.isArray(feasibility.missing_specifications) ? feasibility.missing_specifications.length : 0;
    document.getElementById("assessFeasibilityVerdict").textContent =
        feasibility.estimated_compute
            ? `Estimated compute: ${feasibility.estimated_compute}`
            : missingCount
                ? `${missingCount} missing specification(s) flagged.`
                : "No feasibility summary provided.";

    const computeNote = document.getElementById("assessEstimatedCompute");
    if (feasibility.estimated_compute && missingCount) {
        computeNote.textContent = `${missingCount} missing specification(s) noted.`;
        computeNote.classList.remove("d-none");
    } else {
        computeNote.classList.add("d-none");
    }

    const gapsBlock = data.gaps || {};
    const gapConf = document.getElementById("assessGapConfidence");
    renderBadgeVariant(gapConf, gapsBlock.gap_confidence ? `Confidence: ${gapsBlock.gap_confidence}` : "", "badge-open-access");

    const gapSummary = document.getElementById("assessGapSummary");
    if (gapsBlock.summary) {
        gapSummary.textContent = gapsBlock.summary;
        gapSummary.classList.remove("d-none");
    } else {
        gapSummary.classList.add("d-none");
    }

    const gapsList = document.getElementById("assessmentGapsList");
    gapsList.replaceChildren();
    const gapItems = Array.isArray(gapsBlock.gaps) ? gapsBlock.gaps : [];
    if (!gapItems.length) {
        const empty = document.createElement("div");
        empty.className = "empty-state-sm";
        empty.textContent = "No specific research gaps returned.";
        gapsList.appendChild(empty);
    } else {
        gapItems.forEach(gap => {
            const card = document.createElement("div");
            card.className = "assess-gap-item";

            const head = document.createElement("div");
            head.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1";

            const title = document.createElement("strong");
            title.textContent = gap.title || formatAssessmentLabel(gap.gap_type || "Research Gap");

            const tagWrap = document.createElement("div");
            tagWrap.className = "d-flex gap-1";
            if (gap.gap_type) {
                const typeBadge = document.createElement("span");
                typeBadge.className = "paper-badge badge-abstract-only";
                typeBadge.textContent = formatAssessmentLabel(gap.gap_type);
                tagWrap.appendChild(typeBadge);
            }
            if (gap.severity) {
                const sevBadge = document.createElement("span");
                sevBadge.className = `paper-badge ${gap.severity === "high" ? "badge-gap-high" : "badge-open-access"}`;
                sevBadge.textContent = formatAssessmentLabel(gap.severity);
                tagWrap.appendChild(sevBadge);
            }

            head.append(title, tagWrap);
            card.appendChild(head);

            if (gap.description) {
                const desc = document.createElement("p");
                desc.className = "small mb-1";
                desc.textContent = gap.description;
                card.appendChild(desc);
            }
            if (gap.suggested_direction) {
                const dir = document.createElement("p");
                dir.className = "small text-muted mb-0";
                const lbl = document.createElement("strong");
                lbl.textContent = "Direction: ";
                dir.append(lbl, document.createTextNode(gap.suggested_direction));
                card.appendChild(dir);
            }
            gapsList.appendChild(card);
        });
    }

    renderRetrievedEvidence(data.retrieved_evidence);

    renderPaperFacts(data.paper_facts);

    const mdSection = document.getElementById("assessmentMarkdownSection");
    const mdBody = document.getElementById("assessmentMarkdownBody");
    if (data.markdown_report) {
        mdBody.textContent = data.markdown_report;
        mdSection.classList.remove("d-none");
    } else {
        mdBody.textContent = "";
        mdSection.classList.add("d-none");
    }

    const metaParts = [];
    if (data.provider) metaParts.push(`Provider: ${data.provider}`);
    if (data.active_collection) metaParts.push(`Corpus: ${data.active_collection}`);
    if (Array.isArray(data.retrieved_evidence)) metaParts.push(`${data.retrieved_evidence.length} evidence items`);
    document.getElementById("assessmentProviderMeta").textContent = metaParts.join(" · ");
}

async function assessDiscoveredPaper(paperId, paperTitle, hasPdf) {
    cancelActiveAssessment();
    const controller = new AbortController();
    activeAssessmentController = controller;
    const requestId = activeAssessmentRequestId;

    resetAssessmentModal(paperTitle, hasPdf ? "full_pdf" : "abstract_only");
    try {
        const data = await apiRequest(`${API}/papers/${encodeURIComponent(paperId)}/assess`, {
            method: "POST",
            signal: controller.signal
        });
        if (requestId !== activeAssessmentRequestId) return;
        renderAssessmentResult(data, paperTitle);
    } catch (error) {
        if (requestId !== activeAssessmentRequestId || error?.name === "AbortError") return;
        showAssessmentError(error.message);
    } finally {
        if (requestId !== activeAssessmentRequestId) return;
        activeAssessmentController = null;
    }
}

const assessUploadForm = document.getElementById("assessUploadForm");
if (assessUploadForm) {
    assessUploadForm.addEventListener("submit", async function (event) {
        event.preventDefault();

        const titleInput = document.getElementById("assessTitle");
        const ideaInput = document.getElementById("assessIdea");
        const fileInput = document.getElementById("assessPdfFile");
        const inlineErr = document.getElementById("assessUploadError");
        const submitBtn = document.getElementById("assessUploadSubmit");

        const title = titleInput.value.trim();
        const idea = ideaInput.value.trim();
        const file = fileInput.files && fileInput.files[0] ? fileInput.files[0] : null;

        inlineErr.classList.add("d-none");
        inlineErr.textContent = "";

        if (!file && !title && !idea) {
            inlineErr.textContent = "Please upload a PDF file or enter a paper title/idea/abstract.";
            inlineErr.classList.remove("d-none");
            return;
        }

        if (file && !file.name.toLowerCase().endsWith(".pdf")) {
            inlineErr.textContent = "Only PDF (.pdf) files are supported.";
            inlineErr.classList.remove("d-none");
            return;
        }

        const formData = new FormData();
        if (title) formData.set("title", title);
        if (idea) formData.set("idea", idea);
        if (file) formData.set("file", file);

        const displayTitle = title || (file ? file.name : idea.slice(0, 80));
        const modeHint = file ? "full_pdf" : "abstract_only";

        cancelActiveAssessment();
        const controller = new AbortController();
        activeAssessmentController = controller;
        const requestId = activeAssessmentRequestId;

        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Assessing...';
        resetAssessmentModal(displayTitle, modeHint);

        try {
            const data = await apiRequest(`${API}/assess-upload`, {
                method: "POST",
                body: formData,
                signal: controller.signal
            });
            if (requestId !== activeAssessmentRequestId) return;
            renderAssessmentResult(data, displayTitle);
        } catch (error) {
            if (requestId !== activeAssessmentRequestId || error?.name === "AbortError") return;
            showAssessmentError(error.message);
        } finally {
            if (requestId !== activeAssessmentRequestId) return;
            activeAssessmentController = null;
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<i class="bi bi-cpu"></i> Run Assessment';
        }
    });
}
