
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
let lastAssessmentAction = null;
let currentAssessmentData = null;
let activeReimplController = null;
let activeReimplRequestId = 0;

const PROGRESS_STAGE_DESCRIPTIONS = {
    extract_facts: "Reading pages, headings, methods, and key claims from your PDF.",
    retrieval: "Finding the closest related papers and ranking the best matches.",
    llm_assessment: "Scoring how original, practical, and complete the work is.",
    claim_traceability: "Matching your paper's claims to exact quotes in source papers.",
    reference_integrity: "Checking every reference against Crossref and OpenAlex.",
    execution_plan: "Turning weak points and flagged refs into a P0/P1/P2 fix list."
};

const DEFAULT_PROGRESS_STAGES = [
    { key: "extract_facts", label: "Extracting PDF facts & sections", desc: PROGRESS_STAGE_DESCRIPTIONS.extract_facts, status: "pending" },
    { key: "retrieval", label: "Retrieving & reranking evidence (ChromaDB + OpenAlex)", desc: PROGRESS_STAGE_DESCRIPTIONS.retrieval, status: "pending" },
    { key: "llm_assessment", label: "Evaluating Novelty, Feasibility & Research Gaps", desc: PROGRESS_STAGE_DESCRIPTIONS.llm_assessment, status: "pending" },
    { key: "claim_traceability", label: "Verifying U# ↔ P# claim provenance", desc: PROGRESS_STAGE_DESCRIPTIONS.claim_traceability, status: "pending" },
    { key: "reference_integrity", label: "Auditing Reference Integrity (0 LLM calls)", desc: PROGRESS_STAGE_DESCRIPTIONS.reference_integrity, status: "pending" },
    { key: "execution_plan", label: "Building Execution Plan (0 LLM calls)", desc: PROGRESS_STAGE_DESCRIPTIONS.execution_plan, status: "pending" }
];

let activeProgressPollTimer = null;
let activeProgressAbortController = null;

function generateAssessmentRequestId() {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
        return crypto.randomUUID();
    }
    return `ri-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

function stopAssessmentProgressPolling() {
    if (activeProgressPollTimer !== null) {
        clearInterval(activeProgressPollTimer);
        activeProgressPollTimer = null;
    }
    if (activeProgressAbortController) {
        activeProgressAbortController.abort();
        activeProgressAbortController = null;
    }
}

function renderAssessmentProgressStages(stages) {
    const listEl = document.getElementById("assessProgressList");
    if (!listEl) return;
    listEl.replaceChildren();
    const items = Array.isArray(stages) && stages.length ? stages : DEFAULT_PROGRESS_STAGES;
    items.forEach(st => {
        const status = ["pending", "running", "done", "error"].includes(st.status) ? st.status : "pending";
        const li = document.createElement("li");
        li.className = `assess-progress-item is-${status}`;

        const icon = document.createElement("span");
        icon.className = "assess-progress-icon";
        icon.setAttribute("aria-hidden", "true");
        if (status === "done") icon.textContent = "✓";
        else if (status === "error") icon.textContent = "×";

        const textWrap = document.createElement("div");
        textWrap.className = "assess-stage-text";

        const title = document.createElement("div");
        title.className = "assess-stage-title";
        title.textContent = String(st.label || st.key || "");
        textWrap.appendChild(title);

        const descText = String(st.desc || PROGRESS_STAGE_DESCRIPTIONS[st.key] || "").trim();
        if (descText) {
            const desc = document.createElement("div");
            desc.className = "assess-stage-desc";
            desc.textContent = descText;
            textWrap.appendChild(desc);
        }

        li.append(icon, textWrap);
        listEl.appendChild(li);
    });
}

function startAssessmentProgressPolling(progressRequestId, seqId) {
    stopAssessmentProgressPolling();
    renderAssessmentProgressStages(DEFAULT_PROGRESS_STAGES);

    const pollOnce = async () => {
        if (seqId !== activeAssessmentRequestId) {
            stopAssessmentProgressPolling();
            return;
        }
        if (activeProgressAbortController) activeProgressAbortController.abort();
        const pollCtrl = new AbortController();
        activeProgressAbortController = pollCtrl;
        try {
            const resp = await fetch(`${API}/assess-progress/${encodeURIComponent(progressRequestId)}`, {
                method: "GET",
                cache: "no-store",
                signal: pollCtrl.signal
            });
            if (!resp.ok || seqId !== activeAssessmentRequestId) return;
            const payload = await resp.json();
            if (payload && Array.isArray(payload.stages)) {
                renderAssessmentProgressStages(payload.stages);
            }
        } catch {
            // Silently ignore transient poll errors / aborts while main request is in flight.
        }
    };

    pollOnce();
    activeProgressPollTimer = setInterval(pollOnce, 800);
}

function cancelActiveReimplementation() {
    activeReimplRequestId += 1;
    if (activeReimplController) {
        activeReimplController.abort();
        activeReimplController = null;
    }
    const btn = document.getElementById("generateReimplBtn");
    if (btn) btn.disabled = false;
}

function resetReimplementationUI() {
    cancelActiveReimplementation();
    const section = document.getElementById("reimplBlueprintSection");
    const loading = document.getElementById("reimplLoading");
    const error = document.getElementById("reimplError");
    const results = document.getElementById("reimplResults");
    const cachedBadge = document.getElementById("reimplCachedBadge");
    if (section) section.classList.add("d-none");
    if (loading) loading.classList.add("d-none");
    if (error) {
        error.textContent = "";
        error.classList.add("d-none");
    }
    if (results) results.replaceChildren();
    if (cachedBadge) cachedBadge.classList.add("d-none");
}

function cancelActiveAssessment() {
    activeAssessmentRequestId += 1;
    stopAssessmentProgressPolling();
    cancelActiveReimplementation();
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

    const cachedBadge = document.getElementById("assessmentCachedBadge");
    const rerunBtn = document.getElementById("assessmentRerunBtn");
    if (cachedBadge) cachedBadge.classList.add("d-none");
    if (rerunBtn) rerunBtn.classList.add("d-none");

    document.getElementById("assessmentLoadingText").textContent =
        modeHint === "full_pdf"
            ? "Extracting full-PDF facts and evaluating novelty, feasibility, and research gaps..."
            : "Evaluating novelty, feasibility, and research gaps from title/abstract/idea...";

    document.getElementById("assessmentLoading").classList.remove("d-none");
    document.getElementById("assessmentError").classList.add("d-none");
    document.getElementById("assessmentError").textContent = "";
    document.getElementById("assessmentResults").classList.add("d-none");
    document.getElementById("assessmentProviderMeta").textContent = "";
    currentAssessmentData = null;
    resetReimplementationUI();

    const factorsCollapse = document.getElementById("assessmentFactorsCollapse");
    const evidenceCollapse = document.getElementById("assessmentEvidenceCollapse");
    const factsCollapse = document.getElementById("assessmentFactsCollapse");
    const mdCollapse = document.getElementById("assessmentMarkdownCollapse");
    if (factorsCollapse) factorsCollapse.classList.remove("show");
    if (evidenceCollapse) evidenceCollapse.classList.remove("show");
    if (factsCollapse) factsCollapse.classList.remove("show");
    if (mdCollapse) mdCollapse.classList.remove("show");

    if (typeof resetGraphViewState === "function") {
        resetGraphViewState();
    }

    if (modal) modal.show();
}

function showAssessmentError(message) {
    stopAssessmentProgressPolling();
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

function cleanSectionLabel(section, source = "") {
    const text = String(section ?? "").trim();
    if (!text || ["null", "none", "n/a", "unknown"].includes(text.toLowerCase())) {
        return String(source || "").trim().toLowerCase() === "openalex" ? "Abstract" : "";
    }
    return formatAssessmentLabel(text);
}

function cleanPageLabel(page) {
    if (page === null || page === undefined || typeof page === "boolean") return "";
    const raw = String(page).trim();
    if (!raw || ["null", "none", "nan"].includes(raw.toLowerCase())) return "";
    const num = Number(raw);
    if (!Number.isFinite(num) || num < 1 || !Number.isInteger(num)) return "";
    return `p. ${num}`;
}

function buildRetrievedMetaMap(retrievedEvidence) {
    const byPaperId = new Map();
    (Array.isArray(retrievedEvidence) ? retrievedEvidence : []).forEach(item => {
        if (!item || typeof item !== "object") return;
        const pid = String(item.paper_id || "").trim();
        if (!pid) return;
        const prev = byPaperId.get(pid) || {};
        byPaperId.set(pid, {
            doi: prev.doi || item.doi || item.DOI || item.paper_doi || "",
            url: prev.url || item.url || item.landing_url || "",
            title: prev.title || item.title || item.paper_title || "",
            year: prev.year !== undefined && prev.year !== null ? prev.year : item.year,
            source: prev.source || item.source || "",
            page: prev.page !== undefined && prev.page !== null ? prev.page : (item.page !== undefined && item.page !== null ? item.page : item.page_number),
            section: prev.section || item.section || ""
        });
    });
    return byPaperId;
}

function enrichEvidenceFact(fact, retrievedByPaperId) {
    if (!fact || typeof fact !== "object") return fact;
    const pid = String(fact.paper_id || "").trim();
    const fallback = (pid && retrievedByPaperId) ? retrievedByPaperId.get(pid) : null;
    if (!fallback) return fact;
    return {
        ...fact,
        doi: fact.doi || fallback.doi || "",
        url: fact.url || fallback.url || "",
        title: fact.title || fallback.title || "",
        year: fact.year !== undefined && fact.year !== null ? fact.year : fallback.year,
        source: fact.source || fallback.source || "",
        page: fact.page !== undefined && fact.page !== null ? fact.page : fallback.page,
        section: fact.section || fallback.section || ""
    };
}

function buildDoiLinkEl(rawDoi, className = "assess-doi-inline") {
    const cleaned = String(rawDoi ?? "").trim();
    if (!cleaned || ["null", "none", "n/a"].includes(cleaned.toLowerCase())) return null;
    const bare = cleaned
        .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
        .replace(/^doi:\s*/i, "")
        .trim();
    if (!/^10\.\d{4,9}\/\S+$/i.test(bare)) return null;

    const href = `https://doi.org/${bare}`;
    try {
        const parsed = new URL(href);
        if (parsed.protocol !== "https:" || parsed.hostname !== "doi.org") return null;
        const a = document.createElement("a");
        a.href = parsed.href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.className = className;
        a.textContent = `DOI: ${bare}`;
        a.addEventListener("click", event => event.stopPropagation());
        return a;
    } catch {
        return null;
    }
}

function buildSourceLinkEl(rawUrl, paperId, source, className = "assess-doi-inline") {
    let candidate = String(rawUrl ?? "").trim();
    if (!candidate || ["null", "none", "n/a"].includes(candidate.toLowerCase())) {
        const pid = String(paperId ?? "").trim();
        if (String(source || "").trim().toLowerCase() === "openalex" && /^W\d+$/i.test(pid)) {
            candidate = `https://openalex.org/${pid}`;
        } else {
            return null;
        }
    }
    try {
        const parsed = new URL(candidate);
        if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return null;
        const a = document.createElement("a");
        a.href = parsed.href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.className = className;
        a.textContent = parsed.hostname.includes("openalex.org") ? "OpenAlex" : "Source Link";
        a.addEventListener("click", event => event.stopPropagation());
        return a;
    } catch {
        return null;
    }
}

function buildSupportingSpansEl(spans, options = {}) {
    const valid = Array.isArray(spans)
        ? spans.filter(s => s && typeof s === "object" && String(s.quote || "").trim())
        : [];
    if (!valid.length) return null;

    const inline = Boolean(options.inline);
    const hideRef = Boolean(options.hideRef);
    const sourceHint = String(options.source || "");

    const wrap = document.createElement("div");
    wrap.className = inline ? "assess-span-list assess-span-list-inline" : "assess-span-list";

    valid.forEach(span => {
        const chip = document.createElement("div");
        chip.className = inline ? "assess-span-chip assess-span-chip-inline" : "assess-span-chip";

        const quoteEl = document.createElement("div");
        quoteEl.className = "assess-span-quote";
        quoteEl.textContent = `"${String(span.quote).replace(/\s+/g, " ").trim()}"`;
        chip.appendChild(quoteEl);

        const metaRow = document.createElement("div");
        metaRow.className = "assess-span-meta";

        const locParts = [];
        if (!hideRef && span.ref_id) locParts.push(String(span.ref_id).trim());
        const secLabel = cleanSectionLabel(span.section, sourceHint);
        if (secLabel) locParts.push(secLabel);
        const pageLabel = cleanPageLabel(span.page);
        if (pageLabel) locParts.push(pageLabel);

        const lineStart = Number.isInteger(span.line_start) && span.line_start >= 1 ? span.line_start : null;
        const lineEnd = Number.isInteger(span.line_end) && span.line_end >= 1 ? span.line_end : null;
        const sentIdx = Number.isInteger(span.sentence_index) && span.sentence_index >= 1 ? span.sentence_index : null;
        if (pageLabel && lineStart !== null) {
            locParts.push(lineEnd !== null && lineEnd > lineStart ? `Lines ${lineStart}–${lineEnd}` : `Line ${lineStart}`);
        } else if (!pageLabel && sentIdx !== null) {
            locParts.push(`Sentence ${sentIdx}`);
        } else if (!pageLabel && lineStart !== null) {
            locParts.push(lineEnd !== null && lineEnd > lineStart ? `Lines ${lineStart}–${lineEnd}` : `Line ${lineStart}`);
        }

        if (!locParts.length) {
            locParts.push("Abstract");
        }
        const locEl = document.createElement("span");
        locEl.textContent = locParts.join(" · ");
        metaRow.appendChild(locEl);

        if (span.verified === true) {
            const vBadge = document.createElement("span");
            vBadge.className = "badge-span-verified";
            vBadge.textContent = "Verified";
            metaRow.appendChild(vBadge);
        }

        chip.appendChild(metaRow);
        wrap.appendChild(chip);
    });

    return wrap;
}

function renderFeasibilityFactors(factors) {
    const section = document.getElementById("assessmentFactorsSection");
    const list = document.getElementById("assessmentFactorsList");
    if (!section || !list) return;
    list.replaceChildren();

    const items = Array.isArray(factors) ? factors.filter(f => f && typeof f === "object") : [];
    if (!items.length) {
        section.classList.add("d-none");
        return;
    }

    section.classList.remove("d-none");
    items.forEach(factor => {
        const card = document.createElement("div");
        card.className = "assess-factor-item";

        const head = document.createElement("div");
        head.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1";

        const nameEl = document.createElement("strong");
        nameEl.textContent = formatAssessmentLabel(factor.factor || "Factor");
        head.appendChild(nameEl);

        if (factor.rating) {
            const r = String(factor.rating).toLowerCase();
            const isRisk = String(factor.factor || "").toLowerCase() === "technical_risk";
            const good = isRisk ? r === "low" : r === "high";
            const bad = isRisk ? r === "high" : r === "low";
            const badge = document.createElement("span");
            badge.className = `paper-badge ${good ? "badge-rel-novel" : bad ? "badge-rel-danger" : "badge-rel-amber"}`;
            badge.textContent = formatAssessmentLabel(r);
            head.appendChild(badge);
        }
        card.appendChild(head);

        if (factor.reasoning) {
            const reasoning = document.createElement("p");
            reasoning.className = "small mb-1";
            reasoning.textContent = String(factor.reasoning);
            card.appendChild(reasoning);
        }
        if (factor.mitigation) {
            const mit = document.createElement("p");
            mit.className = "small text-muted mb-0";
            const lbl = document.createElement("strong");
            lbl.textContent = "Mitigation: ";
            mit.append(lbl, document.createTextNode(String(factor.mitigation)));
            card.appendChild(mit);
        }

        const spansEl = buildSupportingSpansEl(factor.supporting_spans);
        if (spansEl) card.appendChild(spansEl);

        list.appendChild(card);
    });
}

function renderClaimTraceability(links, inputClaims, evidenceFacts, summary, retrievedEvidence = []) {
    const badge = document.getElementById("assessmentTraceabilityBadge");
    const summaryEl = document.getElementById("assessmentTraceabilitySummary");
    const unavailableEl = document.getElementById("assessmentTraceabilityUnavailable");
    const contentEl = document.getElementById("assessmentTraceabilityContent");
    const filtersEl = document.getElementById("assessmentTraceFilters");
    const tbody = document.getElementById("assessmentTraceTableBody");
    const emptyFilterEl = document.getElementById("assessmentTraceEmptyFilter");
    if (!contentEl || !tbody || !filtersEl) return;

    tbody.replaceChildren();
    filtersEl.replaceChildren();
    if (emptyFilterEl) emptyFilterEl.classList.add("d-none");

    const rows = Array.isArray(links) ? links.filter(l => l && typeof l === "object") : [];
    if (!rows.length) {
        if (badge) badge.classList.add("d-none");
        if (summaryEl) {
            summaryEl.textContent = "";
            summaryEl.classList.add("d-none");
        }
        contentEl.classList.add("d-none");
        if (unavailableEl) unavailableEl.classList.remove("d-none");
        return;
    }

    if (unavailableEl) unavailableEl.classList.add("d-none");
    contentEl.classList.remove("d-none");

    // Index input claims (U#) and retrieved evidence facts (P#).
    const claimsById = new Map();
    (Array.isArray(inputClaims) ? inputClaims : []).forEach(c => {
        if (c && typeof c === "object" && c.claim_id) {
            claimsById.set(String(c.claim_id).trim(), c);
        }
    });

    const retrievedByPaperId = buildRetrievedMetaMap(retrievedEvidence);
    const factsById = new Map();
    (Array.isArray(evidenceFacts) ? evidenceFacts : []).forEach(f => {
        if (f && typeof f === "object" && f.evidence_id) {
            factsById.set(String(f.evidence_id).trim(), enrichEvidenceFact(f, retrievedByPaperId));
        }
    });

    // Coverage badge & summary header.
    const verifiedCount = rows.filter(r => String(r.relation || "").toLowerCase() !== "unverified").length;
    const linkedCount = rows.filter(r => Array.isArray(r.evidence_ids) && r.evidence_ids.length > 0).length;
    if (badge) {
        badge.className = "paper-badge badge-open-access";
        badge.textContent = `${verifiedCount}/${rows.length} claims verified · ${linkedCount} linked`;
        badge.classList.remove("d-none");
    }

    if (summaryEl) {
        if (typeof summary === "string" && summary.trim()) {
            summaryEl.textContent = summary.trim();
            summaryEl.classList.remove("d-none");
        } else if (summary && typeof summary === "object") {
            const parts = Object.entries(summary)
                .filter(([, v]) => v !== null && v !== undefined && v !== "")
                .map(([k, v]) => `${formatAssessmentLabel(k)}: ${v}`);
            if (parts.length) {
                summaryEl.textContent = parts.join(" · ");
                summaryEl.classList.remove("d-none");
            } else {
                summaryEl.textContent = "";
                summaryEl.classList.add("d-none");
            }
        } else {
            summaryEl.textContent = "";
            summaryEl.classList.add("d-none");
        }
    }

    const relationMeta = {
        novel: { label: "Novel", cls: "badge-rel-novel" },
        supported: { label: "Supported", cls: "badge-rel-supported" },
        incremental: { label: "Incremental", cls: "badge-rel-amber" },
        unverified: { label: "Unverified", cls: "badge-rel-amber" },
        overlaps: { label: "Overlaps", cls: "badge-rel-danger" },
        contradicts: { label: "Contradicts", cls: "badge-rel-danger" }
    };

    const impactMeta = {
        positive: { symbol: "+", label: "Positive impact", cls: "impact-pos" },
        neutral: { symbol: "•", label: "Neutral impact", cls: "impact-neu" },
        negative: { symbol: "−", label: "Negative impact", cls: "impact-neg" }
    };

    // Count relations for filter pill labels.
    const counts = {
        all: rows.length,
        novel: 0,
        incremental: 0,
        overlaps: 0,
        supported: 0,
        contradicts: 0,
        unverified: 0
    };

    // Build table rows.
    const trElements = [];
    rows.forEach(link => {
        const claimId = String(link.claim_id || "").trim();
        const relation = String(link.relation || "unverified").toLowerCase();
        const impact = String(link.score_impact || "neutral").toLowerCase();
        if (Object.prototype.hasOwnProperty.call(counts, relation)) {
            counts[relation] += 1;
        }

        const tr = document.createElement("tr");
        tr.dataset.relation = relation;

        // Partition verbatim spans directly into U# (Column 1) and matching P# cards (Column 2).
        const allSpans = Array.isArray(link.supporting_spans) ? link.supporting_spans : [];
        const uSpans = allSpans.filter(
            sp => sp && typeof sp === "object" && (sp.source === "uploaded_pdf" || String(sp.ref_id || "").trim() === claimId)
        );
        const pSpansById = new Map();
        allSpans.forEach(sp => {
            if (!sp || typeof sp !== "object" || sp.source !== "evidence_paper") return;
            const ref = String(sp.ref_id || "").trim();
            if (!ref) return;
            if (!pSpansById.has(ref)) pSpansById.set(ref, []);
            pSpansById.get(ref).push(sp);
        });

        // Column 1: Input Claim (U#) + its verbatim quote(s)
        const tdClaim = document.createElement("td");
        const claimHead = document.createElement("div");
        claimHead.className = "d-flex flex-wrap align-items-center gap-1 mb-1";

        const uBadge = document.createElement("span");
        uBadge.className = "assess-u-pill";
        uBadge.textContent = claimId || "U?";
        claimHead.appendChild(uBadge);

        const claimObj = claimsById.get(claimId);
        if (claimObj && claimObj.category) {
            const catTag = document.createElement("span");
            catTag.className = "assess-claim-tag";
            const tagParts = [formatAssessmentLabel(claimObj.category)];
            const claimSec = cleanSectionLabel(claimObj.section);
            if (claimSec) tagParts.push(claimSec);
            if (claimObj.page !== undefined && claimObj.page !== null && claimObj.page !== "") {
                tagParts.push(`p. ${claimObj.page}`);
            }
            catTag.textContent = tagParts.join(" · ");
            claimHead.appendChild(catTag);
        }
        tdClaim.appendChild(claimHead);

        const claimText = document.createElement("div");
        claimText.className = "assess-trace-text";
        claimText.textContent = (claimObj && claimObj.text) ? String(claimObj.text) : "Claim text unavailable.";
        tdClaim.appendChild(claimText);

        const uSpansEl = buildSupportingSpansEl(uSpans, { inline: true, hideRef: true });
        if (uSpansEl) tdClaim.appendChild(uSpansEl);
        tr.appendChild(tdClaim);

        // Column 2: Linked Evidence (P#) — each chip shows its own verified verbatim quote
        const tdEv = document.createElement("td");
        const eids = Array.isArray(link.evidence_ids) ? link.evidence_ids : [];
        if (!eids.length) {
            const noneEl = document.createElement("span");
            noneEl.className = "assess-trace-none";
            noneEl.textContent = "No matching prior evidence";
            tdEv.appendChild(noneEl);
        } else {
            const chipList = document.createElement("div");
            chipList.className = "assess-p-list";
            eids.forEach(rawEid => {
                const eid = String(rawEid || "").trim();
                if (!eid) return;
                const factObj = factsById.get(eid);

                const chip = document.createElement("div");
                chip.className = "assess-p-chip";

                const chipHead = document.createElement("div");
                chipHead.className = "d-flex flex-wrap align-items-center gap-1 mb-1";

                const pBadge = document.createElement("span");
                pBadge.className = "assess-p-pill";
                pBadge.textContent = eid;
                chipHead.appendChild(pBadge);

                if (factObj) {
                    const titleSpan = document.createElement("strong");
                    titleSpan.className = "assess-p-title";
                    const baseTitle = factObj.title || factObj.paper_id || eid;
                    titleSpan.textContent =
                        factObj.year !== undefined && factObj.year !== null && factObj.year !== ""
                            ? `${baseTitle} (${factObj.year})`
                            : String(baseTitle);
                    chipHead.appendChild(titleSpan);
                }
                chip.appendChild(chipHead);

                const evSource = factObj ? String(factObj.source || "") : "";
                if (factObj) {
                    const locParts = [];
                    if (evSource) {
                        locParts.push(evSource === "openalex" ? "OpenAlex" : evSource === "chromadb" ? "ChromaDB" : evSource);
                    }
                    const evSec = cleanSectionLabel(factObj.section, evSource);
                    if (evSec) locParts.push(evSec);
                    const evPage = cleanPageLabel(factObj.page);
                    if (evPage) locParts.push(evPage);
                    if (locParts.length) {
                        const locEl = document.createElement("div");
                        locEl.className = "assess-p-meta";
                        locEl.textContent = locParts.join(" · ");
                        chip.appendChild(locEl);
                    }
                    const doiEl = buildDoiLinkEl(factObj.doi, "assess-doi-inline");
                    if (doiEl) {
                        chip.appendChild(doiEl);
                    } else {
                        const fallbackLink = buildSourceLinkEl(factObj.url, factObj.paper_id, evSource, "assess-doi-inline");
                        if (fallbackLink) chip.appendChild(fallbackLink);
                    }
                }

                const matchingPSpans = pSpansById.get(eid) || [];
                const pSpansEl = buildSupportingSpansEl(matchingPSpans, {
                    inline: true,
                    hideRef: true,
                    source: evSource
                });
                if (pSpansEl) {
                    chip.appendChild(pSpansEl);
                } else if (factObj && factObj.fact) {
                    const factEl = document.createElement("div");
                    factEl.className = "assess-p-fact";
                    const cleaned = String(factObj.fact).replace(/\s+/g, " ").trim();
                    factEl.textContent = cleaned.length > 180 ? `${cleaned.slice(0, 177).trimEnd()}...` : cleaned;
                    chip.appendChild(factEl);
                }
                chipList.appendChild(chip);
            });
            tdEv.appendChild(chipList);
        }
        tr.appendChild(tdEv);

        // Column 3: Relation & Impact
        const tdRel = document.createElement("td");
        const relWrap = document.createElement("div");
        relWrap.className = "d-flex flex-wrap align-items-center gap-2";

        const rMeta = relationMeta[relation] || { label: formatAssessmentLabel(relation), cls: "badge-rel-amber" };
        const relBadge = document.createElement("span");
        relBadge.className = `paper-badge ${rMeta.cls}`;
        relBadge.textContent = rMeta.label;
        relWrap.appendChild(relBadge);

        const iMeta = impactMeta[impact] || impactMeta.neutral;
        const impBadge = document.createElement("span");
        impBadge.className = `assess-impact-pill ${iMeta.cls}`;
        impBadge.title = iMeta.label;
        impBadge.setAttribute("aria-label", iMeta.label);
        impBadge.textContent = iMeta.symbol;
        relWrap.appendChild(impBadge);

        tdRel.appendChild(relWrap);
        tr.appendChild(tdRel);

        // Column 4: Audit Rationale (kept clean — quotes live inside U# and P# cards)
        const tdRat = document.createElement("td");
        const ratEl = document.createElement("div");
        ratEl.className = "assess-trace-text";
        ratEl.textContent = link.rationale ? String(link.rationale) : "—";
        tdRat.appendChild(ratEl);
        tr.appendChild(tdRat);

        tbody.appendChild(tr);
        trElements.push(tr);
    });

    // Build client-side filter pills.
    const filterDefs = [
        ["all", "All"],
        ["novel", "Novel"],
        ["incremental", "Incremental"],
        ["overlaps", "Overlaps"],
        ["supported", "Supported"],
        ["contradicts", "Contradicts"],
        ["unverified", "Unverified"]
    ];

    function applyFilter(selectedKey) {
        let visibleCount = 0;
        trElements.forEach(tr => {
            const show = selectedKey === "all" || tr.dataset.relation === selectedKey;
            tr.classList.toggle("d-none", !show);
            if (show) visibleCount += 1;
        });
        filtersEl.querySelectorAll(".assess-trace-filter").forEach(btn => {
            btn.classList.toggle("active", btn.dataset.filter === selectedKey);
        });
        if (emptyFilterEl) {
            emptyFilterEl.classList.toggle("d-none", visibleCount > 0);
        }
    }

    filterDefs.forEach(([key, label]) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `assess-trace-filter${key === "all" ? " active" : ""}`;
        btn.dataset.filter = key;
        btn.textContent = `${label} (${counts[key] || 0})`;
        btn.addEventListener("click", () => applyFilter(key));
        filtersEl.appendChild(btn);
    });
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
        const rawDoi = item.doi || item.DOI || item.paper_doi;
        if (!entry.doi && rawDoi) entry.doi = String(rawDoi).trim();

        const sec = cleanSectionLabel(item.section, item.source);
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

    renderFeasibilityFactors(feasibility.factors);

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

    renderClaimTraceability(
        data.claim_evidence_links,
        data.input_claims,
        data.evidence_facts,
        data.traceability_summary,
        data.retrieved_evidence
    );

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
    if (data.cached === true) metaParts.push("Loaded from cache");
    document.getElementById("assessmentProviderMeta").textContent = metaParts.join(" · ");

    const cachedBadge = document.getElementById("assessmentCachedBadge");
    const rerunBtn = document.getElementById("assessmentRerunBtn");
    const isCached = data.cached === true;
    if (cachedBadge) cachedBadge.classList.toggle("d-none", !isCached);
    if (rerunBtn) rerunBtn.classList.toggle("d-none", !(isCached && lastAssessmentAction));

    if (typeof setGraphAssessmentData === "function") {
        setGraphAssessmentData(data, fallbackTitle || data.idea || "Assessment");
    }

    currentAssessmentData = data;
    resetReimplementationUI();
    renderJoinedReferenceIntegrity(data && data.reference_integrity ? data.reference_integrity : null);
    renderExecutionPlan(data && data.execution_plan ? data.execution_plan : null);
    stopAssessmentProgressPolling();
}

function _reimplMakeSectionCard(titleText, iconClass, count) {
    const card = document.createElement("div");
    card.className = "reimpl-card";

    const header = document.createElement("div");
    header.className = "reimpl-card-header";

    const titleWrap = document.createElement("div");
    titleWrap.className = "d-flex align-items-center gap-2";
    const icon = document.createElement("i");
    icon.className = `bi ${iconClass}`;
    icon.setAttribute("aria-hidden", "true");
    const heading = document.createElement("h6");
    heading.className = "mb-0";
    heading.textContent = titleText;
    titleWrap.append(icon, heading);
    header.appendChild(titleWrap);

    if (typeof count === "number") {
        const badge = document.createElement("span");
        badge.className = "reimpl-count-badge";
        badge.textContent = String(count);
        header.appendChild(badge);
    }

    const body = document.createElement("div");
    body.className = "reimpl-card-body";
    card.append(header, body);
    return { card, body };
}

function _reimplMakePill(text, className = "reimpl-tag") {
    const pill = document.createElement("span");
    pill.className = className;
    pill.textContent = String(text || "");
    return pill;
}

function renderReimplementationBlueprint(payload) {
    const section = document.getElementById("reimplBlueprintSection");
    const resultsEl = document.getElementById("reimplResults");
    const cachedBadge = document.getElementById("reimplCachedBadge");
    if (!section || !resultsEl) return;

    const plan = payload && payload.plan && typeof payload.plan === "object" ? payload.plan : null;
    resultsEl.replaceChildren();
    section.classList.remove("d-none");

    if (cachedBadge) {
        cachedBadge.classList.toggle("d-none", !(payload && payload.cached === true));
    }
    if (!plan) {
        const empty = document.createElement("div");
        empty.className = "empty-state-sm";
        empty.textContent = "No re-implementation blueprint returned.";
        resultsEl.appendChild(empty);
        return;
    }

    // Executive Summary banner
    if (plan.executive_summary) {
        const exec = document.createElement("div");
        exec.className = "reimpl-exec-banner";
        const lbl = document.createElement("div");
        lbl.className = "reimpl-exec-label";
        lbl.textContent = "Executive Summary";
        const txt = document.createElement("p");
        txt.className = "mb-0 small";
        txt.textContent = String(plan.executive_summary);
        exec.append(lbl, txt);
        resultsEl.appendChild(exec);
    }

    // 1. Positioning & Novelty Upgrade
    const posItems = Array.isArray(plan.positioning_upgrade) ? plan.positioning_upgrade : [];
    const posSec = _reimplMakeSectionCard("1. Positioning & Novelty Upgrade", "bi-compass", posItems.length);
    if (!posItems.length) {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No positioning changes suggested.";
        posSec.body.appendChild(none);
    } else {
        posItems.forEach(item => {
            const row = document.createElement("div");
            row.className = "reimpl-item";

            const top = document.createElement("div");
            top.className = "d-flex flex-wrap align-items-center gap-2 mb-1";
            top.appendChild(_reimplMakePill(item.target_claim_or_gap || "Positioning", "reimpl-target-pill"));
            const refs = Array.isArray(item.differentiate_against_refs) ? item.differentiate_against_refs : [];
            refs.forEach(r => top.appendChild(_reimplMakePill(`vs ${r}`, "reimpl-tag")));
            row.appendChild(top);

            const weak = document.createElement("div");
            weak.className = "small mb-1";
            const weakLbl = document.createElement("strong");
            weakLbl.textContent = "Current Weakness: ";
            weak.append(weakLbl, document.createTextNode(String(item.current_weakness || "")));
            row.appendChild(weak);

            const reframe = document.createElement("div");
            reframe.className = "small reimpl-highlight-text";
            const reframeLbl = document.createElement("strong");
            reframeLbl.textContent = "Proposed Reframe: ";
            reframe.append(reframeLbl, document.createTextNode(String(item.proposed_reframe || "")));
            row.appendChild(reframe);

            posSec.body.appendChild(row);
        });
    }
    resultsEl.appendChild(posSec.card);

    // 2. Revised Methodology / Architecture (Current -> Proposed)
    const methItems = Array.isArray(plan.methodology_changes) ? plan.methodology_changes : [];
    const methSec = _reimplMakeSectionCard("2. Revised Methodology / Architecture", "bi-diagram-3", methItems.length);
    if (!methItems.length) {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No architectural changes suggested.";
        methSec.body.appendChild(none);
    } else {
        methItems.forEach(item => {
            const row = document.createElement("div");
            row.className = "reimpl-item";

            const top = document.createElement("div");
            top.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-2";
            const comp = document.createElement("strong");
            comp.className = "small";
            comp.textContent = String(item.component || "Component");
            top.append(comp, _reimplMakePill(item.targets_id || "general", "reimpl-target-pill"));
            row.appendChild(top);

            const diffGrid = document.createElement("div");
            diffGrid.className = "reimpl-diff-grid mb-2";

            const curBox = document.createElement("div");
            curBox.className = "reimpl-diff-box is-current";
            const curLbl = document.createElement("div");
            curLbl.className = "reimpl-diff-label";
            curLbl.textContent = "Current";
            const curVal = document.createElement("div");
            curVal.className = "small";
            curVal.textContent = String(item.current_approach || "");
            curBox.append(curLbl, curVal);

            const propBox = document.createElement("div");
            propBox.className = "reimpl-diff-box is-proposed";
            const propLbl = document.createElement("div");
            propLbl.className = "reimpl-diff-label";
            propLbl.textContent = "Proposed →";
            const propVal = document.createElement("div");
            propVal.className = "small";
            propVal.textContent = String(item.proposed_reimplementation || "");
            propBox.append(propLbl, propVal);

            diffGrid.append(curBox, propBox);
            row.appendChild(diffGrid);

            const rat = document.createElement("div");
            rat.className = "small text-muted";
            const ratLbl = document.createElement("strong");
            ratLbl.textContent = "Rationale: ";
            rat.append(ratLbl, document.createTextNode(String(item.rationale || "")));
            row.appendChild(rat);

            methSec.body.appendChild(row);
        });
    }
    resultsEl.appendChild(methSec.card);

    // 3. Datasets, Baselines & Controls
    const dbItems = Array.isArray(plan.datasets_and_baselines) ? plan.datasets_and_baselines : [];
    const dbSec = _reimplMakeSectionCard("3. Datasets, Baselines & Controls", "bi-database-check", dbItems.length);
    if (!dbItems.length) {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No datasets, baselines, or controls specified.";
        dbSec.body.appendChild(none);
    } else {
        const grid = document.createElement("div");
        grid.className = "reimpl-two-col";
        dbItems.forEach(item => {
            const box = document.createElement("div");
            box.className = "reimpl-item";

            const top = document.createElement("div");
            top.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1";
            const typeKey = String(item.item_type || "dataset").toLowerCase();
            top.append(
                _reimplMakePill(typeKey.toUpperCase(), `reimpl-type-pill is-${typeKey}`),
                _reimplMakePill(item.targets_id || "general", "reimpl-target-pill")
            );
            const nameEl = document.createElement("div");
            nameEl.className = "small fw-semibold mb-1";
            nameEl.textContent = String(item.name_or_spec || "");
            const purpEl = document.createElement("div");
            purpEl.className = "small text-muted";
            purpEl.textContent = String(item.purpose || "");
            box.append(top, nameEl, purpEl);
            grid.appendChild(box);
        });
        dbSec.body.appendChild(grid);
    }
    resultsEl.appendChild(dbSec.card);

    // 4. Ablation & Evaluation Protocol
    const abItems = Array.isArray(plan.ablation_and_evaluation) ? plan.ablation_and_evaluation : [];
    const abSec = _reimplMakeSectionCard("4. Ablation & Evaluation Protocol", "bi-clipboard-data", abItems.length);
    if (!abItems.length) {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No ablation experiments specified.";
        abSec.body.appendChild(none);
    } else {
        abItems.forEach(item => {
            const row = document.createElement("div");
            row.className = "reimpl-item";

            const top = document.createElement("div");
            top.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1";
            const expName = document.createElement("strong");
            expName.className = "small";
            expName.textContent = String(item.experiment || "Experiment");
            top.append(expName, _reimplMakePill(item.targets_id || "general", "reimpl-target-pill"));
            row.appendChild(top);

            const metrics = Array.isArray(item.metrics) ? item.metrics : [];
            if (metrics.length) {
                const mWrap = document.createElement("div");
                mWrap.className = "d-flex flex-wrap gap-1 mb-1";
                metrics.forEach(m => mWrap.appendChild(_reimplMakePill(m, "reimpl-tag")));
                row.appendChild(mWrap);
            }

            const crit = document.createElement("div");
            crit.className = "small";
            const critLbl = document.createElement("strong");
            critLbl.textContent = "Success Criteria: ";
            crit.append(critLbl, document.createTextNode(String(item.success_criteria || "")));
            row.appendChild(crit);

            abSec.body.appendChild(row);
        });
    }
    resultsEl.appendChild(abSec.card);

    // 5. Phased Implementation Roadmap
    const phases = Array.isArray(plan.implementation_roadmap) ? plan.implementation_roadmap : [];
    const rmSec = _reimplMakeSectionCard("5. Phased Implementation Roadmap", "bi-signpost-split", phases.length);
    if (!phases.length) {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No roadmap phases specified.";
        rmSec.body.appendChild(none);
    } else {
        phases.forEach(item => {
            const row = document.createElement("div");
            row.className = "reimpl-item";

            const top = document.createElement("div");
            top.className = "d-flex flex-wrap align-items-center gap-2 mb-1";
            top.appendChild(_reimplMakePill(item.phase || "Phase", "reimpl-phase-pill"));
            const titleEl = document.createElement("strong");
            titleEl.className = "small";
            titleEl.textContent = String(item.title || "");
            top.appendChild(titleEl);
            row.appendChild(top);

            const tasks = Array.isArray(item.tasks) ? item.tasks : [];
            if (tasks.length) {
                const ul = document.createElement("ul");
                ul.className = "reimpl-task-list small mb-1";
                tasks.forEach(t => {
                    const li = document.createElement("li");
                    li.textContent = String(t);
                    ul.appendChild(li);
                });
                row.appendChild(ul);
            }

            if (item.deliverable) {
                const del = document.createElement("div");
                del.className = "small reimpl-highlight-text";
                const delLbl = document.createElement("strong");
                delLbl.textContent = "Deliverable: ";
                del.append(delLbl, document.createTextNode(String(item.deliverable)));
                row.appendChild(del);
            }
            rmSec.body.appendChild(row);
        });
    }
    resultsEl.appendChild(rmSec.card);

    // 6. Expected Impact Summary
    const impact = plan.expected_impact && typeof plan.expected_impact === "object" ? plan.expected_impact : null;
    const impSec = _reimplMakeSectionCard("6. Expected Impact Summary", "bi-graph-up-arrow");
    if (impact) {
        const grid = document.createElement("div");
        grid.className = "reimpl-impact-grid";
        [
            { label: "Novelty Lift", value: impact.novelty_lift },
            { label: "Feasibility Lift", value: impact.feasibility_lift },
            { label: "Gap Coverage", value: impact.gap_coverage }
        ].forEach(entry => {
            const box = document.createElement("div");
            box.className = "reimpl-impact-box";
            const lbl = document.createElement("div");
            lbl.className = "reimpl-diff-label";
            lbl.textContent = entry.label;
            const val = document.createElement("div");
            val.className = "small";
            val.textContent = String(entry.value || "—");
            box.append(lbl, val);
            grid.appendChild(box);
        });
        impSec.body.appendChild(grid);
    } else {
        const none = document.createElement("div");
        none.className = "small text-muted";
        none.textContent = "No expected impact summary returned.";
        impSec.body.appendChild(none);
    }
    resultsEl.appendChild(impSec.card);
}

async function generateMethodologyReimplementation() {
    if (!currentAssessmentData || typeof currentAssessmentData !== "object") return;

    const section = document.getElementById("reimplBlueprintSection");
    const loading = document.getElementById("reimplLoading");
    const errorEl = document.getElementById("reimplError");
    const resultsEl = document.getElementById("reimplResults");
    const btn = document.getElementById("generateReimplBtn");

    cancelActiveReimplementation();
    const controller = new AbortController();
    activeReimplController = controller;
    const reqId = activeReimplRequestId;

    if (section) section.classList.remove("d-none");
    if (loading) loading.classList.remove("d-none");
    if (errorEl) {
        errorEl.textContent = "";
        errorEl.classList.add("d-none");
    }
    if (resultsEl) resultsEl.replaceChildren();
    if (btn) btn.disabled = true;

    try {
        const payload = await apiRequest(`${API}/execution-plan/reimplement`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                assessment: currentAssessmentData,
                report_id: currentAssessmentData.report_id || null
            }),
            signal: controller.signal
        });
        if (reqId !== activeReimplRequestId) return;
        renderReimplementationBlueprint(payload);
    } catch (error) {
        if (reqId !== activeReimplRequestId || error?.name === "AbortError") return;
        if (errorEl) {
            errorEl.textContent = error.message || "Failed to generate methodology re-implementation plan.";
            errorEl.classList.remove("d-none");
        }
    } finally {
        if (reqId !== activeReimplRequestId) return;
        activeReimplController = null;
        if (loading) loading.classList.add("d-none");
        if (btn) btn.disabled = false;
    }
}

function renderExecutionPlan(plan) {
    const summaryEl = document.getElementById("executionPlanSummary");
    const bodyEl = document.getElementById("executionPlanBody");
    if (!summaryEl || !bodyEl) return;

    summaryEl.replaceChildren();
    bodyEl.replaceChildren();

    const p0 = Array.isArray(plan && plan.p0_critical_integrity) ? plan.p0_critical_integrity : [];
    const p1 = Array.isArray(plan && plan.p1_feasibility_and_evidence) ? plan.p1_feasibility_and_evidence : [];
    const p2 = Array.isArray(plan && plan.p2_novelty_and_gaps) ? plan.p2_novelty_and_gaps : [];
    const summary = (plan && plan.summary) || {
        total_actions: p0.length + p1.length + p2.length,
        p0_count: p0.length,
        p1_count: p1.length,
        p2_count: p2.length,
        mode: "deterministic_zero_llm"
    };

    const summaryText = document.createElement("strong");
    summaryText.className = "small";
    summaryText.textContent =
        `P0 Critical (${summary.p0_count || 0}) \u00b7 ` +
        `P1 Feasibility (${summary.p1_count || 0}) \u00b7 ` +
        `P2 Novelty & Gaps (${summary.p2_count || 0})`;

    const modeBadge = document.createElement("span");
    modeBadge.className = "paper-badge badge-open-access";
    modeBadge.textContent = "0 LLM calls";

    summaryEl.append(summaryText, modeBadge);

    if (!plan || (p0.length === 0 && p1.length === 0 && p2.length === 0)) {
        const empty = document.createElement("div");
        empty.className = "empty-state-sm";
        empty.textContent = plan
            ? "No action items triggered — all checks are clean."
            : "Execution Plan unavailable for this saved report.";
        bodyEl.appendChild(empty);
        return;
    }

    const sections = [
        { title: "P0 — Critical Integrity", items: p0, border: "#DC3545", bg: "#FDF0F2", fg: "#B02A37" },
        { title: "P1 — Feasibility & Evidence", items: p1, border: "#D97706", bg: "#FFF8EB", fg: "#9A5B00" },
        { title: "P2 — Novelty & Gaps", items: p2, border: "#4569F5", bg: "#EEF3FF", fg: "#1D4ED8" }
    ];

    sections.forEach(sec => {
        const details = document.createElement("details");
        details.open = sec.items.length > 0;
        details.className = "mb-3 rounded-3";
        details.style.border = `1px solid ${sec.border}`;
        details.style.background = "#FFFFFF";
        details.style.overflow = "hidden";

        const head = document.createElement("summary");
        head.className = "px-3 py-2 fw-bold small";
        head.style.background = sec.bg;
        head.style.color = sec.fg;
        head.style.cursor = "pointer";
        head.textContent = `${sec.title} (${sec.items.length})`;
        details.appendChild(head);

        const content = document.createElement("div");
        content.className = "p-3 d-flex flex-column gap-2";

        if (!sec.items.length) {
            const none = document.createElement("div");
            none.className = "small text-muted";
            none.textContent = "No items in this bucket.";
            content.appendChild(none);
        } else {
            sec.items.forEach(item => {
                const card = document.createElement("div");
                card.className = "p-2 px-3 rounded-2 border";

                const topRow = document.createElement("div");
                topRow.className = "d-flex flex-wrap align-items-center justify-content-between gap-2 mb-1";

                const leftMeta = document.createElement("div");
                leftMeta.className = "d-flex flex-wrap align-items-center gap-2";

                const targetBadge = document.createElement("span");
                targetBadge.className = "paper-badge";
                targetBadge.style.background = sec.bg;
                targetBadge.style.color = sec.fg;
                targetBadge.style.border = `1px solid ${sec.border}`;
                targetBadge.textContent = String(item.target_id || item.id || "");
                leftMeta.appendChild(targetBadge);

                if (item.source_provenance) {
                    const prov = document.createElement("span");
                    prov.className = "small text-muted";
                    prov.textContent = String(item.source_provenance);
                    leftMeta.appendChild(prov);
                }
                topRow.appendChild(leftMeta);

                if (item.estimated_impact) {
                    const imp = document.createElement("span");
                    imp.className = "small text-muted";
                    imp.textContent = String(item.estimated_impact);
                    topRow.appendChild(imp);
                }
                card.appendChild(topRow);

                if (item.issue) {
                    const issueEl = document.createElement("div");
                    issueEl.className = "small mb-1";
                    const lbl = document.createElement("strong");
                    lbl.textContent = "Issue: ";
                    issueEl.append(lbl, document.createTextNode(String(item.issue)));
                    card.appendChild(issueEl);
                }
                if (item.action) {
                    const actEl = document.createElement("div");
                    actEl.className = "small";
                    const lbl = document.createElement("strong");
                    lbl.textContent = "Action: ";
                    actEl.append(lbl, document.createTextNode(String(item.action)));
                    card.appendChild(actEl);
                }
                content.appendChild(card);
            });
        }

        details.appendChild(content);
        bodyEl.appendChild(details);
    });
}

function renderJoinedReferenceIntegrity(refReport) {
    const badge = document.getElementById("assessmentIntegrityBadge");
    const resultsEl = document.getElementById("refAuditResults");
    const errorEl = document.getElementById("refAuditError");
    const loadingEl = document.getElementById("refAuditLoading");

    if (loadingEl) loadingEl.classList.add("d-none");
    if (errorEl) {
        errorEl.textContent = "";
        errorEl.classList.add("d-none");
    }

    if (!refReport || typeof refReport !== "object") {
        if (badge) {
            badge.textContent = "";
            badge.classList.add("d-none");
        }
        return;
    }

    const verdicts = Array.isArray(refReport.verdicts) ? refReport.verdicts : [];
    const summary = refReport.summary || {
        total: verdicts.length,
        verified: verdicts.filter(v => v && v.verdict === "verified").length,
        unverified: verdicts.filter(v => v && v.verdict === "unverified").length,
        contaminated: verdicts.filter(v => v && v.verdict === "contaminated").length
    };
    const vCount = Number(summary.verified || 0);
    const uCount = Number(summary.unverified || 0);
    const cCount = Number(summary.contaminated || 0);

    if (badge) {
        badge.textContent = `${vCount} Verified · ${uCount} Unverified · ${cCount} Contaminated`;
        badge.className = `paper-badge border-0 ${
            cCount > 0 ? "badge-rel-danger" : uCount > 0 ? "badge-rel-amber" : "badge-rel-novel"
        }`;
        badge.style.cursor = "pointer";
        badge.classList.remove("d-none");
    }

    if (resultsEl && window.ResearchMateRefIntegrity) {
        window.ResearchMateRefIntegrity.renderReport(resultsEl, refReport);
        const sens = refReport.sensitivity;
        if (sens && sens.all_evidence && sens.clean_only) {
            const sensCard = document.createElement("div");
            sensCard.className = "mt-3 p-3 rounded-3 border bg-light small";
            const dNov = Number(sens.delta_novelty || 0);
            const dFeas = Number(sens.delta_feasibility || 0);
            const fmtDelta = n => (n > 0 ? `+${n}` : `${n}`);
            const title = document.createElement("strong");
            title.textContent = "Evidence-Sensitivity Delta (Zero-LLM Counterfactual): ";
            const body = document.createElement("span");
            body.textContent =
                `Novelty ${sens.all_evidence.novelty_score} → ${sens.clean_only.novelty_score} (${fmtDelta(dNov)}) · ` +
                `Feasibility ${sens.all_evidence.feasibility_score} → ${sens.clean_only.feasibility_score} (${fmtDelta(dFeas)})`;
            sensCard.append(title, body);
            resultsEl.prepend(sensCard);
        }
    }
}

async function assessDiscoveredPaper(paperId, paperTitle, hasPdf, forceRefresh = false) {
    lastAssessmentAction = {
        type: "discovered",
        paperId,
        paperTitle,
        hasPdf: Boolean(hasPdf)
    };
    cancelActiveAssessment();
    const controller = new AbortController();
    activeAssessmentController = controller;
    const requestId = activeAssessmentRequestId;

    resetAssessmentModal(paperTitle, hasPdf ? "full_pdf" : "abstract_only");
    const progressId = generateAssessmentRequestId();
    startAssessmentProgressPolling(progressId, requestId);
    try {
        const params = new URLSearchParams();
        if (forceRefresh) params.set("force_refresh", "true");
        params.set("request_id", progressId);
        const data = await apiRequest(`${API}/papers/${encodeURIComponent(paperId)}/assess?${params.toString()}`, {
            method: "POST",
            headers: { "X-Assessment-Request-Id": progressId },
            signal: controller.signal
        });
        if (requestId !== activeAssessmentRequestId) return;
        renderAssessmentResult(data, paperTitle);
    } catch (error) {
        if (requestId !== activeAssessmentRequestId || error?.name === "AbortError") return;
        showAssessmentError(error.message);
    } finally {
        if (requestId !== activeAssessmentRequestId) return;
        stopAssessmentProgressPolling();
        activeAssessmentController = null;
    }
}

async function runUploadAssessment(title, idea, file, forceRefresh = false) {
    const formData = new FormData();
    if (title) formData.set("title", title);
    if (idea) formData.set("idea", idea);
    if (file) formData.set("file", file);
    if (forceRefresh) formData.set("force_refresh", "true");

    const displayTitle = title || (file ? file.name : idea.slice(0, 80));
    const modeHint = file ? "full_pdf" : "abstract_only";
    lastAssessmentAction = {
        type: "upload",
        title,
        idea,
        file,
        displayTitle,
        modeHint
    };

    const submitBtn = document.getElementById("assessUploadSubmit");
    cancelActiveAssessment();
    const controller = new AbortController();
    activeAssessmentController = controller;
    const requestId = activeAssessmentRequestId;

    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Assessing...';
    }
    resetAssessmentModal(displayTitle, modeHint);
    const progressId = generateAssessmentRequestId();
    formData.set("request_id", progressId);
    startAssessmentProgressPolling(progressId, requestId);

    try {
        const data = await apiRequest(`${API}/assess-upload?request_id=${encodeURIComponent(progressId)}`, {
            method: "POST",
            headers: { "X-Assessment-Request-Id": progressId },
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
        stopAssessmentProgressPolling();
        activeAssessmentController = null;
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<i class="bi bi-cpu"></i> Run Assessment';
        }
    }
}

const assessmentRerunBtn = document.getElementById("assessmentRerunBtn");
if (assessmentRerunBtn) {
    assessmentRerunBtn.addEventListener("click", () => {
        if (!lastAssessmentAction) return;
        if (lastAssessmentAction.type === "discovered") {
            assessDiscoveredPaper(
                lastAssessmentAction.paperId,
                lastAssessmentAction.paperTitle,
                lastAssessmentAction.hasPdf,
                true
            );
        } else if (lastAssessmentAction.type === "upload") {
            runUploadAssessment(
                lastAssessmentAction.title,
                lastAssessmentAction.idea,
                lastAssessmentAction.file,
                true
            );
        }
    });
}

const assessUploadForm = document.getElementById("assessUploadForm");
if (assessUploadForm) {
    assessUploadForm.addEventListener("submit", async function (event) {
        event.preventDefault();

        const titleInput = document.getElementById("assessTitle");
        const ideaInput = document.getElementById("assessIdea");
        const fileInput = document.getElementById("assessPdfFile");
        const inlineErr = document.getElementById("assessUploadError");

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

        await runUploadAssessment(title, idea, file, false);
    });
}


// ---------------- ASSESSMENT HISTORY MODAL ----------------

let assessmentHistoryModalInstance = null;
let activeHistoryController = null;

function getAssessmentHistoryModal() {
    const el = document.getElementById("assessmentHistoryModal");
    if (!el || typeof bootstrap === "undefined") return null;
    if (!assessmentHistoryModalInstance) {
        assessmentHistoryModalInstance = new bootstrap.Modal(el);
        el.addEventListener("hidden.bs.modal", () => {
            if (activeHistoryController) {
                activeHistoryController.abort();
                activeHistoryController = null;
            }
        });
    }
    return assessmentHistoryModalInstance;
}

function formatHistoryTimestamp(isoString) {
    if (!isoString) return "";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return String(isoString);
    return dt.toLocaleString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit"
    });
}

function formatHistoryModeBadge(mode) {
    const normalized = String(mode || "").toLowerCase();
    if (normalized === "full_pdf") return { label: "Full PDF", cls: "badge-pdf-ready" };
    if (normalized === "idea") return { label: "Idea", cls: "badge-open-access" };
    return { label: "Abstract", cls: "badge-abstract-only" };
}

async function loadAssessmentHistory() {
    const loadingEl = document.getElementById("assessmentHistoryLoading");
    const errorEl = document.getElementById("assessmentHistoryError");
    const emptyEl = document.getElementById("assessmentHistoryEmpty");
    const listEl = document.getElementById("assessmentHistoryList");
    const countEl = document.getElementById("assessmentHistoryCount");
    if (!listEl) return;

    if (activeHistoryController) {
        activeHistoryController.abort();
    }
    const controller = new AbortController();
    activeHistoryController = controller;

    listEl.replaceChildren();
    if (errorEl) {
        errorEl.textContent = "";
        errorEl.classList.add("d-none");
    }
    if (emptyEl) emptyEl.classList.add("d-none");
    if (countEl) countEl.classList.add("d-none");
    if (loadingEl) loadingEl.classList.remove("d-none");

    try {
        const data = await apiRequest(`${API}/assessments`, { signal: controller.signal });
        if (activeHistoryController !== controller) return;
        if (loadingEl) loadingEl.classList.add("d-none");

        const items = Array.isArray(data.assessments) ? data.assessments : [];
        if (countEl) {
            countEl.textContent = String(items.length);
            countEl.classList.remove("d-none");
        }

        if (!items.length) {
            if (emptyEl) emptyEl.classList.remove("d-none");
            return;
        }

        items.forEach(item => {
            if (!item || typeof item !== "object" || !item.report_id) return;

            const row = document.createElement("div");
            row.className = "history-item";
            row.setAttribute("role", "button");
            row.setAttribute("tabindex", "0");

            const main = document.createElement("div");
            main.className = "history-main";

            const titleEl = document.createElement("div");
            titleEl.className = "history-title";
            const rawTitle = String(item.title_or_idea || item.report_id).replace(/\s+/g, " ").trim();
            titleEl.textContent = rawTitle.length > 110 ? `${rawTitle.slice(0, 107).trimEnd()}...` : rawTitle;
            main.appendChild(titleEl);

            const metaRow = document.createElement("div");
            metaRow.className = "history-meta";

            const modeInfo = formatHistoryModeBadge(item.assessment_mode);
            const modeBadge = document.createElement("span");
            modeBadge.className = `paper-badge ${modeInfo.cls}`;
            modeBadge.textContent = modeInfo.label;
            metaRow.appendChild(modeBadge);

            const nScore = item.novelty_score !== null && item.novelty_score !== undefined ? `${item.novelty_score}/10` : "—";
            const fScore = item.feasibility_score !== null && item.feasibility_score !== undefined ? `${item.feasibility_score}/10` : "—";
            const scorePill = document.createElement("span");
            scorePill.className = "history-score-pill";
            scorePill.textContent = `N: ${nScore} · F: ${fScore}`;
            metaRow.appendChild(scorePill);

            if (item.provider) {
                const provBadge = document.createElement("span");
                provBadge.className = "history-provider-tag";
                provBadge.textContent = String(item.provider);
                metaRow.appendChild(provBadge);
            }

            const ts = formatHistoryTimestamp(item.created_at);
            if (ts) {
                const tsEl = document.createElement("span");
                tsEl.className = "history-time";
                tsEl.textContent = ts;
                metaRow.appendChild(tsEl);
            }

            main.appendChild(metaRow);

            const openBtn = document.createElement("button");
            openBtn.type = "button";
            openBtn.className = "btn btn-sm btn-outline-primary history-open-btn";
            openBtn.textContent = "Open";

            const handleOpen = () => {
                loadSavedAssessment(String(item.report_id), rawTitle, String(item.assessment_mode || "abstract_only"));
            };

            openBtn.addEventListener("click", event => {
                event.stopPropagation();
                handleOpen();
            });
            row.addEventListener("click", handleOpen);
            row.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    handleOpen();
                }
            });

            row.append(main, openBtn);
            listEl.appendChild(row);
        });
    } catch (error) {
        if (activeHistoryController !== controller || error?.name === "AbortError") return;
        if (loadingEl) loadingEl.classList.add("d-none");
        if (errorEl) {
            errorEl.textContent = error.message || "Unable to load assessment history.";
            errorEl.classList.remove("d-none");
        }
    } finally {
        if (activeHistoryController === controller) {
            activeHistoryController = null;
        }
    }
}

async function loadSavedAssessment(reportId, titleHint, modeHint) {
    const historyModal = getAssessmentHistoryModal();
    if (historyModal) historyModal.hide();

    // Clear lastAssessmentAction so "Re-run Fresh" does not try to re-upload an unheld File.
    lastAssessmentAction = null;
    cancelActiveAssessment();
    const controller = new AbortController();
    activeAssessmentController = controller;
    const requestId = activeAssessmentRequestId;

    resetAssessmentModal(titleHint || reportId, modeHint);
    const loadingText = document.getElementById("assessmentLoadingText");
    if (loadingText) loadingText.textContent = "Loading saved assessment report...";

    try {
        const data = await apiRequest(`${API}/assessments/${encodeURIComponent(reportId)}`, {
            method: "GET",
            signal: controller.signal
        });
        if (requestId !== activeAssessmentRequestId) return;
        if (data && typeof data === "object") {
            data.cached = true;
            if (!data.assessment_mode) {
                data.assessment_mode = data.paper_facts ? "full_pdf" : "abstract_only";
            }
        }
        renderAssessmentResult(data, titleHint || data.idea || reportId);
    } catch (error) {
        if (requestId !== activeAssessmentRequestId || error?.name === "AbortError") return;
        showAssessmentError(error.message || "Unable to load saved assessment.");
    } finally {
        if (requestId !== activeAssessmentRequestId) return;
        activeAssessmentController = null;
    }
}

const openHistoryBtn = document.getElementById("openAssessmentHistoryBtn");
if (openHistoryBtn) {
    openHistoryBtn.addEventListener("click", () => {
        const modal = getAssessmentHistoryModal();
        if (modal) modal.show();
        loadAssessmentHistory();
    });
}

const refreshHistoryBtn = document.getElementById("refreshAssessmentHistoryBtn");
if (refreshHistoryBtn) {
    refreshHistoryBtn.addEventListener("click", loadAssessmentHistory);
}


// ---------------- INTERACTIVE RELATION GRAPH (FULL-CANVAS HTML CARDS + SVG EDGES) ----------------

const SVG_NS = "http://www.w3.org/2000/svg";

const graphState = {
    data: null,
    title: "",
    activeView: "report",
    expandedBranches: new Set(),
    expandedDetails: new Set(),
    hoveredNodeId: null,
    fullscreen: false,
    panX: 36,
    panY: 36,
    scale: 1,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    origPanX: 0,
    origPanY: 0,
    model: null,
    lastPositions: new Map(),
    lastEdges: [],
    eventsBound: false
};

function _svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => {
        el.setAttribute(k, String(v));
    });
    return el;
}

function _truncateLabel(text, maxLen = 40) {
    const cleaned = String(text || "").replace(/\s+/g, " ").trim();
    if (cleaned.length <= maxLen) return cleaned;
    return `${cleaned.slice(0, Math.max(0, maxLen - 1)).trimEnd()}…`;
}

function _relationColor(relation) {
    const r = String(relation || "").toLowerCase();
    if (r === "novel") return { stroke: "#198754", fill: "#EAF7F0", text: "#146C43" };
    if (r === "supported") return { stroke: "#4569F5", fill: "#EEF3FF", text: "#1D4ED8" };
    if (r === "overlaps" || r === "contradicts") return { stroke: "#DC3545", fill: "#FDF0F2", text: "#B02A37" };
    return { stroke: "#D97706", fill: "#FFF8EB", text: "#9A5B00" };
}

function _factorColor(factorName, rating) {
    const r = String(rating || "").toLowerCase();
    const isRisk = String(factorName || "").toLowerCase() === "technical_risk";
    const good = isRisk ? r === "low" : r === "high";
    const bad = isRisk ? r === "high" : r === "low";
    if (good) return { stroke: "#198754", fill: "#EAF7F0", text: "#146C43" };
    if (bad) return { stroke: "#DC3545", fill: "#FDF0F2", text: "#B02A37" };
    return { stroke: "#D97706", fill: "#FFF8EB", text: "#9A5B00" };
}

function _severityColor(severity) {
    const s = String(severity || "").toLowerCase();
    if (s === "high") return { stroke: "#DC3545", fill: "#FDF0F2", text: "#B02A37" };
    if (s === "medium") return { stroke: "#D97706", fill: "#FFF8EB", text: "#9A5B00" };
    return { stroke: "#4569F5", fill: "#EEF3FF", text: "#1D4ED8" };
}

function _prefersReducedMotion() {
    return typeof window !== "undefined"
        && window.matchMedia
        && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function buildGraphModel(data, titleHint) {
    const novelty = data.novelty_assessment || data.novelty || {};
    const feasibility = data.feasibility_assessment || data.feasibility || {};
    const gapsBlock = data.gaps || {};
    const gapItems = Array.isArray(gapsBlock.gaps) ? gapsBlock.gaps : [];
    const factors = Array.isArray(feasibility.factors) ? feasibility.factors : [];

    const inputClaims = Array.isArray(data.input_claims) ? data.input_claims : [];
    const claimLinks = Array.isArray(data.claim_evidence_links) ? data.claim_evidence_links : [];
    const evidenceFacts = Array.isArray(data.evidence_facts) ? data.evidence_facts : [];

    const claimsById = new Map();
    inputClaims.forEach(c => {
        if (c && c.claim_id) claimsById.set(String(c.claim_id).trim(), c);
    });
    const linksByClaim = new Map();
    claimLinks.forEach(l => {
        if (l && l.claim_id) linksByClaim.set(String(l.claim_id).trim(), l);
    });
    const retrievedByPaperId = buildRetrievedMetaMap(data.retrieved_evidence);
    const factsById = new Map();
    evidenceFacts.forEach(f => {
        if (f && f.evidence_id) factsById.set(String(f.evidence_id).trim(), enrichEvidenceFact(f, retrievedByPaperId));
    });

    const orderedClaimIds = inputClaims.length
        ? inputClaims.map(c => String(c.claim_id || "").trim()).filter(Boolean)
        : claimLinks.map(l => String(l.claim_id || "").trim()).filter(Boolean);

    const nScore = novelty.novelty_score !== undefined && novelty.novelty_score !== null ? `${novelty.novelty_score}/10` : "—";
    const fScore = feasibility.feasibility_score !== undefined && feasibility.feasibility_score !== null ? `${feasibility.feasibility_score}/10` : "—";
    const modeLabel = data.assessment_mode === "full_pdf" ? "Full PDF" : "Abstract Only";

    const nodes = new Map();
    const childrenById = new Map();
    const parentById = new Map();

    const addNode = node => {
        nodes.set(node.id, node);
        childrenById.set(node.id, []);
    };
    const addChild = (parentId, childId, edgeLabel = "", edgeColor = "#7C74A8") => {
        if (!childrenById.has(parentId)) childrenById.set(parentId, []);
        childrenById.get(parentId).push({ id: childId, label: edgeLabel, color: edgeColor });
        parentById.set(childId, parentId);
    };

    addNode({
        id: "root",
        kind: "root",
        width: 264,
        style: { stroke: "#49318F", fill: "#241B45", text: "#FFFFFF", sub: "#C7D2FE" },
        payload: {
            badge: modeLabel,
            title: String(titleHint || data.idea || "Assessment"),
            sublabel: `N: ${nScore} · F: ${fScore}`,
            body: novelty.core_verdict || "",
            summary: data.traceability_summary || ""
        }
    });

    // Level 1 groups
    addNode({
        id: "grp:claims",
        kind: "group",
        width: 224,
        style: { stroke: "#49318F", fill: "#EFEDFF", text: "#241B45", sub: "#5C587A" },
        payload: {
            badge: "Claims",
            title: "Claims (U#)",
            sublabel: `${orderedClaimIds.length} auditable claim${orderedClaimIds.length === 1 ? "" : "s"}`
        }
    });
    addChild("root", "grp:claims", "", "#6D5CAE");

    addNode({
        id: "grp:feasibility",
        kind: "group",
        width: 224,
        style: { stroke: "#4569F5", fill: "#EEF3FF", text: "#1E293B", sub: "#475569" },
        payload: {
            badge: "Feasibility",
            title: `Feasibility (${factors.length} Axes)`,
            sublabel: `${fScore} · ${formatAssessmentLabel(feasibility.overall_feasibility || "—")}`
        }
    });
    addChild("root", "grp:feasibility", "", "#4569F5");

    addNode({
        id: "grp:gaps",
        kind: "group",
        width: 224,
        style: { stroke: "#D97706", fill: "#FFF8EB", text: "#78350F", sub: "#9A5B00" },
        payload: {
            badge: "Gaps",
            title: "Research Gaps",
            sublabel: `${gapItems.length} grounded gap${gapItems.length === 1 ? "" : "s"}`
        }
    });
    addChild("root", "grp:gaps", "", "#D97706");

    // Level 2: Claims (U#) -> Level 3: Linked Evidence (P#)
    orderedClaimIds.forEach(cid => {
        const claim = claimsById.get(cid) || {};
        const link = linksByClaim.get(cid) || {};
        const rel = String(link.relation || "unverified").toLowerCase();
        const col = _relationColor(rel);
        const allSpans = Array.isArray(link.supporting_spans) ? link.supporting_spans : [];
        const uSpans = allSpans.filter(
            sp => sp && typeof sp === "object" && (sp.source === "uploaded_pdf" || String(sp.ref_id || "").trim() === cid)
        );
        const cat = claim.category ? formatAssessmentLabel(claim.category) : "Claim";
        const claimText = String(claim.text || "Claim text unavailable.");

        const nodeId = `claim:${cid}`;
        addNode({
            id: nodeId,
            kind: "claim",
            width: 300,
            style: { stroke: col.stroke, fill: col.fill, text: "#242044", sub: col.text },
            payload: {
                badge: cid,
                category: cat,
                section: cleanSectionLabel(claim.section),
                page: claim.page,
                title: claimText,
                relation: rel,
                score_impact: link.score_impact || "neutral",
                rationale: link.rationale || "",
                spans: uSpans
            }
        });
        addChild("grp:claims", nodeId, "", col.stroke);

        const eids = Array.isArray(link.evidence_ids) ? link.evidence_ids : [];
        eids.forEach(rawEid => {
            const eid = String(rawEid || "").trim();
            if (!eid) return;
            const fact = factsById.get(eid) || {};
            const pSpans = allSpans.filter(
                sp => sp && typeof sp === "object" && sp.source === "evidence_paper" && String(sp.ref_id || "").trim() === eid
            );
            const evSource = String(fact.source || "");
            const evSec = cleanSectionLabel(fact.section, evSource);
            const titleStr = fact.title || fact.paper_id || eid;

            const pNodeId = `ev:${cid}:${eid}`;
            addNode({
                id: pNodeId,
                kind: "evidence",
                width: 320,
                style: { stroke: col.stroke, fill: "#FFFFFF", text: "#242044", sub: "#6B6688" },
                payload: {
                    badge: eid,
                    title: String(titleStr),
                    paper_id: fact.paper_id || "",
                    year: fact.year,
                    source: evSource,
                    section: evSec,
                    page: fact.page,
                    doi: fact.doi || "",
                    url: fact.url || "",
                    body: fact.fact || "",
                    relation: rel,
                    score_impact: link.score_impact || "neutral",
                    rationale: link.rationale || "",
                    spans: pSpans
                }
            });
            addChild(nodeId, pNodeId, rel, col.stroke);
        });
    });

    // Level 2: Feasibility factors
    factors.forEach((factor, idx) => {
        if (!factor || typeof factor !== "object") return;
        const fname = String(factor.factor || `factor_${idx + 1}`);
        const rating = String(factor.rating || "medium");
        const col = _factorColor(fname, rating);
        const fNodeId = `fea:${idx}`;
        addNode({
            id: fNodeId,
            kind: "factor",
            width: 310,
            style: { stroke: col.stroke, fill: col.fill, text: "#242044", sub: col.text },
            payload: {
                badge: formatAssessmentLabel(rating),
                title: formatAssessmentLabel(fname),
                rating: formatAssessmentLabel(rating),
                isRisk: fname === "technical_risk",
                body: factor.reasoning || "",
                mitigation: factor.mitigation || "",
                spans: Array.isArray(factor.supporting_spans) ? factor.supporting_spans : []
            }
        });
        addChild("grp:feasibility", fNodeId, rating, col.stroke);
    });

    // Level 2: Research gaps
    gapItems.forEach((gap, idx) => {
        if (!gap || typeof gap !== "object") return;
        const sev = String(gap.severity || "medium");
        const col = _severityColor(sev);
        const gNodeId = `gap:${idx}`;
        const gTitle = String(gap.title || formatAssessmentLabel(gap.gap_type || "Research Gap"));
        addNode({
            id: gNodeId,
            kind: "gap",
            width: 300,
            style: { stroke: col.stroke, fill: col.fill, text: "#242044", sub: col.text },
            payload: {
                badge: formatAssessmentLabel(gap.gap_type || "Gap"),
                severity: formatAssessmentLabel(sev),
                title: gTitle,
                body: gap.description || "",
                secondary: gap.suggested_direction ? `Direction: ${gap.suggested_direction}` : ""
            }
        });
        addChild("grp:gaps", gNodeId, sev, col.stroke);
    });

    return { nodes, childrenById, parentById };
}

function _buildGraphCardContent(node, isBranchExpanded, isDetailExpanded, childCount) {
    const p = node.payload || {};
    const card = document.createElement("div");
    card.className = `graph-card graph-kind-${node.kind}${isDetailExpanded ? " is-expanded" : ""}`;
    card.dataset.nodeId = node.id;
    card.style.width = `${node.width}px`;
    card.style.borderColor = node.style.stroke;
    card.style.background = node.style.fill;
    card.style.color = node.style.text;
    if (node.kind === "root") {
        card.classList.add("is-root");
    }

    const head = document.createElement("div");
    head.className = "graph-card-head";

    const badgesWrap = document.createElement("div");
    badgesWrap.className = "graph-card-badges";

    if (p.badge) {
        const b = document.createElement("span");
        b.className = node.kind === "root" ? "graph-pill graph-pill-root" : "graph-pill";
        if (node.kind !== "root") {
            b.style.background = node.style.stroke;
            b.style.color = "#FFFFFF";
        }
        b.textContent = String(p.badge);
        badgesWrap.appendChild(b);
    }

    if (p.category) {
        const c = document.createElement("span");
        c.className = "graph-sub-pill";
        c.textContent = String(p.category);
        badgesWrap.appendChild(c);
    }

    if (node.kind === "claim" && p.relation) {
        const rc = _relationColor(p.relation);
        const rb = document.createElement("span");
        rb.className = "graph-sub-pill";
        rb.style.color = rc.text;
        rb.style.borderColor = rc.stroke;
        rb.textContent = formatAssessmentLabel(p.relation);
        badgesWrap.appendChild(rb);
    }

    if (node.kind === "factor" && p.isRisk) {
        const rk = document.createElement("span");
        rk.className = "graph-sub-pill";
        rk.textContent = "low risk = good";
        badgesWrap.appendChild(rk);
    }

    if (node.kind === "gap" && p.severity) {
        const sv = document.createElement("span");
        sv.className = "graph-sub-pill";
        sv.textContent = String(p.severity);
        badgesWrap.appendChild(sv);
    }

    head.appendChild(badgesWrap);

    if (node.kind !== "root" && (childCount > 0 || node.kind === "evidence" || node.kind === "factor" || node.kind === "gap")) {
        const toggle = document.createElement("span");
        toggle.className = "graph-toggle-chip";
        toggle.style.borderColor = node.style.stroke;
        toggle.style.color = isBranchExpanded || isDetailExpanded ? "#FFFFFF" : node.style.stroke;
        toggle.style.background = isBranchExpanded || isDetailExpanded ? node.style.stroke : "#FFFFFF";
        toggle.textContent = childCount > 0
            ? (isBranchExpanded ? "−" : `+${childCount}`)
            : (isDetailExpanded ? "−" : "+");
        head.appendChild(toggle);
    }

    card.appendChild(head);

    const titleEl = document.createElement("div");
    titleEl.className = "graph-card-title";
    titleEl.textContent = (isDetailExpanded || node.kind === "root" || node.kind === "group")
        ? _truncateLabel(p.title, node.kind === "root" ? 68 : 220)
        : _truncateLabel(p.title, node.kind === "evidence" ? 64 : 60);
    card.appendChild(titleEl);

    if (p.sublabel) {
        const sub = document.createElement("div");
        sub.className = "graph-card-sub";
        sub.style.color = node.style.sub || "#6B6688";
        sub.textContent = String(p.sublabel);
        card.appendChild(sub);
    }

    // Always show metadata + verified quote directly inside P# evidence cards
    if (node.kind === "evidence") {
        const metaParts = [];
        if (p.year !== undefined && p.year !== null && p.year !== "") metaParts.push(String(p.year));
        if (p.source) {
            metaParts.push(p.source === "openalex" ? "OpenAlex" : p.source === "chromadb" ? "ChromaDB" : String(p.source));
        }
        const secLabel = cleanSectionLabel(p.section, p.source);
        if (secLabel) metaParts.push(secLabel);
        const pageLabel = cleanPageLabel(p.page);
        if (pageLabel) metaParts.push(pageLabel);
        if (metaParts.length) {
            const meta = document.createElement("div");
            meta.className = "graph-card-sub";
            meta.textContent = metaParts.join(" · ");
            card.appendChild(meta);
        }
        const doiLink = buildDoiLinkEl(p.doi, "graph-doi-link");
        if (doiLink) {
            card.appendChild(doiLink);
        } else {
            const fallbackLink = buildSourceLinkEl(p.url, p.paper_id, p.source, "graph-doi-link");
            if (fallbackLink) card.appendChild(fallbackLink);
        }
        const pSpansEl = buildSupportingSpansEl(p.spans, {
            inline: true,
            hideRef: true,
            source: p.source || ""
        });
        if (pSpansEl) {
            card.appendChild(pSpansEl);
        } else if (isDetailExpanded && p.body) {
            const body = document.createElement("div");
            body.className = "graph-card-body";
            body.textContent = _truncateLabel(p.body, 280);
            card.appendChild(body);
        }
    }

    // Expanded details inline inside the node card (no separate side panel)
    if (isDetailExpanded) {
        if (node.kind === "claim") {
            const uSpansEl = buildSupportingSpansEl(p.spans, { inline: true, hideRef: true });
            if (uSpansEl) card.appendChild(uSpansEl);
            if (p.rationale) {
                const rat = document.createElement("div");
                rat.className = "graph-card-body";
                const lbl = document.createElement("strong");
                lbl.textContent = "Rationale: ";
                rat.append(lbl, document.createTextNode(String(p.rationale)));
                card.appendChild(rat);
            }
        } else if (node.kind === "evidence") {
            if (p.rationale) {
                const rat = document.createElement("div");
                rat.className = "graph-card-body";
                const lbl = document.createElement("strong");
                lbl.textContent = "Rationale: ";
                rat.append(lbl, document.createTextNode(String(p.rationale)));
                card.appendChild(rat);
            }
        } else if (node.kind === "factor") {
            if (p.body) {
                const body = document.createElement("div");
                body.className = "graph-card-body";
                body.textContent = String(p.body);
                card.appendChild(body);
            }
            if (p.mitigation) {
                const mit = document.createElement("div");
                mit.className = "graph-card-body";
                const lbl = document.createElement("strong");
                lbl.textContent = "Mitigation: ";
                mit.append(lbl, document.createTextNode(String(p.mitigation)));
                card.appendChild(mit);
            }
            const fSpansEl = buildSupportingSpansEl(p.spans, { inline: true, hideRef: false });
            if (fSpansEl) {
                card.appendChild(fSpansEl);
            } else {
                const emptySpan = document.createElement("div");
                emptySpan.className = "graph-card-body graph-card-muted";
                emptySpan.textContent = "No direct quote span attached";
                card.appendChild(emptySpan);
            }
        } else if (node.kind === "gap") {
            if (p.body) {
                const body = document.createElement("div");
                body.className = "graph-card-body";
                body.textContent = String(p.body);
                card.appendChild(body);
            }
            if (p.secondary) {
                const sec = document.createElement("div");
                sec.className = "graph-card-body graph-card-muted";
                sec.textContent = String(p.secondary);
                card.appendChild(sec);
            }
        } else if (node.kind === "root" && p.body) {
            const body = document.createElement("div");
            body.className = "graph-card-body graph-card-root-body";
            body.textContent = _truncateLabel(p.body, 220);
            card.appendChild(body);
        }
    }

    return card;
}

function layoutVisibleGraph(model, heightMap = new Map()) {
    const colGap = 82;
    const colWidths = [264, 224, 310, 320];
    const colX = [
        0,
        colWidths[0] + colGap,
        colWidths[0] + colGap + colWidths[1] + colGap,
        colWidths[0] + colGap + colWidths[1] + colGap + colWidths[2] + colGap
    ];
    const vGap = 20;
    const positions = new Map();
    const visibleEdges = [];

    function nodeHeight(node) {
        return heightMap.get(node.id) || (node.kind === "root" ? 84 : node.kind === "group" ? 68 : 88);
    }

    function placeSubtree(nodeId, depth, yStart) {
        const node = model.nodes.get(nodeId);
        if (!node) return { height: 0 };
        const nh = nodeHeight(node);
        const kids = model.childrenById.get(nodeId) || [];
        const isExpanded = nodeId === "root" || graphState.expandedBranches.has(nodeId);

        if (!isExpanded || !kids.length) {
            positions.set(nodeId, { x: colX[Math.min(depth, colX.length - 1)], y: yStart, h: nh });
            return { height: nh };
        }

        let cursorY = yStart;
        const childCenters = [];
        kids.forEach((edge, idx) => {
            if (idx > 0) cursorY += vGap;
            const res = placeSubtree(edge.id, depth + 1, cursorY);
            const cPos = positions.get(edge.id);
            if (cPos) {
                childCenters.push(cPos.y + cPos.h / 2);
                visibleEdges.push({ from: nodeId, to: edge.id, label: edge.label, color: edge.color });
            }
            cursorY += res.height;
        });

        const childrenSpan = cursorY - yStart;
        const centerY = childCenters.length
            ? (childCenters[0] + childCenters[childCenters.length - 1]) / 2
            : yStart + nh / 2;
        const nodeY = Math.max(yStart, centerY - nh / 2);
        const blockHeight = Math.max(childrenSpan, nh);
        positions.set(nodeId, {
            x: colX[Math.min(depth, colX.length - 1)],
            y: nodeY,
            h: nh
        });
        return { height: blockHeight };
    }

    placeSubtree("root", 0, 0);
    return { positions, visibleEdges };
}

function _collectVisibleIds(model) {
    const ids = [];
    function walk(nodeId) {
        const node = model.nodes.get(nodeId);
        if (!node) return;
        ids.push(nodeId);
        const isExpanded = nodeId === "root" || graphState.expandedBranches.has(nodeId);
        if (!isExpanded) return;
        const kids = model.childrenById.get(nodeId) || [];
        kids.forEach(edge => walk(edge.id));
    }
    walk("root");
    return ids;
}

function _collectBranchSet(nodeId, model) {
    const set = new Set();
    if (!nodeId || !model) return set;
    set.add(nodeId);
    let cur = nodeId;
    while (model.parentById.has(cur)) {
        cur = model.parentById.get(cur);
        set.add(cur);
    }
    function walkDown(id) {
        const kids = model.childrenById.get(id) || [];
        kids.forEach(k => {
            set.add(k.id);
            walkDown(k.id);
        });
    }
    walkDown(nodeId);
    return set;
}

function _applyBranchHighlight() {
    const svg = document.getElementById("assessmentRelationSvg");
    const layer = document.getElementById("graphNodesLayer");
    if (!svg || !layer || !graphState.model) return;
    const hovered = graphState.hoveredNodeId;
    const branch = hovered ? _collectBranchSet(hovered, graphState.model) : null;

    svg.querySelectorAll(".graph-edge-path").forEach(path => {
        const active = branch && branch.has(path.dataset.from) && branch.has(path.dataset.to);
        path.classList.toggle("is-highlighted", Boolean(active));
        path.classList.toggle("is-dimmed", Boolean(branch && !active));
    });
    svg.querySelectorAll(".graph-edge-pill-group").forEach(grp => {
        const active = branch && branch.has(grp.dataset.from) && branch.has(grp.dataset.to);
        grp.classList.toggle("is-highlighted", Boolean(active));
        grp.classList.toggle("is-dimmed", Boolean(branch && !active));
    });
    layer.querySelectorAll(".graph-card").forEach(card => {
        const active = branch && branch.has(card.dataset.nodeId);
        card.classList.toggle("is-branch-dim", Boolean(branch && !active));
    });
}

function _applyWorldTransform(animate = true) {
    const world = document.getElementById("graphWorld");
    if (!world) return;
    const useAnim = animate && !_prefersReducedMotion() && !graphState.dragging;
    world.classList.toggle("is-animating", useAnim);
    world.style.transform = `translate(${graphState.panX}px, ${graphState.panY}px) scale(${graphState.scale})`;
}

function renderRelationGraph(options = {}) {
    const svg = document.getElementById("assessmentRelationSvg");
    const layer = document.getElementById("graphNodesLayer");
    if (!svg || !layer || !graphState.model) return;

    const visibleIds = _collectVisibleIds(graphState.model);
    const visibleSet = new Set(visibleIds);

    const existingCards = new Map();
    layer.querySelectorAll(".graph-card").forEach(el => {
        existingCards.set(el.dataset.nodeId, el);
    });
    existingCards.forEach((el, id) => {
        if (!visibleSet.has(id)) el.remove();
    });

    const cardEls = new Map();
    visibleIds.forEach(nodeId => {
        const node = graphState.model.nodes.get(nodeId);
        if (!node) return;
        const kids = graphState.model.childrenById.get(nodeId) || [];
        const isBranchExpanded = graphState.expandedBranches.has(nodeId);
        const isDetailExpanded = graphState.expandedDetails.has(nodeId);

        const freshCard = _buildGraphCardContent(node, isBranchExpanded, isDetailExpanded, kids.length);
        const prevCard = existingCards.get(nodeId);

        if (prevCard) {
            freshCard.style.transform = prevCard.style.transform;
            prevCard.replaceWith(freshCard);
        } else {
            freshCard.classList.add("is-entering");
            layer.appendChild(freshCard);
        }

        freshCard.addEventListener("click", event => {
            event.stopPropagation();
            let focusOptions;
            if (nodeId === "root") {
                if (graphState.expandedDetails.has("root")) graphState.expandedDetails.delete("root");
                else graphState.expandedDetails.add("root");
                focusOptions = { focusNodeIds: [nodeId], keepZoomIfFits: true };
            } else if (kids.length > 0) {
                const opening = !graphState.expandedBranches.has(nodeId);
                if (opening) {
                    graphState.expandedBranches.add(nodeId);
                    if (node.kind === "claim") graphState.expandedDetails.add(nodeId);
                    focusOptions = { focusNodeIds: [nodeId, ...kids.map(k => k.id)] };
                } else {
                    graphState.expandedBranches.delete(nodeId);
                    if (node.kind === "claim") graphState.expandedDetails.delete(nodeId);
                    focusOptions = { collapseCenterId: nodeId };
                }
            } else {
                if (graphState.expandedDetails.has(nodeId)) graphState.expandedDetails.delete(nodeId);
                else graphState.expandedDetails.add(nodeId);
                focusOptions = { focusNodeIds: [nodeId], keepZoomIfFits: true };
            }
            renderRelationGraph(focusOptions);
        });

        freshCard.addEventListener("mouseenter", () => {
            graphState.hoveredNodeId = nodeId;
            _applyBranchHighlight();
        });
        freshCard.addEventListener("mouseleave", () => {
            if (graphState.hoveredNodeId === nodeId) {
                graphState.hoveredNodeId = null;
                _applyBranchHighlight();
            }
        });

        cardEls.set(nodeId, freshCard);
    });

    const heightMap = new Map();
    cardEls.forEach((el, id) => {
        heightMap.set(id, Math.max(56, el.offsetHeight || 72));
    });

    const { positions, visibleEdges } = layoutVisibleGraph(graphState.model, heightMap);

    let maxX = 1200;
    let maxY = 600;
    positions.forEach((pos, id) => {
        const node = graphState.model.nodes.get(id);
        if (!node) return;
        maxX = Math.max(maxX, pos.x + node.width + 120);
        maxY = Math.max(maxY, pos.y + pos.h + 120);
    });
    svg.setAttribute("width", String(maxX));
    svg.setAttribute("height", String(maxY));
    svg.setAttribute("viewBox", `0 0 ${maxX} ${maxY}`);

    const prevEdgeKeys = new Set(graphState.lastEdges.map(e => `${e.from}->${e.to}`));
    positions.forEach((pos, id) => {
        const el = cardEls.get(id);
        if (!el) return;
        const applyPos = () => {
            el.style.transform = `translate(${pos.x}px, ${pos.y}px)`;
            el.classList.remove("is-entering");
        };
        if (el.classList.contains("is-entering") && !_prefersReducedMotion()) {
            const parentId = graphState.model.parentById.get(id);
            const startPos = (parentId && positions.get(parentId)) || pos;
            el.style.transform = `translate(${startPos.x + 20}px, ${startPos.y}px)`;
            requestAnimationFrame(applyPos);
        } else {
            applyPos();
        }
    });

    svg.replaceChildren();
    visibleEdges.forEach(edge => {
        const fromNode = graphState.model.nodes.get(edge.from);
        const p1 = positions.get(edge.from);
        const p2 = positions.get(edge.to);
        if (!fromNode || !p1 || !p2) return;

        const x1 = p1.x + fromNode.width;
        const y1 = p1.y + p1.h / 2;
        const x2 = p2.x;
        const y2 = p2.y + p2.h / 2;
        const dx = Math.max(40, (x2 - x1) * 0.5);

        const isNew = !prevEdgeKeys.has(`${edge.from}->${edge.to}`);
        const path = _svgEl("path", {
            d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
            class: `graph-edge-path${isNew ? " is-drawing" : ""}`,
            stroke: edge.color || "#8E86B8",
            "data-from": edge.from,
            "data-to": edge.to
        });
        svg.appendChild(path);

        if (isNew && !_prefersReducedMotion() && typeof path.getTotalLength === "function") {
            try {
                const len = Math.max(1, path.getTotalLength());
                path.style.strokeDasharray = `${len}`;
                path.style.strokeDashoffset = `${len}`;
                requestAnimationFrame(() => {
                    path.style.strokeDashoffset = "0";
                });
            } catch {
                // Safe fallback if element isn't measured yet
            }
        }

        if (edge.label) {
            const mx = (x1 + x2) / 2;
            const my = (y1 + y2) / 2;
            const textStr = formatAssessmentLabel(edge.label);
            const pillW = Math.max(58, textStr.length * 6.4 + 14);
            const grp = _svgEl("g", {
                class: `graph-edge-pill-group${isNew ? " is-fading-in" : ""}`,
                "data-from": edge.from,
                "data-to": edge.to
            });
            grp.appendChild(
                _svgEl("rect", {
                    x: mx - pillW / 2,
                    y: my - 9.5,
                    width: pillW,
                    height: 19,
                    rx: 9.5,
                    fill: "#FFFFFF",
                    stroke: edge.color || "#8E86B8",
                    "stroke-width": 1.2
                })
            );
            const lbl = _svgEl("text", {
                x: mx,
                y: my + 3.5,
                "text-anchor": "middle",
                "font-size": 9.5,
                "font-weight": 700,
                fill: edge.color || "#35216F"
            });
            lbl.textContent = textStr;
            grp.appendChild(lbl);
            svg.appendChild(grp);
        }
    });

    graphState.lastPositions = positions;
    graphState.lastEdges = visibleEdges;
    _applyBranchHighlight();

    if (options.autoFit) {
        fitGraphToCanvas(true);
    } else if (Array.isArray(options.focusNodeIds) && options.focusNodeIds.length) {
        focusNodesInCanvas(options.focusNodeIds, {
            keepZoomIfFits: Boolean(options.keepZoomIfFits),
            animate: true
        });
    } else if (options.collapseCenterId) {
        focusNodesInCanvas([options.collapseCenterId], {
            keepZoomIfFits: true,
            animate: true
        });
    } else {
        _applyWorldTransform(false);
    }
}

function focusNodesInCanvas(nodeIds, options = {}) {
    const wrap = document.getElementById("graphCanvasWrap");
    if (!wrap || !graphState.model || !graphState.lastPositions) return;

    const ids = Array.isArray(nodeIds) ? nodeIds : [nodeIds];
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    ids.forEach(id => {
        const pos = graphState.lastPositions.get(id);
        const node = graphState.model.nodes.get(id);
        if (!pos || !node) return;
        minX = Math.min(minX, pos.x);
        minY = Math.min(minY, pos.y);
        maxX = Math.max(maxX, pos.x + node.width);
        maxY = Math.max(maxY, pos.y + pos.h);
    });
    if (!Number.isFinite(minX)) return;

    const rect = wrap.getBoundingClientRect();
    const cw = rect.width || 960;
    const ch = rect.height || 620;
    const pad = 60;
    const bw = Math.max(1, maxX - minX);
    const bh = Math.max(1, maxY - minY);
    const maxZoom = 1.15;
    const minZoom = 0.42;

    if (options.keepZoomIfFits) {
        const sx1 = minX * graphState.scale + graphState.panX;
        const sy1 = minY * graphState.scale + graphState.panY;
        const sx2 = maxX * graphState.scale + graphState.panX;
        const sy2 = maxY * graphState.scale + graphState.panY;
        const fitsComfortably = sx1 >= pad && sy1 >= pad && sx2 <= cw - pad && sy2 <= ch - pad;
        if (fitsComfortably) {
            _applyWorldTransform(false);
            return;
        }
        const fitScale = Math.min((cw - pad * 2) / bw, (ch - pad * 2) / bh);
        const targetScale = Math.min(maxZoom, Math.max(minZoom, Math.min(graphState.scale, fitScale)));
        graphState.scale = targetScale;
        graphState.panX = (cw - bw * targetScale) / 2 - minX * targetScale;
        graphState.panY = (ch - bh * targetScale) / 2 - minY * targetScale;
        _applyWorldTransform(options.animate !== false);
        return;
    }

    const scale = Math.min(maxZoom, Math.max(minZoom, Math.min((cw - pad * 2) / bw, (ch - pad * 2) / bh)));
    graphState.scale = scale;
    graphState.panX = (cw - bw * scale) / 2 - minX * scale;
    graphState.panY = (ch - bh * scale) / 2 - minY * scale;
    _applyWorldTransform(options.animate !== false);
}

function fitGraphToCanvas(animate = true) {
    const wrap = document.getElementById("graphCanvasWrap");
    if (!wrap || !graphState.model) return;
    if (!graphState.lastPositions || !graphState.lastPositions.size) {
        renderRelationGraph({ autoFit: false });
    }
    const positions = graphState.lastPositions;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    positions.forEach((pos, id) => {
        const node = graphState.model.nodes.get(id);
        if (!node) return;
        minX = Math.min(minX, pos.x);
        minY = Math.min(minY, pos.y);
        maxX = Math.max(maxX, pos.x + node.width);
        maxY = Math.max(maxY, pos.y + pos.h);
    });
    if (!Number.isFinite(minX)) return;

    const rect = wrap.getBoundingClientRect();
    const cw = rect.width || 960;
    const ch = rect.height || 620;
    const pad = 42;
    const bw = Math.max(1, maxX - minX);
    const bh = Math.max(1, maxY - minY);
    const scale = Math.min(1.08, Math.max(0.38, Math.min((cw - pad * 2) / bw, (ch - pad * 2) / bh)));

    graphState.scale = scale;
    graphState.panX = (cw - bw * scale) / 2 - minX * scale;
    graphState.panY = (ch - bh * scale) / 2 - minY * scale;
    _applyWorldTransform(animate);
}

function setGraphFullscreen(enabled) {
    const graphView = document.getElementById("assessmentGraphView");
    const btn = document.getElementById("graphFullscreenBtn");
    graphState.fullscreen = Boolean(enabled);
    if (graphView) graphView.classList.toggle("graph-is-fullscreen", graphState.fullscreen);
    if (btn) {
        btn.setAttribute("aria-pressed", String(graphState.fullscreen));
        btn.innerHTML = graphState.fullscreen
            ? '<i class="bi bi-fullscreen-exit"></i> Exit Fullscreen'
            : '<i class="bi bi-fullscreen"></i> Fullscreen';
    }
    if (graphState.activeView === "graph" && graphState.model) {
        requestAnimationFrame(() => fitGraphToCanvas(true));
    }
}

function switchAssessmentView(view) {
    graphState.activeView =
        view === "graph" ? "graph" :
        view === "refs" ? "refs" :
        view === "plan" ? "plan" : "report";
    const reportView = document.getElementById("assessmentReportView");
    const graphView = document.getElementById("assessmentGraphView");
    const refsView = document.getElementById("assessmentRefsView");
    const planView = document.getElementById("assessmentPlanView");
    const reportBtn = document.getElementById("assessViewReportBtn");
    const graphBtn = document.getElementById("assessViewGraphBtn");
    const refsBtn = document.getElementById("assessViewRefsBtn");
    const planBtn = document.getElementById("assessViewPlanBtn");

    const isReport = graphState.activeView === "report";
    const isGraph = graphState.activeView === "graph";
    const isRefs = graphState.activeView === "refs";
    const isPlan = graphState.activeView === "plan";

    if (!isGraph && graphState.fullscreen) setGraphFullscreen(false);
    if (reportView) reportView.classList.toggle("d-none", !isReport);
    if (graphView) graphView.classList.toggle("d-none", !isGraph);
    if (refsView) refsView.classList.toggle("d-none", !isRefs);
    if (planView) planView.classList.toggle("d-none", !isPlan);

    if (reportBtn) {
        reportBtn.classList.toggle("active", isReport);
        reportBtn.setAttribute("aria-selected", String(isReport));
    }
    if (graphBtn) {
        graphBtn.classList.toggle("active", isGraph);
        graphBtn.setAttribute("aria-selected", String(isGraph));
    }
    if (refsBtn) {
        refsBtn.classList.toggle("active", isRefs);
        refsBtn.setAttribute("aria-selected", String(isRefs));
    }
    if (planBtn) {
        planBtn.classList.toggle("active", isPlan);
        planBtn.setAttribute("aria-selected", String(isPlan));
    }

    if (isGraph && graphState.model) {
        requestAnimationFrame(() => renderRelationGraph({ autoFit: true }));
    }
}

async function runReferenceIntegrityAudit() {
    const fileInput = document.getElementById("refAuditFileInput");
    const excludeBox = document.getElementById("refAuditExcludeUnverified");
    const runBtn = document.getElementById("refAuditRunBtn");
    const loadingEl = document.getElementById("refAuditLoading");
    const errorEl = document.getElementById("refAuditError");
    const resultsEl = document.getElementById("refAuditResults");
    if (!resultsEl) return;

    const pickedFile = (fileInput && fileInput.files && fileInput.files[0]) ? fileInput.files[0] : null;
    const sessionFile = (lastAssessmentAction && lastAssessmentAction.file) ? lastAssessmentAction.file : null;
    const targetFile = pickedFile || sessionFile;

    if (errorEl) {
        errorEl.textContent = "";
        errorEl.classList.add("d-none");
    }
    if (!targetFile) {
        if (errorEl) {
            errorEl.textContent = "Please choose a PDF file to audit references.";
            errorEl.classList.remove("d-none");
        }
        return;
    }
    if (!targetFile.name.toLowerCase().endsWith(".pdf")) {
        if (errorEl) {
            errorEl.textContent = "Only PDF (.pdf) files are supported for Reference Integrity audit.";
            errorEl.classList.remove("d-none");
        }
        return;
    }
    if (!window.ResearchMateRefIntegrity) {
        if (errorEl) {
            errorEl.textContent = "Reference Integrity UI module failed to load.";
            errorEl.classList.remove("d-none");
        }
        return;
    }

    resultsEl.replaceChildren();
    if (loadingEl) loadingEl.classList.remove("d-none");
    if (runBtn) runBtn.disabled = true;

    try {
        const report = await window.ResearchMateRefIntegrity.auditPdf(
            targetFile,
            `${API}/references/audit-pdf`,
            { excludeUnverified: Boolean(excludeBox && excludeBox.checked) }
        );
        window.ResearchMateRefIntegrity.renderReport(resultsEl, report);
    } catch (error) {
        if (errorEl) {
            errorEl.textContent = error.message || "Reference audit failed.";
            errorEl.classList.remove("d-none");
        }
    } finally {
        if (loadingEl) loadingEl.classList.add("d-none");
        if (runBtn) runBtn.disabled = false;
    }
}

function resetGraphViewState() {
    if (graphState.fullscreen) setGraphFullscreen(false);
    graphState.expandedBranches = new Set();
    graphState.expandedDetails = new Set();
    graphState.hoveredNodeId = null;
    graphState.lastEdges = [];
    graphState.lastPositions = new Map();
    graphState.scale = 1;
    graphState.panX = 36;
    graphState.panY = 36;
    switchAssessmentView("report");
}

function setGraphAssessmentData(data, titleHint) {
    graphState.data = data;
    graphState.title = titleHint || "";
    graphState.model = buildGraphModel(data, titleHint);
    graphState.expandedBranches = new Set();
    graphState.expandedDetails = new Set();
    graphState.lastEdges = [];
    graphState.lastPositions = new Map();
    bindGraphEventsOnce();
    if (graphState.activeView === "graph") {
        requestAnimationFrame(() => renderRelationGraph({ autoFit: true }));
    }
}

function bindGraphEventsOnce() {
    if (graphState.eventsBound) return;
    graphState.eventsBound = true;

    const reportBtn = document.getElementById("assessViewReportBtn");
    const graphBtn = document.getElementById("assessViewGraphBtn");
    const refsBtn = document.getElementById("assessViewRefsBtn");
    const planBtn = document.getElementById("assessViewPlanBtn");
    const integrityBadge = document.getElementById("assessmentIntegrityBadge");
    const refAuditRunBtn = document.getElementById("refAuditRunBtn");
    const generateReimplBtn = document.getElementById("generateReimplBtn");
    if (reportBtn) reportBtn.addEventListener("click", () => switchAssessmentView("report"));
    if (graphBtn) graphBtn.addEventListener("click", () => switchAssessmentView("graph"));
    if (refsBtn) refsBtn.addEventListener("click", () => switchAssessmentView("refs"));
    if (planBtn) planBtn.addEventListener("click", () => switchAssessmentView("plan"));
    if (integrityBadge) integrityBadge.addEventListener("click", () => switchAssessmentView("refs"));
    if (refAuditRunBtn) refAuditRunBtn.addEventListener("click", runReferenceIntegrityAudit);
    if (generateReimplBtn) generateReimplBtn.addEventListener("click", generateMethodologyReimplementation);

    const expandAllBtn = document.getElementById("graphExpandAllBtn");
    const collapseAllBtn = document.getElementById("graphCollapseAllBtn");
    const resetBtn = document.getElementById("graphResetViewBtn");
    const zoomInBtn = document.getElementById("graphZoomInBtn");
    const zoomOutBtn = document.getElementById("graphZoomOutBtn");
    const fullscreenBtn = document.getElementById("graphFullscreenBtn");
    const wrap = document.getElementById("graphCanvasWrap");

    if (expandAllBtn) {
        expandAllBtn.addEventListener("click", () => {
            if (!graphState.model) return;
            graphState.model.childrenById.forEach((kids, id) => {
                if (id !== "root" && kids.length > 0) graphState.expandedBranches.add(id);
            });
            graphState.model.nodes.forEach((node, id) => {
                if (node.kind === "claim" || node.kind === "evidence" || node.kind === "factor" || node.kind === "gap") {
                    graphState.expandedDetails.add(id);
                }
            });
            renderRelationGraph({ autoFit: true });
        });
    }
    if (collapseAllBtn) {
        collapseAllBtn.addEventListener("click", () => {
            graphState.expandedBranches = new Set();
            graphState.expandedDetails = new Set();
            renderRelationGraph({ autoFit: true });
        });
    }
    if (resetBtn) {
        resetBtn.addEventListener("click", () => fitGraphToCanvas(true));
    }
    if (fullscreenBtn) {
        fullscreenBtn.addEventListener("click", () => setGraphFullscreen(!graphState.fullscreen));
    }
    if (zoomInBtn) {
        zoomInBtn.addEventListener("click", () => {
            graphState.scale = Math.min(2.2, graphState.scale * 1.18);
            _applyWorldTransform(true);
        });
    }
    if (zoomOutBtn) {
        zoomOutBtn.addEventListener("click", () => {
            graphState.scale = Math.max(0.32, graphState.scale / 1.18);
            _applyWorldTransform(true);
        });
    }

    // Intercept Esc strictly when graph fullscreen is active so the modal stays open.
    document.addEventListener("keydown", e => {
        if (e.key === "Escape" && graphState.fullscreen) {
            e.preventDefault();
            e.stopPropagation();
            setGraphFullscreen(false);
        }
    }, true);

    if (wrap) {
        wrap.addEventListener("mousedown", e => {
            if (e.target.closest(".graph-card") || e.target.closest(".graph-hint")) return;
            graphState.dragging = true;
            graphState.dragStartX = e.clientX;
            graphState.dragStartY = e.clientY;
            graphState.origPanX = graphState.panX;
            graphState.origPanY = graphState.panY;
            wrap.classList.add("is-dragging");
            _applyWorldTransform(false);
        });
        window.addEventListener("mousemove", e => {
            if (!graphState.dragging) return;
            graphState.panX = graphState.origPanX + (e.clientX - graphState.dragStartX);
            graphState.panY = graphState.origPanY + (e.clientY - graphState.dragStartY);
            _applyWorldTransform(false);
        });
        window.addEventListener("mouseup", () => {
            if (!graphState.dragging) return;
            graphState.dragging = false;
            wrap.classList.remove("is-dragging");
        });
        wrap.addEventListener("wheel", e => {
            if (!graphState.model) return;
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.1 : 0.9;
            graphState.scale = Math.min(2.2, Math.max(0.32, graphState.scale * factor));
            _applyWorldTransform(false);
        }, { passive: false });
    }
}

bindGraphEventsOnce();
