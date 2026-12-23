
const API = "/api";

let currentPage = 0;
const pageSize = 10;
let totalPapers = 0;
let searchTimer = null;
let statusTimer = null;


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

        document.getElementById("totalPapers").textContent =
            formatNumber(data.total_papers);

        document.getElementById("downloadedPapers").textContent =
            formatNumber(data.downloaded_papers);

        const status = data.pdf_status || {};

        document.getElementById("unavailablePapers").textContent =
            formatNumber(status.not_available || 0);

        document.getElementById("failedPapers").textContent =
            formatNumber(
                (status.failed || 0) + (status.invalid || 0)
            );

        renderSources(data.sources || []);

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

    const params = new URLSearchParams({
        limit: pageSize,
        offset: currentPage * pageSize
    });

    if (search) params.set("search", search);
    if (year) params.set("year", year);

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

        data.papers.forEach(paper => {
            container.appendChild(createPaperCard(paper));
        });

        updatePagination();

    } catch (error) {
        console.error("Paper loading error:", error);
        container.textContent = `Unable to load papers: ${error.message}`;
    }
}


// ---------------- PAPER CARD ----------------

function createPaperCard(paper) {
    const card = document.createElement("div");
    card.className = "paper-item";

    const title = document.createElement("h6");
    title.textContent = paper.title || "Untitled paper";

    const meta = document.createElement("div");
    meta.className = "paper-meta";

    const year = document.createElement("span");
    year.textContent = paper.year || "Year unavailable";

    const venue = document.createElement("span");
    venue.textContent = paper.venue || "Publication unavailable";

    const status = document.createElement("span");
    status.textContent = `PDF: ${paper.pdf_status || "Unknown"}`;

    meta.append(year, venue, status);

    const badge = document.createElement("span");
    badge.className = "paper-badge";
    badge.textContent = paper.open_access
        ? "OPEN ACCESS"
        : "ACCESS STATUS UNKNOWN";

    const abstract = document.createElement("p");
    abstract.className = "paper-abstract";
    abstract.textContent = paper.abstract || "No abstract available.";

    card.append(title, meta, badge, abstract);

    if (paper.landing_url) {
        try {
            const url = new URL(paper.landing_url);

            if (url.protocol === "https:" || url.protocol === "http:") {
                const link = document.createElement("a");
                link.href = url.href;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.className = "btn btn-sm btn-outline-primary mt-3";
                link.textContent = "View Paper";
                card.appendChild(link);
            }
        } catch {
            // Ignore invalid paper URLs.
        }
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
        const openAccess = document.getElementById("openAccess").checked;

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

        params.set("open_access_only", openAccess);

        const button = document.getElementById("discoverButton");

        button.disabled = true;
        button.textContent = "Starting discovery...";

        clearMessage();

        try {
            const data = await apiRequest(`${API}/discover?${params}`, {
                method: "POST"
            });

            showMessage(data.message, "success");

            document.getElementById("discoveryProgress")
                .classList.remove("d-none");

            document.getElementById("progressText").textContent =
                `Collecting papers about "${topic}"...`;

            startStatusPolling();

        } catch (error) {
            showMessage(error.message, "danger");
            button.disabled = false;
            button.innerHTML = '<i class="bi bi-search"></i> Start Discovery';
        }
    }
);


// ---------------- DISCOVERY STATUS ----------------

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
                `Collecting papers about "${status.topic}"...`;
            return;
        }

        clearInterval(statusTimer);
        statusTimer = null;

        progress.classList.add("d-none");
        button.disabled = false;
        button.innerHTML = '<i class="bi bi-search"></i> Start Discovery';

        if (status.error) {
            showMessage(`Discovery failed: ${status.error}`, "danger");
        } else if (status.completed) {
            showMessage(
                `Discovery completed! ${formatNumber(status.total)} unique papers collected.`,
                "success"
            );

            loadDashboard();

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



// ---------------- INITIAL LOAD ----------------

document.addEventListener("DOMContentLoaded", function () {
    loadDashboard();
    loadPapers();
    checkDiscoveryStatus();
});
