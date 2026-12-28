/* Reference Integrity UI add-on (zero-build-step, strictly textContent-safe).
 * Exposes window.ResearchMateRefIntegrity.renderReport(container, report)
 * and window.ResearchMateRefIntegrity.auditPdf(file, endpoint).
 */
(function (global) {
    "use strict";

    const VERDICT_STYLES = {
        verified: { label: "Verified", bg: "#EAF7F0", fg: "#146C43", border: "#198754" },
        unverified: { label: "Unverified", bg: "#FFF8EB", fg: "#9A5B00", border: "#D97706" },
        contaminated: { label: "Contaminated", bg: "#FDF0F2", fg: "#B02A37", border: "#DC3545" }
    };

    function _el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function _safeExternalLink(rawHref, label) {
        const candidate = String(rawHref || "").trim();
        if (!candidate) return null;
        try {
            const parsed = new URL(candidate);
            if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return null;
            const a = document.createElement("a");
            a.href = parsed.href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = label;
            a.style.cssText = "color:#1D4ED8;font-weight:600;text-decoration:none;font-size:12px;";
            return a;
        } catch {
            return null;
        }
    }

    function _buildDoiHref(rawDoi) {
        const cleaned = String(rawDoi || "").trim();
        if (!cleaned) return "";
        const bare = cleaned
            .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
            .replace(/^doi:\s*/i, "")
            .trim();
        if (!/^10\.\d{4,9}\/\S+$/i.test(bare)) return "";
        return `https://doi.org/${bare}`;
    }

    function _formatLocation(ref) {
        const parts = [];
        if (ref && Number.isInteger(ref.page) && ref.page >= 1) parts.push(`p. ${ref.page}`);
        if (ref && Number.isInteger(ref.line_start) && ref.line_start >= 1) {
            const range = Number.isInteger(ref.line_end) && ref.line_end > ref.line_start
                ? `Lines ${ref.line_start}\u2013${ref.line_end}`
                : `Line ${ref.line_start}`;
            parts.push(range);
        }
        return parts.join(" \u00b7 ");
    }

    function renderReport(container, report) {
        if (!container) return;
        container.replaceChildren();

        const refs = Array.isArray(report && report.references) ? report.references : [];
        const verdicts = Array.isArray(report && report.verdicts) ? report.verdicts : [];
        const summary = (report && report.summary) || {
            total: verdicts.length,
            verified: verdicts.filter(v => v && v.verdict === "verified").length,
            unverified: verdicts.filter(v => v && v.verdict === "unverified").length,
            contaminated: verdicts.filter(v => v && v.verdict === "contaminated").length
        };

        const refById = new Map();
        refs.forEach(r => {
            if (r && r.ref_id) refById.set(String(r.ref_id), r);
        });

        const wrap = _el("div", "ri-ref-integrity-panel");
        wrap.style.cssText = "font-family:system-ui,-apple-system,sans-serif;color:#242044;";

        // Warning banner when any contaminated reference is detected.
        if (summary.contaminated > 0) {
            const banner = _el("div", "ri-ref-warning-banner");
            banner.setAttribute("role", "alert");
            banner.style.cssText =
                "background:#FDF0F2;border:1px solid #DC3545;color:#B02A37;" +
                "border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:13px;font-weight:600;";
            banner.textContent =
                `Warning: ${summary.contaminated} contaminated reference` +
                `${summary.contaminated === 1 ? "" : "s"} detected (retracted, mismatched, or not found).`;
            wrap.appendChild(banner);
        }

        // Filter pills bar.
        const filterBar = _el("div", "ri-ref-filters");
        filterBar.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;";
        const filterDefs = [
            ["all", `All (${summary.total || verdicts.length})`],
            ["verified", `Verified (${summary.verified || 0})`],
            ["unverified", `Unverified (${summary.unverified || 0})`],
            ["contaminated", `Contaminated (${summary.contaminated || 0})`]
        ];

        const tableRows = [];
        const buttons = [];

        function applyFilter(activeKey) {
            tableRows.forEach(tr => {
                const show = activeKey === "all" || tr.dataset.verdict === activeKey;
                tr.style.display = show ? "" : "none";
            });
            buttons.forEach(btn => {
                const isActive = btn.dataset.filter === activeKey;
                btn.style.background = isActive ? "#49318F" : "#F4F3FF";
                btn.style.color = isActive ? "#FFFFFF" : "#35216F";
            });
        }

        filterDefs.forEach(([key, label]) => {
            const btn = _el("button", "ri-ref-filter-btn", label);
            btn.type = "button";
            btn.dataset.filter = key;
            btn.style.cssText =
                "border:1px solid rgba(73,49,143,0.22);border-radius:999px;padding:4px 12px;" +
                "font-size:12px;font-weight:600;cursor:pointer;";
            btn.addEventListener("click", () => applyFilter(key));
            buttons.push(btn);
            filterBar.appendChild(btn);
        });
        wrap.appendChild(filterBar);

        if (!verdicts.length) {
            wrap.appendChild(_el("p", "", "No references parsed."));
            container.appendChild(wrap);
            applyFilter("all");
            return;
        }

        // Scrollable table.
        const tableWrap = _el("div");
        tableWrap.style.cssText = "overflow-x:auto;border:1px solid #E5E7EB;border-radius:10px;background:#FFFFFF;";

        const table = _el("table");
        table.style.cssText = "width:100%;border-collapse:collapse;font-size:12.5px;";

        const thead = document.createElement("thead");
        const headRow = document.createElement("tr");
        headRow.style.cssText = "background:#F8F7FF;text-align:left;";
        ["Ref", "Status", "Title / Source", "Reason / Details", "Link"].forEach(col => {
            const th = _el("th", "", col);
            th.style.cssText = "padding:8px 10px;border-bottom:1px solid #E5E7EB;font-weight:700;white-space:nowrap;";
            headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        verdicts.forEach(item => {
            const ref = refById.get(String(item.ref_id)) || {};
            const style = VERDICT_STYLES[item.verdict] || VERDICT_STYLES.unverified;

            const tr = document.createElement("tr");
            tr.dataset.verdict = item.verdict || "unverified";
            tr.style.cssText = "border-bottom:1px solid #F1F1F5;vertical-align:top;";

            // Col 1: Ref ID + provenance
            const tdRef = document.createElement("td");
            tdRef.style.cssText = "padding:8px 10px;white-space:nowrap;";
            tdRef.appendChild(_el("div", "", item.ref_id || ""));
            const loc = _formatLocation(ref);
            if (loc) {
                const locEl = _el("div", "", loc);
                locEl.style.cssText = "font-size:11px;color:#6B6688;";
                tdRef.appendChild(locEl);
            }
            tr.appendChild(tdRef);

            // Col 2: Colored verdict badge
            const tdStatus = document.createElement("td");
            tdStatus.style.cssText = "padding:8px 10px;white-space:nowrap;";
            const badge = _el("span", "", style.label);
            badge.style.cssText =
                `display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;` +
                `background:${style.bg};color:${style.fg};border:1px solid ${style.border};`;
            tdStatus.appendChild(badge);
            tr.appendChild(tdStatus);

            // Col 3: Title / Source / Year
            const tdTitle = document.createElement("td");
            tdTitle.style.cssText = "padding:8px 10px;max-width:340px;";
            tdTitle.appendChild(_el("div", "", item.matched_title || ref.title || ref.raw_text || ""));
            const metaParts = [];
            if (item.matched_year || ref.year) metaParts.push(String(item.matched_year || ref.year));
            if (item.matched_source) metaParts.push(item.matched_source === "openalex" ? "OpenAlex" : "Crossref");
            if (typeof item.title_similarity === "number") {
                metaParts.push(`sim ${Math.round(item.title_similarity * 100)}%`);
            }
            if (metaParts.length) {
                const metaEl = _el("div", "", metaParts.join(" \u00b7 "));
                metaEl.style.cssText = "font-size:11px;color:#6B6688;margin-top:2px;";
                tdTitle.appendChild(metaEl);
            }
            tr.appendChild(tdTitle);

            // Col 4: Reason / retraction / mismatch details
            const tdReason = document.createElement("td");
            tdReason.style.cssText = "padding:8px 10px;max-width:260px;";
            tdReason.appendChild(_el("div", "", String(item.reason || "").replace(/_/g, " ")));
            if (item.retraction_details) {
                const retEl = _el("div", "", item.retraction_details);
                retEl.style.cssText = "font-size:11px;color:#B02A37;margin-top:2px;font-weight:600;";
                tdReason.appendChild(retEl);
            } else if (Array.isArray(item.notes) && item.notes.length) {
                const noteEl = _el("div", "", item.notes[0]);
                noteEl.style.cssText = "font-size:11px;color:#6B6688;margin-top:2px;";
                tdReason.appendChild(noteEl);
            }
            tr.appendChild(tdReason);

            // Col 5: DOI / source link
            const tdLink = document.createElement("td");
            tdLink.style.cssText = "padding:8px 10px;white-space:nowrap;";
            const doiHref = _buildDoiHref(item.matched_doi || ref.doi);
            const linkEl = doiHref
                ? _safeExternalLink(doiHref, "DOI")
                : _safeExternalLink(item.matched_url, "Source");
            if (linkEl) {
                tdLink.appendChild(linkEl);
            } else {
                tdLink.textContent = "\u2014";
            }
            tr.appendChild(tdLink);

            tbody.appendChild(tr);
            tableRows.push(tr);
        });

        table.appendChild(tbody);
        tableWrap.appendChild(table);
        wrap.appendChild(tableWrap);
        container.appendChild(wrap);
        applyFilter("all");
    }

    async function auditPdf(file, endpoint = "/api/references/audit-pdf", options = {}) {
        const formData = new FormData();
        formData.set("file", file);
        if (options.excludeUnverified) formData.set("exclude_unverified", "true");
        if (options.useLlmFallback) formData.set("use_llm_fallback", "true");
        const resp = await fetch(endpoint, { method: "POST", body: formData, signal: options.signal });
        if (!resp.ok) {
            throw new Error(`Reference audit failed (HTTP ${resp.status})`);
        }
        return resp.json();
    }

    global.ResearchMateRefIntegrity = { renderReport, auditPdf };
})(window);
