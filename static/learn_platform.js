(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    modules: [],
    scenarios: [],
    currentScenarioId: null,
    currentScenario: null,
  };

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function nl2br(s) {
    return escapeHtml(s).replaceAll("\n", "<br>");
  }

  async function jsonFetch(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data?.error || `Request failed: ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function confettiTiny() {
    const host = $("#funConfetti");
    if (!host) return;
    host.innerHTML = "";
    const n = 14;
    for (let i = 0; i < n; i++) {
      const dot = document.createElement("span");
      dot.className = "confetti-dot";
      dot.style.left = `${10 + Math.random() * 80}%`;
      dot.style.animationDelay = `${Math.random() * 0.15}s`;
      dot.style.background = Math.random() > 0.5 ? "var(--accent)" : "var(--purple)";
      host.appendChild(dot);
    }
    setTimeout(() => (host.innerHTML = ""), 900);
  }

  function setActiveZone(zone) {
    $$(".zone").forEach((z) => z.classList.toggle("active", z.dataset.zone === zone));
    $$(".zone-tab").forEach((b) => b.classList.toggle("active", b.dataset.zone === zone));
  }

  function renderModules() {
    const wrap = $("#modulesGrid");
    if (!wrap) return;
    wrap.innerHTML = state.modules
      .map((m) => {
        return `
          <div class="lp-card">
            <div class="lp-card-top">
              <div class="lp-emoji">${escapeHtml(m.emoji || "📚")}</div>
              <div class="lp-title">${escapeHtml(m.title)}</div>
              <div class="lp-desc">${escapeHtml(m.description)}</div>
              <div class="lp-meta">
                <span class="lp-pill">⏱️ ${escapeHtml(m.estimated_minutes)} min</span>
                <span class="lp-pill">🎯 ${escapeHtml(m.difficulty)}</span>
              </div>
            </div>
            <div class="lp-card-actions">
              <button class="lp-btn" data-learn="${escapeHtml(m.learn_api)}" data-title="${escapeHtml(m.title)}">Start Learning →</button>
            </div>
          </div>
        `;
      })
      .join("");

    $$("#modulesGrid [data-learn]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const api = btn.getAttribute("data-learn");
        await openLesson(api);
      });
    });
  }

  function renderScenariosList() {
    const wrap = $("#scenarioList");
    if (!wrap) return;
    wrap.innerHTML = state.scenarios
      .map((s) => {
        return `
          <button class="lp-scenario" data-scenario="${escapeHtml(s.id)}">
            <span class="lp-scenario-emoji">${escapeHtml(s.emoji || "🎭")}</span>
            <span class="lp-scenario-title">${escapeHtml(s.title)}</span>
            <span class="lp-scenario-arrow">→</span>
          </button>
        `;
      })
      .join("");

    $$("#scenarioList [data-scenario]").forEach((b) => {
      b.addEventListener("click", async () => {
        const id = b.getAttribute("data-scenario");
        await loadScenario(id);
      });
    });
  }

  async function openLesson(api) {
    const panel = $("#lessonPanel");
    if (!panel) return;
    panel.classList.add("loading");
    panel.innerHTML = `<div class="lp-muted">Loading lesson…</div>`;

    try {
      const data = await jsonFetch(api, { method: "GET" });
      const steps = (data.steps || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("");

      panel.classList.remove("loading");
      panel.innerHTML = `
        <div class="lp-lesson-head">
          <div class="lp-lesson-title">${escapeHtml(data.title || "Lesson")}</div>
          <div class="lp-lesson-sub lp-muted">Fun + simple explanation. Try it in the simulator below.</div>
        </div>

        <div class="lp-lesson-grid">
          <div class="lp-box">
            <div class="lp-box-title">🧠 Explanation</div>
            <div class="lp-box-body">${nl2br(data.explanation || "")}</div>
          </div>
          <div class="lp-box">
            <div class="lp-box-title">🎮 Example</div>
            <div class="lp-box-body">${nl2br(data.example || "")}</div>
          </div>
        </div>

        <div class="lp-box mt">
          <div class="lp-box-title">🪜 Steps (easy mode)</div>
          <div class="lp-box-body">
            <ol class="lp-steps">${steps}</ol>
          </div>
        </div>
      `;

      // Tiny “progress feel”
      setActiveZone("learn");
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      panel.classList.remove("loading");
      panel.innerHTML = `<div class="lp-muted">Could not load lesson. ${escapeHtml(e.message)}</div>`;
    }
  }

  async function loadScenario(scenarioId) {
    const panel = $("#scenarioPanel");
    if (!panel) return;
    state.currentScenarioId = scenarioId;
    panel.classList.add("loading");
    panel.innerHTML = `<div class="lp-muted">Loading scenario…</div>`;

    try {
      const data = await jsonFetch("/scenario", {
        method: "POST",
        body: JSON.stringify({ scenario_id: scenarioId }),
      });

      state.currentScenario = data;
      renderScenario(data);
      setActiveZone("simulate");
    } catch (e) {
      panel.classList.remove("loading");
      panel.innerHTML = `<div class="lp-muted">Scenario failed to load. ${escapeHtml(e.message)}</div>`;
    }
  }

  function renderScenario(data) {
    const panel = $("#scenarioPanel");
    if (!panel) return;
    panel.classList.remove("loading");

    const choices = (data.choices || []).map((txt, i) => {
      const id = (data.choice_ids || [])[i] || String.fromCharCode(65 + i);
      return `
        <button class="lp-choice" data-choice="${escapeHtml(id)}">
          <span class="lp-choice-id">${escapeHtml(id)}</span>
          <span class="lp-choice-text">${escapeHtml(txt)}</span>
        </button>
      `;
    });

    panel.innerHTML = `
      <div class="lp-scenario-head">
        <div class="lp-scenario-bigtitle">${escapeHtml(data.emoji || "🎭")} ${escapeHtml(data.title || "")}</div>
        <div class="lp-muted">Pick an option. The AI will explain it like you’re chatting with a friend.</div>
      </div>

      <div class="lp-box">
        <div class="lp-box-title">📖 Story</div>
        <div class="lp-box-body">${nl2br(data.story || "")}</div>
      </div>

      <div class="lp-box mt">
        <div class="lp-box-title">❓ Question</div>
        <div class="lp-box-body">${escapeHtml(data.question || "")}</div>
      </div>

      <div class="lp-choices mt">${choices.join("")}</div>

      <div id="scenarioFeedback" class="lp-feedback mt" aria-live="polite"></div>
      <div class="lp-hint mt">${data.hint ? `💡 ${escapeHtml(data.hint)}` : ""}</div>
    `;

    $$("#scenarioPanel [data-choice]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const choiceId = btn.getAttribute("data-choice");
        await answerScenario(choiceId);
      });
    });
  }

  async function answerScenario(choiceId) {
    if (!state.currentScenarioId) return;
    const fb = $("#scenarioFeedback");
    if (fb) fb.innerHTML = `<div class="lp-muted">Thinking…</div>`;

    try {
      const data = await jsonFetch("/scenario", {
        method: "POST",
        body: JSON.stringify({ scenario_id: state.currentScenarioId, choice_id: choiceId }),
      });

      const correct = !!data.correct;
      if (fb) {
        fb.innerHTML = `
          <div class="lp-feedback-inner ${correct ? "ok" : "no"}">
            <div class="lp-feedback-title">${correct ? "Correct! 🎯" : "Try again! 🔁"}</div>
            <div class="lp-feedback-body">${nl2br(data.feedback || "")}</div>
          </div>
        `;
      }
      if (correct) confettiTiny();
    } catch (e) {
      if (fb) fb.innerHTML = `<div class="lp-muted">Could not submit answer. ${escapeHtml(e.message)}</div>`;
    }
  }

  async function boot() {
    const root = $("#learningPlatformRoot");
    if (!root) return; // page doesn’t have the platform UI

    // Tabs
    $$(".zone-tab").forEach((b) => {
      b.addEventListener("click", () => setActiveZone(b.dataset.zone));
    });

    // Load JSON-driven lists
    const [mods, scs] = await Promise.all([jsonFetch("/modules"), jsonFetch("/scenarios")]);
    state.modules = mods.modules || [];
    state.scenarios = scs.scenarios || [];

    renderModules();
    renderScenariosList();
    // Default view
    setActiveZone("learn");

    // Auto-open first module to make it feel alive
    const first = state.modules[0]?.learn_api;
    if (first) openLesson(first);
  }

  window.addEventListener("DOMContentLoaded", () => {
    boot().catch((e) => {
      const root = $("#learningPlatformRoot");
      if (root) {
        root.innerHTML = `<div class="lp-muted">Learning platform failed to load. ${escapeHtml(e.message)}</div>`;
      }
    });
  });
})();

