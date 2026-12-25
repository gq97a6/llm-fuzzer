/* LLM Response Fuzzer Frontend */
(() => {
  "use strict";

  const state = {
    projectDir: "",
    isSaved: false,
    config: null,
    rounds: [],
    engine: { running: false, paused: false, kind: null, round_num: null },
    englishVocabSize: 300000,
    activeTab: "builder", // 'builder' | 'round' | 'tree' | 'settings'
    activeRoundNum: 1,
    dirty: false,
    slotPreviews: {},
    textareaHeights: {},
    resultsPage: {
      items: [],
      total: 0,
      offset: 0,
      limit: 200,
      parentPrefixes: [],
    },
    filters: {
      search: "",
      parent_prefix: "",
      judge_filter: "all",
      selected_only: false,
    },
    eventSource: null,
    liveRefreshTimer: null,
  };

  const SLOT_REGEX = /<([a-zA-Z][a-zA-Z0-9_-]*)>/g;
  const FILL_N_RE = /^fill[-_](\d+)[-_]?words?(?:[-_]\d+)?$/i;
  const FILL_WORDS_GENERIC_RE = /^fill[-_]words?(?:[-_]\d+)?$/i;
  const FILL_STOP_RE = /^fill[-_](?:until[-_])?stop(?:[-_]\d+)?$/i;
  const TOP_N_RE = /^top[-_](\d+)[-_]words?(?:[-_]\d+)?$/i;

  function isGenSlot(slotCfg) {
    return slotCfg && (slotCfg.source === "fill_n_words" || slotCfg.source === "fill_until_stop");
  }

  const NGRAM_SOURCES = new Set(["bigrams", "trigrams", "starters_2", "starters_3", "starters_4"]);
  function isPercentSource(src) {
    return src === "top_percent" || NGRAM_SOURCES.has(src);
  }

  function inferDefaultSlotConfig(name) {
    const base = {
      name,
      source: "top_percent",
      top_percent: 0.02,
      max_words_limit: 25,
      source_round: null,
      source_field: "word",
      custom_words: [],
      file_path: "",
      case_mode: "capitalize",
      min_word_length: 1,
      fill_words: 10,
      fill_max_tokens: 256,
      fill_stop_sequences: [],
    };
    const mFill = FILL_N_RE.exec(name);
    if (mFill) {
      const n = Math.max(1, Math.min(500, parseInt(mFill[1], 10)));
      base.source = "fill_n_words";
      base.fill_words = n;
      base.fill_max_tokens = Math.max(64, n * 4);
      return base;
    }
    if (FILL_WORDS_GENERIC_RE.test(name)) {
      base.source = "fill_n_words";
      base.fill_words = 10;
      base.fill_max_tokens = 64;
      return base;
    }
    if (FILL_STOP_RE.test(name)) {
      base.source = "fill_until_stop";
      base.fill_max_tokens = 256;
      return base;
    }
    const mTop = TOP_N_RE.exec(name);
    if (mTop) {
      base.source = "top_percent";
      base.top_percent = 10.0;
      base.max_words_limit = Math.max(1, parseInt(mTop[1], 10));
      base.case_mode = "lowercase";
      return base;
    }
    return base;
  }

  // Helpers
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(message, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  function markDirty(flag = true) {
    state.dirty = flag;
    $("dirtyBadge").classList.toggle("hidden", !flag);
  }

  function extractSlotsFromConversation() {
    const found = [];
    const seen = new Set();
    for (const msg of state.config.conversation || []) {
      let m;
      SLOT_REGEX.lastIndex = 0;
      while ((m = SLOT_REGEX.exec(msg.content || "")) !== null) {
        if (!seen.has(m[1])) {
          seen.add(m[1]);
          found.push(m[1]);
        }
      }
    }
    return found;
  }

  function ensureSlotConfigs() {
    const names = extractSlotsFromConversation();
    if (!state.config.slots) state.config.slots = {};
    for (const name of names) {
      if (!state.config.slots[name]) {
        state.config.slots[name] = inferDefaultSlotConfig(name);
      }
    }
    return names;
  }

  // ---- Project Loading & Saving ----
  async function loadProject() {
    const data = await api("/api/project");
    state.projectDir = data.project_dir || "";
    state.isSaved = Boolean(data.is_saved);
    state.config = data.config;
    state.rounds = data.rounds || [];
    state.engine = data.engine || state.engine;
    state.englishVocabSize = data.english_vocab_size || 300000;
    state.slotPreviews = {};
    state.resultsPage.offset = 0;
    state.filters = {
      search: "",
      parent_prefix: "",
      judge_filter: "all",
      selected_only: false,
    };
    markDirty(false);
    renderHeader();
    renderRoundTabs();
    renderBuilder();
    renderSettings();
    updateEngineUI();
    await refreshAllSlotPreviews();
  }

  async function saveConfig(silent = false, forcePickFolder = false) {
    readSettingsIntoConfig();
    if (!silent && (forcePickFolder || !state.isSaved)) {
      const picked = await api("/api/system/pick-folder", {
        method: "POST",
        body: JSON.stringify({ title: "Save Project To Folder" }),
      });
      if (picked.cancelled || !picked.path) return;
      const res = await api("/api/projects/save-as", {
        method: "POST",
        body: JSON.stringify({ path: picked.path, config: state.config }),
      });
      state.projectDir = res.project_dir || "";
      state.isSaved = true;
      state.config = res.config;
      markDirty(false);
      renderHeader();
      toast(`Saved project to ${state.projectDir}`, "success");
      return;
    }
    const res = await api("/api/project/config", {
      method: "PUT",
      body: JSON.stringify(state.config),
    });
    state.config = res.config;
    markDirty(false);
    if (!silent) toast("Project saved.", "success");
    renderHeader();
  }

  function renderHeader() {
    const lbl = $("projectNameLabel");
    lbl.textContent = state.isSaved
      ? state.config?.name || "Project"
      : "Unsaved Project";
    lbl.title = state.isSaved ? state.projectDir : "Not saved to a folder yet";
  }

  function getLatestRound() {
    if (!state.rounds || !state.rounds.length) return null;
    return state.rounds[state.rounds.length - 1];
  }

  // ---- Tabs ----
  function switchTab(tab, roundNum = null) {
    state.activeTab = tab;
    if (tab === "round" && roundNum !== null) {
      state.activeRoundNum = roundNum;
    }

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const isMatch =
        tab === "round"
          ? btn.dataset.tab === "round" && Number(btn.dataset.round) === state.activeRoundNum
          : btn.dataset.tab === tab;
      btn.classList.toggle("active", isMatch);
    });

    document.querySelectorAll(".view-panel").forEach((p) => p.classList.remove("active"));
    $(`view-${tab}`).classList.add("active");

    if (tab === "round") {
      state.resultsPage.offset = 0;
      state.filters.parent_prefix = "";
      loadRoundView(state.activeRoundNum);
    } else if (tab === "tree") {
      loadTreeView();
    } else if (tab === "builder") {
      renderBuilder();
      refreshAllSlotPreviews();
    } else if (tab === "settings") {
      renderSettings();
    }
  }

  function renderRoundTabs() {
    const container = $("roundTabsContainer");
    container.innerHTML = "";
    for (const r of state.rounds) {
      const btn = document.createElement("button");
      btn.className = "tab-btn";
      btn.dataset.tab = "round";
      btn.dataset.round = String(r.round_num);
      if (state.activeTab === "round" && state.activeRoundNum === r.round_num) {
        btn.classList.add("active");
      }
      btn.innerHTML = `${escapeHtml(r.name)} <span class="tab-count">${r.selected_count}/${r.completed_cases}</span>`;
      btn.addEventListener("click", () => switchTab("round", r.round_num));
      container.appendChild(btn);
    }
  }

  // ---- Conversation & Slots Builder ----
  function renderMessageSlotsBar(barEl, content) {
    const foundSlots = [];
    const seen = new Set();
    let m;
    SLOT_REGEX.lastIndex = 0;
    while ((m = SLOT_REGEX.exec(content || "")) !== null) {
      if (!seen.has(m[1])) {
        seen.add(m[1]);
        foundSlots.push(m[1]);
      }
    }
    barEl.innerHTML = foundSlots.length
      ? `<span class="small muted">Slots:</span> ${foundSlots
          .map((s) => {
            const cfg = state.config.slots?.[s] || inferDefaultSlotConfig(s);
            const gen = isGenSlot(cfg);
            return `<span class="slot-chip ${gen ? "slot-chip-gen" : ""}">&lt;${escapeHtml(s)}&gt;</span>`;
          })
          .join("")}`
      : `<span class="small muted">No slots in this message</span>`;
  }

  function refreshAllMessageSlotsBars() {
    const msgs = state.config.conversation || [];
    const cards = $("messagesList").querySelectorAll(".msg-card");
    cards.forEach((card, i) => {
      const bar = card.querySelector(".msg-slots-bar");
      if (bar && msgs[i]) {
        renderMessageSlotsBar(bar, msgs[i].content);
      }
    });
  }

  function isRoundCommitted(roundNum) {
    return (state.rounds || []).some((r) => r.parent_round === roundNum);
  }

  function renderBuilder() {
    const list = $("messagesList");
    // Preserve any user-resized textarea heights before re-rendering
    list.querySelectorAll(".msg-textarea").forEach((el) => {
      const mid = el.dataset.msgId;
      if (mid && el.style.height) {
        state.textareaHeights[mid] = el.style.height;
      }
    });

    const latestRound = getLatestRound();
    const frozenCount = latestRound ? latestRound.frozen_message_count || 0 : 0;

    $("builderTitle").textContent = "Conversation";
    $("builderSubtitle").textContent =
      frozenCount > 0
        ? `Previous ${frozenCount} message${frozenCount === 1 ? "" : "s"} frozen from Round ${latestRound.parent_round}. Append new messages or slots below.`
        : "Add messages and insert word or fill slots.";
    $("btnGoToRound1").textContent = `Open ${latestRound ? latestRound.name : "Round 1"} →`;

    list.innerHTML = "";
    const msgs = state.config.conversation || [];

    msgs.forEach((msg, idx) => {
      const isFrozen = idx < frozenCount;
      const card = document.createElement("div");
      card.className = `msg-card role-${msg.role}${isFrozen ? " frozen" : ""}`;

      card.innerHTML = `
        <div class="msg-card-header">
          <div class="btn-group">
            <select class="input input-sm msg-role-select" ${isFrozen ? "disabled" : ""}>
              <option value="system" ${msg.role === "system" ? "selected" : ""}>System</option>
              <option value="user" ${msg.role === "user" ? "selected" : ""}>User</option>
              <option value="assistant" ${msg.role === "assistant" ? "selected" : ""}>Assistant</option>
            </select>
            ${
              isFrozen
                ? `<span class="badge badge-idle">Frozen</span>`
                : `
            <button class="btn btn-xs btn-insert-slot" title="Insert wordlist slot">+ Word Slot</button>
            <button class="btn btn-xs btn-insert-fill-n" title="Insert LLM fill-N-words slot">+ Fill N Words</button>
            <button class="btn btn-xs btn-insert-fill-stop" title="Insert LLM fill-until-stop slot">+ Fill to Stop</button>
            `
            }
          </div>
          ${
            isFrozen
              ? ""
              : `
          <div class="btn-group">
            <button class="btn btn-xs btn-move-up" ${idx <= frozenCount ? "disabled" : ""}>↑</button>
            <button class="btn btn-xs btn-move-down" ${idx === msgs.length - 1 ? "disabled" : ""}>↓</button>
            <button class="btn btn-xs btn-danger-ghost btn-del-msg">Delete</button>
          </div>
          `
          }
        </div>
        <textarea class="input mono msg-textarea" data-msg-id="${escapeHtml(msg.id)}" rows="${msg.role === "assistant" ? 2 : 3}" placeholder="Enter message content..." ${isFrozen ? "readonly" : ""}>${escapeHtml(msg.content)}</textarea>
        <div class="msg-slots-bar"></div>
      `;

      const roleSel = card.querySelector(".msg-role-select");
      const ta = card.querySelector(".msg-textarea");
      const slotsBar = card.querySelector(".msg-slots-bar");

      if (state.textareaHeights[msg.id]) {
        ta.style.height = state.textareaHeights[msg.id];
      }
      renderMessageSlotsBar(slotsBar, msg.content);

      const saveHeight = () => {
        if (ta.style.height) state.textareaHeights[msg.id] = ta.style.height;
      };
      ta.addEventListener("mouseup", saveHeight);
      ta.addEventListener("pointerup", saveHeight);

      if (!isFrozen) {
        roleSel.addEventListener("change", () => {
          msg.role = roleSel.value;
          card.className = `msg-card role-${msg.role}`;
          markDirty();
        });

        ta.addEventListener("input", () => {
          const beforeSlots = extractSlotsFromConversation().join(",");
          msg.content = ta.value;
          markDirty();
          renderMessageSlotsBar(slotsBar, msg.content);
          const afterSlots = extractSlotsFromConversation().join(",");
          if (beforeSlots !== afterSlots) {
            renderSlotsPanel();
            refreshAllSlotPreviews();
          }
        });

        const insertTokenAtCursor = (baseName) => {
          const existing = extractSlotsFromConversation();
          let slotName = baseName;
          if (existing.includes(baseName)) {
            let i = 2;
            while (existing.includes(`${baseName}_${i}`)) i++;
            slotName = `${baseName}_${i}`;
          }
          const token = `<${slotName}>`;
          const start = ta.selectionStart ?? ta.value.length;
          const end = ta.selectionEnd ?? ta.value.length;
          const nextVal = ta.value.slice(0, start) + token + ta.value.slice(end);
          ta.value = nextVal;
          msg.content = nextVal;
          ta.focus();
          const cursorPos = start + token.length;
          ta.setSelectionRange(cursorPos, cursorPos);
          markDirty();
          renderMessageSlotsBar(slotsBar, msg.content);
          renderSlotsPanel();
          refreshAllSlotPreviews();
        };

        card.querySelector(".btn-insert-slot").addEventListener("click", () => insertTokenAtCursor("word"));
        card.querySelector(".btn-insert-fill-n").addEventListener("click", () => insertTokenAtCursor("fill_words"));
        card.querySelector(".btn-insert-fill-stop").addEventListener("click", () => insertTokenAtCursor("fill_stop"));

        card.querySelector(".btn-move-up").addEventListener("click", () => {
          if (idx > frozenCount) {
            [msgs[idx - 1], msgs[idx]] = [msgs[idx], msgs[idx - 1]];
            markDirty();
            renderBuilder();
          }
        });

        card.querySelector(".btn-move-down").addEventListener("click", () => {
          if (idx < msgs.length - 1) {
            [msgs[idx + 1], msgs[idx]] = [msgs[idx], msgs[idx + 1]];
            markDirty();
            renderBuilder();
          }
        });

        card.querySelector(".btn-del-msg").addEventListener("click", () => {
          delete state.textareaHeights[msg.id];
          msgs.splice(idx, 1);
          markDirty();
          renderBuilder();
          refreshAllSlotPreviews();
        });
      }

      list.appendChild(card);
    });

    renderSlotsPanel();
  }

  function buildSlotEditorElement(slotCfg, onChange, previewKey, allowDynamic = true) {
    const wrap = document.createElement("div");
    wrap.className = "slot-card";
    const gen = isGenSlot(slotCfg);

    const roundOptions = state.rounds
      .map(
        (r) =>
          `<option value="${r.round_num}" ${Number(slotCfg.source_round) === r.round_num ? "selected" : ""}>${escapeHtml(r.name)} (${r.selected_count} selected)</option>`
      )
      .join("");

    wrap.innerHTML = `
      <div class="slot-card-head">
        <span class="slot-chip ${gen ? "slot-chip-gen" : ""}">&lt;${escapeHtml(slotCfg.name)}&gt;</span>
        <span class="small muted" data-preview-count="${escapeHtml(previewKey)}">Calculating...</span>
      </div>
      <div class="slot-form-grid">
        <label class="${gen ? "full-span" : ""}">
          <span>Slot Type / Word Source</span>
          <select class="input slot-source">
            <option value="top_percent" ${slotCfg.source === "top_percent" ? "selected" : ""}>Top N% of English words</option>
            <option value="starters_2" ${slotCfg.source === "starters_2" ? "selected" : ""}>2-word sentence starters</option>
            <option value="starters_3" ${slotCfg.source === "starters_3" ? "selected" : ""}>3-word sentence starters</option>
            <option value="starters_4" ${slotCfg.source === "starters_4" ? "selected" : ""}>4-word sentence starters</option>
            <option value="bigrams" ${slotCfg.source === "bigrams" ? "selected" : ""}>Bigrams (2-word phrases)</option>
            <option value="trigrams" ${slotCfg.source === "trigrams" ? "selected" : ""}>Trigrams (3-word phrases)</option>
            <option value="all_words" ${slotCfg.source === "all_words" ? "selected" : ""}>All possible English words</option>
            <option value="from_round" ${slotCfg.source === "from_round" ? "selected" : ""}>Words selected after Round X</option>
            <option value="custom" ${slotCfg.source === "custom" ? "selected" : ""}>Custom word list</option>
            <option value="file" ${slotCfg.source === "file" ? "selected" : ""}>Wordlist file on disk</option>
            ${allowDynamic ? `
            <option value="fill_n_words" ${slotCfg.source === "fill_n_words" ? "selected" : ""}>Fill N words</option>
            <option value="fill_until_stop" ${slotCfg.source === "fill_until_stop" ? "selected" : ""}>Fill until stop token</option>
            ` : ""}
          </select>
        </label>
        <label class="${gen ? "hidden" : ""}">
          <span>Casing</span>
          <select class="input slot-case">
            <option value="capitalize" ${slotCfg.case_mode === "capitalize" ? "selected" : ""}>Capitalize (It)</option>
            <option value="lowercase" ${slotCfg.case_mode === "lowercase" ? "selected" : ""}>Lowercase (it)</option>
            <option value="both" ${slotCfg.case_mode === "both" ? "selected" : ""}>Both (It, it)</option>
            <option value="as_is" ${slotCfg.case_mode === "as_is" ? "selected" : ""}>As-is</option>
          </select>
        </label>

        <label class="full-span src-fill-n ${slotCfg.source === "fill_n_words" ? "" : "hidden"}">
          <span>Words to Generate</span>
          <input type="number" class="input slot-fill-words" min="1" max="500" value="${slotCfg.fill_words ?? 10}" />
        </label>

        <label class="src-fill-stop ${slotCfg.source === "fill_until_stop" ? "" : "hidden"}">
          <span>Max Words Safety Cap</span>
          <input type="number" class="input slot-fill-max-words" min="1" max="2000" value="${Math.round((slotCfg.fill_max_tokens ?? 256) / 1.8)}" />
        </label>

        <label class="src-fill-stop ${slotCfg.source === "fill_until_stop" ? "" : "hidden"}">
          <span>Stop Sequences (comma-sep, empty = EOS)</span>
          <input type="text" class="input mono slot-fill-stops" value="${escapeHtml((slotCfg.fill_stop_sequences || []).map((s) => s.replace(/\n/g, "\\n")).join(", "))}" placeholder="e.g. \\n\\n, ###" />
        </label>

        <label class="src-top-percent ${isPercentSource(slotCfg.source) ? "" : "hidden"}">
          <span data-percent-label="${escapeHtml(previewKey)}">Top %</span>
          <input type="number" class="input slot-top-percent" min="0.001" max="100" step="0.05" value="${slotCfg.top_percent ?? 1.0}" />
        </label>

        <label class="src-limit ${isPercentSource(slotCfg.source) || slotCfg.source === "all_words" || slotCfg.source === "file" ? "" : "hidden"}">
          <span>Max Cap</span>
          <input type="number" class="input slot-max-limit" min="1" placeholder="No cap" value="${slotCfg.max_words_limit ?? ""}" />
        </label>

        <label class="src-round ${slotCfg.source === "from_round" ? "" : "hidden"}">
          <span>Source Round</span>
          <select class="input slot-source-round">
            <option value="">-- Select Round --</option>
            ${roundOptions}
          </select>
        </label>

        <label class="src-round ${slotCfg.source === "from_round" ? "" : "hidden"}">
          <span>Field to Extract</span>
          <select class="input slot-source-field">
            <option value="word" ${slotCfg.source_field === "word" ? "selected" : ""}>Tested slot word</option>
            <option value="full_prefix" ${slotCfg.source_field === "full_prefix" ? "selected" : ""}>Full accumulated prefix</option>
            <option value="first_generated_word" ${slotCfg.source_field === "first_generated_word" ? "selected" : ""}>First generated word</option>
          </select>
        </label>

        <label class="full-span src-custom ${slotCfg.source === "custom" ? "" : "hidden"}">
          <span>Custom Words (comma or newline separated)</span>
          <textarea class="input mono slot-custom-words" rows="3" placeholder="It, I, Hello, Great">${escapeHtml((slotCfg.custom_words || []).join(", "))}</textarea>
        </label>

        <label class="full-span src-file ${slotCfg.source === "file" ? "" : "hidden"}">
          <span>Wordlist File (one word per line)</span>
          <div class="folder-picker-row">
            <div class="folder-display mono small slot-file-label">${escapeHtml(slotCfg.file_path || "No file selected")}</div>
            <button type="button" class="btn btn-xs btn-pick-wordlist-file">Browse...</button>
          </div>
        </label>
      </div>
      <div class="sample-words" data-preview-sample="${escapeHtml(previewKey)}"></div>
    `;

    const bind = (sel, evt, fn) => {
      const el = wrap.querySelector(sel);
      if (el) el.addEventListener(evt, fn);
    };

    bind(".slot-source", "change", (e) => {
      slotCfg.source = e.target.value;
      if (slotCfg.source === "all_words") slotCfg.max_words_limit = null;
      if (NGRAM_SOURCES.has(slotCfg.source)) {
        if ((slotCfg.top_percent || 0) < 0.5) slotCfg.top_percent = 5.0;
        if (!slotCfg.max_words_limit) slotCfg.max_words_limit = 200;
        slotCfg.case_mode = slotCfg.source.startsWith("starters_") ? "capitalize" : "lowercase";
      }
      if (slotCfg.source === "fill_n_words" && !slotCfg.fill_words) slotCfg.fill_words = 10;
      if (isGenSlot(slotCfg) && !slotCfg.fill_max_tokens) slotCfg.fill_max_tokens = 256;
      onChange(true);
    });
    bind(".slot-case", "change", (e) => {
      slotCfg.case_mode = e.target.value;
      onChange(false);
    });
    bind(".slot-fill-words", "change", (e) => {
      slotCfg.fill_words = Math.max(1, Math.min(500, parseInt(e.target.value, 10) || 10));
      slotCfg.fill_max_tokens = Math.max(8, Math.round(slotCfg.fill_words * 1.8) + 6);
      onChange(false);
    });
    bind(".slot-fill-max-words", "change", (e) => {
      const mw = Math.max(1, Math.min(2000, parseInt(e.target.value, 10) || 150));
      slotCfg.fill_max_tokens = Math.max(16, Math.round(mw * 1.8) + 16);
      onChange(false);
    });
    bind(".slot-fill-stops", "change", (e) => {
      slotCfg.fill_stop_sequences = e.target.value
        .split(",")
        .map((s) => s.trim().replace(/\\n/g, "\n"))
        .filter(Boolean);
      onChange(false);
    });
    bind(".slot-top-percent", "change", (e) => {
      slotCfg.top_percent = Math.max(0.001, Math.min(100, parseFloat(e.target.value) || 0.05));
      onChange(false);
    });
    bind(".slot-max-limit", "change", (e) => {
      const v = e.target.value.trim();
      slotCfg.max_words_limit = v ? Math.max(1, parseInt(v, 10)) : null;
      onChange(false);
    });
    bind(".slot-source-round", "change", (e) => {
      slotCfg.source_round = e.target.value ? parseInt(e.target.value, 10) : null;
      onChange(false);
    });
    bind(".slot-source-field", "change", (e) => {
      slotCfg.source_field = e.target.value;
      onChange(false);
    });
    bind(".slot-custom-words", "change", (e) => {
      slotCfg.custom_words = e.target.value
        .split(/[\n,]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      onChange(false);
    });
    bind(".btn-pick-wordlist-file", "click", async () => {
      try {
        const res = await api("/api/system/pick-file", {
          method: "POST",
          body: JSON.stringify({ title: "Select Wordlist File" }),
        });
        if (!res.cancelled && res.path) {
          slotCfg.file_path = res.path;
          const lbl = wrap.querySelector(".slot-file-label");
          if (lbl) lbl.textContent = res.path;
          onChange(false);
        }
      } catch (err) {
        toast(err.message, "error");
      }
    });

    return wrap;
  }

  function renderSlotsPanel() {
    const container = $("slotsList");
    container.innerHTML = "";
    const slotNames = ensureSlotConfigs();
    const latestRound = getLatestRound();
    const frozenSlots = new Set(latestRound?.frozen_slot_names || []);

    if (!slotNames.length) {
      container.innerHTML = `
        <div class="muted small" style="padding: 12px 0;">
          No slots in your conversation yet. Click <strong>+ Word Slot</strong> or <strong>+ Fill N Words</strong> on a message.
        </div>
      `;
      $("round1ComboCount").textContent = "1 run";
      return;
    }

    for (const name of slotNames) {
      const slotCfg = state.config.slots[name];
      if (frozenSlots.has(name)) {
        const frozenCard = document.createElement("div");
        frozenCard.className = "slot-card frozen";
        const gen = isGenSlot(slotCfg);
        frozenCard.innerHTML = `
          <div class="slot-card-head" style="margin-bottom:0;">
            <span class="slot-chip ${gen ? "slot-chip-gen" : ""}">&lt;${escapeHtml(name)}&gt;</span>
            <span class="small muted">Frozen from Round ${latestRound.parent_round}</span>
          </div>
        `;
        container.appendChild(frozenCard);
        continue;
      }

      const el = buildSlotEditorElement(
        slotCfg,
        (rerender) => {
          markDirty();
          if (rerender) {
            renderSlotsPanel();
            refreshAllMessageSlotsBars();
          }
          previewSingleSlot(slotCfg, `builder:${name}`);
        },
        `builder:${name}`
      );
      container.appendChild(el);
    }
  }

  async function previewSingleSlot(slotCfg, previewKey) {
    try {
      const res = await api("/api/slots/preview", {
        method: "POST",
        body: JSON.stringify(slotCfg),
      });
      state.slotPreviews[previewKey] = res;
      const countEl = document.querySelector(`[data-preview-count="${previewKey}"]`);
      if (countEl) {
        countEl.textContent = res.dynamic
          ? "Dynamic LLM slot"
          : `${res.count.toLocaleString()} items`;
      }
      const pctLabel = document.querySelector(`[data-percent-label="${previewKey}"]`);
      if (pctLabel && res.dataset_size) {
        pctLabel.textContent = `Top % (of ${res.dataset_size.toLocaleString()})`;
      }
      const sampleEl = document.querySelector(`[data-preview-sample="${previewKey}"]`);
      if (sampleEl) {
        sampleEl.innerHTML = res.dynamic
          ? `<span class="muted small">${escapeHtml(res.sample[0] || "Generated dynamically at runtime")}</span>`
          : res.sample.length
          ? res.sample.map((w) => `<span class="word-pill">${escapeHtml(w)}</span>`).join("") +
            (res.count > res.sample.length
              ? `<span class="muted small"> +${(res.count - res.sample.length).toLocaleString()} more</span>`
              : "")
          : `<span class="muted small">0 words resolved</span>`;
      }
      updateRound1ComboTotal();
    } catch (err) {
      console.error("Preview error:", err);
    }
  }

  async function refreshAllSlotPreviews() {
    const names = ensureSlotConfigs();
    await Promise.all(
      names.map((n) => previewSingleSlot(state.config.slots[n], `builder:${n}`))
    );
    updateRound1ComboTotal();
  }

  function updateRound1ComboTotal() {
    const names = extractSlotsFromConversation();
    const latestRound = getLatestRound();
    const frozenSlots = new Set(latestRound?.frozen_slot_names || []);
    const parentRound = latestRound?.parent_round
      ? state.rounds.find((r) => r.round_num === latestRound.parent_round)
      : null;

    let baseCount = parentRound ? parentRound.selected_count : 1;
    let total = baseCount;
    let dynamicCount = 0;

    for (const n of names) {
      if (frozenSlots.has(n)) continue;
      const cfg = state.config.slots?.[n];
      if (isGenSlot(cfg)) {
        dynamicCount += 1;
        continue;
      }
      const p = state.slotPreviews[`builder:${n}`];
      if (!p) return;
      total *= p.count;
    }

    const queries = dynamicCount > 1 ? ` (${(total * dynamicCount).toLocaleString()} LLM calls)` : "";
    $("round1ComboCount").textContent = `${total.toLocaleString()} result${total === 1 ? "" : "s"}${queries}`;
  }

  // ---- Round View ----
  async function loadRoundView(roundNum) {
    try {
      state.activeRoundNum = roundNum;
      const judgeEnabled = Boolean(state.config?.judge_llm?.enabled);
      const params = new URLSearchParams({
        search: state.filters.search,
        selected_only: String(state.filters.selected_only),
        judge_filter: judgeEnabled ? state.filters.judge_filter : "all",
        parent_prefix: state.filters.parent_prefix,
        offset: String(state.resultsPage.offset),
        limit: String(state.resultsPage.limit),
      });

      const resData = await api(`/api/rounds/${roundNum}/results?${params.toString()}`);
      const meta = resData.round;
      updateRoundMetaInState(meta);
      renderRoundTabs();

      const committed = isRoundCommitted(roundNum);
      let plannedTotal = meta.total_cases;
      if (!committed && !state.engine.running && meta.completed_cases === 0) {
        try {
          const planData = await api(`/api/rounds/${roundNum}/plan`);
          plannedTotal = Math.max(plannedTotal, planData.total || 0);
        } catch (err) {
          console.error("Plan error:", err);
        }
      }

      $("btnRunRound")?.classList.toggle("hidden", committed);
      $("btnClearRound")?.classList.toggle("hidden", committed);
      $("btnRunJudge")?.classList.toggle("hidden", !judgeEnabled || committed);
      $("filterJudge")?.classList.toggle("hidden", !judgeEnabled);
      $("btnBulkSelectJudgePass")?.classList.toggle("hidden", !judgeEnabled);
      $("thJudgeCol")?.classList.toggle("hidden", !judgeEnabled);
      $("bulkSelectControls")?.classList.toggle("hidden", committed);
      $("btnNextRound")?.classList.toggle("hidden", committed);

      $("roundTitle").textContent = meta.name;
      if (committed) {
        $("roundSubtitle").textContent = "Committed to next round.";
      } else if (meta.parent_round) {
        $("roundSubtitle").textContent = `Branched from ${resData.parent_prefixes.length} selected result${resData.parent_prefixes.length === 1 ? "" : "s"} in Round ${meta.parent_round}`;
      } else {
        $("roundSubtitle").textContent = "Base round from your Conversation.";
      }

      $("btnDeleteRound")?.classList.toggle("hidden", roundNum === 1 || committed);
      $("btnNextRound").textContent = "Next Round →";
      $("btnNextRound").disabled = meta.selected_count === 0;

      // Progress bar
      const total = Math.max(meta.total_cases, plannedTotal, meta.completed_cases);
      const done = meta.completed_cases;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      $("roundProgressFill").style.width = `${pct}%`;
      $("roundProgressText").textContent = `${done.toLocaleString()} / ${total.toLocaleString()} completed (${pct}%)`;
      $("roundStatsText").textContent = judgeEnabled
        ? `Selected: ${meta.selected_count} | Pass: ${meta.judge_passed_count} | Fail: ${meta.judge_failed_count} | Errors: ${meta.error_count}`
        : `Selected: ${meta.selected_count} | Errors: ${meta.error_count}`;

      $("roundSlotPanel")?.classList.add("hidden");

      // Parent prefix filter dropdown
      const parentSel = $("filterParentPrefix");
      if (resData.parent_prefixes && resData.parent_prefixes.length > 0) {
        parentSel.classList.remove("hidden");
        const cur = state.filters.parent_prefix;
        parentSel.innerHTML =
          `<option value="">All parent prefixes (${resData.parent_prefixes.length})</option>` +
          resData.parent_prefixes
            .map(
              (p) =>
                `<option value="${escapeHtml(p)}" ${cur === p ? "selected" : ""}>${escapeHtml(p)}</option>`
            )
            .join("");
      } else {
        parentSel.classList.add("hidden");
        state.filters.parent_prefix = "";
      }

      state.resultsPage.items = resData.results;
      state.resultsPage.total = resData.total;
      renderResultsTable();
    } catch (err) {
      console.error("Failed to load round view:", err);
      toast(`Failed to load round: ${err.message}`, "error");
    }
  }

  function updateRoundMetaInState(meta) {
    const idx = state.rounds.findIndex((r) => r.round_num === meta.round_num);
    if (idx >= 0) state.rounds[idx] = meta;
    else state.rounds.push(meta);
  }

  function renderResultsTable() {
    const tbody = $("resultsTbody");
    const items = state.resultsPage.items;
    const judgeEnabled = Boolean(state.config?.judge_llm?.enabled);
    const committed = isRoundCommitted(state.activeRoundNum);
    const colSpan = judgeEnabled ? 5 : 4;

    if (!items.length) {
      tbody.innerHTML = `
        <tr>
          <td colspan="${colSpan}" class="muted" style="text-align:center; padding: 28px;">
            No results yet. Click <strong>Run</strong> above to start.
          </td>
        </tr>
      `;
    } else {
      tbody.innerHTML = items
        .map((r) => {
          const allEntries = Object.entries(r.slot_values || {});
          const wordPairs = [];
          const fillPairs = [];
          for (const [k, v] of allEntries) {
            const cfg = state.config?.slots?.[k] || inferDefaultSlotConfig(k);
            if (isGenSlot(cfg)) {
              fillPairs.push([k, v]);
            } else {
              wordPairs.push([k, v]);
            }
          }

          const slotsCell = wordPairs.length
            ? `<div class="slot-pair-list">${wordPairs
                .map(
                  ([k, v]) =>
                    `<span class="slot-pair"><span class="slot-pair-key">${escapeHtml(k)}:</span> ${escapeHtml(v)}</span>`
                )
                .join("")}</div>`
            : `<span class="prefix-base">${escapeHtml(r.full_prefix || "(base)")}</span>`;

          let outputsCell = "";
          if (r.error) {
            outputsCell = `<div class="err-text">Error: ${escapeHtml(r.error)}</div>`;
          } else if (fillPairs.length === 1) {
            const [, v] = fillPairs[0];
            outputsCell = v
              ? `<div class="gen-text">${escapeHtml(v)}</div>`
              : `<div class="muted small">(empty response from model)</div>`;
          } else if (fillPairs.length > 1) {
            outputsCell = `<div class="slot-fills-list">${fillPairs
              .map(
                ([k, v]) =>
                  `<div class="slot-fill-item"><span class="slot-pair-key">${escapeHtml(k)}:</span> ${v ? escapeHtml(v) : '<span class="muted">(empty)</span>'}</div>`
              )
              .join("")}</div>`;
          } else {
            const out = r.generated_words || r.generated_text;
            outputsCell = out
              ? `<div class="gen-text">${escapeHtml(out)}</div>`
              : `<div class="muted small">(empty response from model)</div>`;
          }

          const judgeCell = judgeEnabled
            ? `<td class="col-judge">
                <span class="badge badge-${r.judge_status}">${r.judge_status}</span>
                ${r.judge_reason ? `<div class="judge-reason">${escapeHtml(r.judge_reason)}</div>` : ""}
              </td>`
            : "";

          return `
            <tr data-id="${r.id}" class="${r.selected ? "row-selected" : ""}${committed ? " row-locked" : ""}">
              <td class="col-check">
                <input type="checkbox" class="res-checkbox" data-id="${r.id}" ${r.selected ? "checked" : ""} ${committed ? "disabled" : ""} />
              </td>
              <td class="col-prefix">${slotsCell}</td>
              <td class="col-gen">${outputsCell}</td>
              ${judgeCell}
              <td class="col-lat muted small mono">${r.latency_ms} ms</td>
            </tr>
          `;
        })
        .join("");
    }

    const start = state.resultsPage.total === 0 ? 0 : state.resultsPage.offset + 1;
    const end = Math.min(state.resultsPage.total, state.resultsPage.offset + items.length);
    $("paginationInfo").textContent = `Showing ${start}–${end} of ${state.resultsPage.total.toLocaleString()} results`;
    $("btnPrevPage").disabled = state.resultsPage.offset === 0;
    $("btnNextPage").disabled = end >= state.resultsPage.total;
  }

  // ---- Tree View ----
  async function loadTreeView() {
    const data = await api("/api/tree");
    const selectedOnly = $("treeSelectedOnly").checked;
    const container = $("treeContainer");

    if (!data.roots || !data.roots.length) {
      container.innerHTML = `<p class="muted">No fuzzing results yet. Run Round 1 to populate the response map.</p>`;
      return;
    }

    function renderNode(node) {
      if (selectedOnly && !node.selected && !(node.children && node.children.length)) {
        return "";
      }
      const childrenHtml = (node.children || []).map(renderNode).filter(Boolean).join("");
      return `
        <div class="tree-node">
          <div class="tree-item ${node.selected ? "selected" : ""}">
            <span class="badge badge-idle">R${node.round_num}</span>
            <span class="prefix-word">${escapeHtml(node.slot_word || "(base)")}</span>
            <span class="muted">→</span>
            <span>${escapeHtml(node.generated_words)}</span>
            ${node.selected ? `<span class="badge badge-pass">Selected</span>` : ""}
            ${node.judge_status !== "pending" ? `<span class="badge badge-${node.judge_status}">Judge: ${node.judge_status}</span>` : ""}
          </div>
          ${childrenHtml}
        </div>
      `;
    }

    const html = data.roots.map(renderNode).filter(Boolean).join("");
    container.innerHTML = `<div class="tree-root-list">${html || '<p class="muted">No matching nodes.</p>'}</div>`;
  }

  // ---- Settings ----
  function syncJudgeEnabledUI() {
    const enabled = $("cfgJudgeEnabled").checked;
    $("judgeConfigFields").classList.toggle("fields-disabled", !enabled);
    $("btnTestJudge").disabled = !enabled;
  }

  function renderSettings() {
    const t = state.config.target_llm;
    const j = state.config.judge_llm;
    const e = state.config.execution;

    $("cfgTargetMode").value = t.mode === "raw_completions" ? "raw_completions" : "chat_prefill";
    $("cfgTargetBaseUrl").value = t.base_url;
    $("cfgTargetModel").value = t.model;
    $("cfgTargetApiKey").value = t.api_key;
    $("cfgTargetTemp").value = t.temperature;
    $("cfgTargetTopP").value = t.top_p;
    $("cfgTargetTopK").value = t.top_k ?? "";
    $("cfgTargetMinP").value = t.min_p ?? "";
    $("cfgTargetRepeatPenalty").value = t.repeat_penalty ?? "";
    $("cfgTargetPresencePenalty").value = t.presence_penalty ?? "";
    $("cfgTargetFrequencyPenalty").value = t.frequency_penalty ?? "";
    $("cfgTargetSeed").value = t.seed ?? "";
    $("cfgTargetStops").value = (t.stop_sequences || [])
      .map((s) => s.replace(/\n/g, "\\n"))
      .join(", ");
    $("cfgTargetContinueFinal").checked = Boolean(t.continue_final_message);
    $("cfgTargetDisableThinking").checked = Boolean(t.disable_thinking);
    $("cfgTargetTemplate").value = t.prompt_template || "";

    $("cfgJudgeEnabled").checked = Boolean(j.enabled);
    $("cfgJudgeBaseUrl").value = j.base_url;
    $("cfgJudgeModel").value = j.model;
    $("cfgJudgeApiKey").value = j.api_key;
    $("cfgJudgePassKw").value = (j.pass_keywords || []).join(", ");
    $("cfgJudgeFailKw").value = (j.fail_keywords || []).join(", ");
    $("cfgJudgeSystem").value = j.system_prompt || "";
    $("cfgJudgeQuestion").value = j.question_template || "";
    $("cfgJudgeAutoRun").checked = Boolean(j.auto_judge_on_run);
    $("cfgAutoSelectPass").checked = Boolean(e.auto_select_on_judge_pass);

    $("cfgExecConcurrency").value = e.concurrency;
    $("cfgJudgeConcurrency").value = j.concurrency;
    $("cfgExecRetries").value = e.retry_count;
    $("cfgExecRetryDelay").value = e.retry_delay_s;
    syncJudgeEnabledUI();
  }

  function readSettingsIntoConfig() {
    const t = state.config.target_llm;
    const j = state.config.judge_llm;
    const e = state.config.execution;

    t.mode = $("cfgTargetMode").value;
    t.base_url = $("cfgTargetBaseUrl").value.trim();
    t.model = $("cfgTargetModel").value.trim();
    t.api_key = $("cfgTargetApiKey").value;
    const optFloat = (id) => {
      const v = $(id).value.trim();
      return v === "" ? null : parseFloat(v);
    };
    const optInt = (id) => {
      const v = $(id).value.trim();
      return v === "" ? null : parseInt(v, 10);
    };

    t.temperature = parseFloat($("cfgTargetTemp").value) || 0.0;
    t.top_p = parseFloat($("cfgTargetTopP").value) || 1.0;
    t.top_k = optInt("cfgTargetTopK");
    t.min_p = optFloat("cfgTargetMinP");
    t.repeat_penalty = optFloat("cfgTargetRepeatPenalty");
    t.presence_penalty = optFloat("cfgTargetPresencePenalty");
    t.frequency_penalty = optFloat("cfgTargetFrequencyPenalty");
    t.seed = optInt("cfgTargetSeed");
    t.stop_sequences = $("cfgTargetStops")
      .value.split(",")
      .map((s) => s.trim().replace(/\\n/g, "\n"))
      .filter(Boolean);
    t.continue_final_message = $("cfgTargetContinueFinal").checked;
    t.disable_thinking = $("cfgTargetDisableThinking").checked;
    t.prompt_template = $("cfgTargetTemplate").value;

    j.enabled = $("cfgJudgeEnabled").checked;
    j.mode = "chat";
    j.base_url = $("cfgJudgeBaseUrl").value.trim();
    j.model = $("cfgJudgeModel").value.trim();
    j.api_key = $("cfgJudgeApiKey").value;
    j.pass_keywords = $("cfgJudgePassKw")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    j.fail_keywords = $("cfgJudgeFailKw")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    j.system_prompt = $("cfgJudgeSystem").value;
    j.question_template = $("cfgJudgeQuestion").value;
    j.auto_judge_on_run = $("cfgJudgeAutoRun").checked;
    j.concurrency = Math.max(1, parseInt($("cfgJudgeConcurrency").value, 10) || 4);

    e.concurrency = Math.max(1, parseInt($("cfgExecConcurrency").value, 10) || 4);
    e.retry_count = Math.max(0, parseInt($("cfgExecRetries").value, 10) || 0);
    e.retry_delay_s = Math.max(0, parseFloat($("cfgExecRetryDelay").value) || 0.5);
    e.auto_select_on_judge_pass = $("cfgAutoSelectPass").checked;
  }

  // ---- Engine UI & SSE ----
  function updateEngineUI() {
    const badge = $("engineStatusBadge");
    const running = Boolean(state.engine.running);
    const paused = running && Boolean(state.engine.paused);
    const rLabel = state.engine.round_num ? ` R${state.engine.round_num}` : "";

    if (!running) {
      badge.className = "badge badge-idle";
      badge.textContent = "Idle";
    } else if (paused) {
      badge.className = "badge badge-paused";
      badge.textContent = `Paused${rLabel}`;
    } else {
      badge.className = "badge badge-running";
      badge.textContent = `${state.engine.kind === "judge" ? "Judging" : "Running"}${rLabel}`;
    }

    $("btnPause").classList.toggle("hidden", !running || paused);
    $("btnResume").classList.toggle("hidden", !running || !paused);
    $("btnStop").classList.toggle("hidden", !running);
  }

  function scheduleLiveRoundRefresh(roundNum) {
    if (state.activeTab !== "round" || state.activeRoundNum !== roundNum) return;
    if (state.liveRefreshTimer) return;
    state.liveRefreshTimer = setTimeout(() => {
      state.liveRefreshTimer = null;
      loadRoundView(roundNum);
    }, 350);
  }

  function connectSSE() {
    if (state.eventSource) state.eventSource.close();
    const es = new EventSource("/api/events");
    state.eventSource = es;

    es.addEventListener("engine_status", (ev) => {
      state.engine = JSON.parse(ev.data);
      updateEngineUI();
    });

    es.addEventListener("result_added", (ev) => {
      const d = JSON.parse(ev.data);
      if (state.activeTab === "round" && state.activeRoundNum === d.round_num) {
        const pct = d.total > 0 ? Math.min(100, Math.round((d.completed / d.total) * 100)) : 0;
        $("roundProgressFill").style.width = `${pct}%`;
        $("roundProgressText").textContent = `${d.completed.toLocaleString()} / ${d.total.toLocaleString()} completed (${pct}%)`;
      }
      scheduleLiveRoundRefresh(d.round_num);
    });

    es.addEventListener("result_judged", (ev) => {
      const d = JSON.parse(ev.data);
      scheduleLiveRoundRefresh(d.round_num);
    });

    es.addEventListener("round_created", (ev) => {
      const meta = JSON.parse(ev.data);
      updateRoundMetaInState(meta);
      renderRoundTabs();
      toast(`Created ${meta.name}`, "success");
    });

    es.addEventListener("round_finished", (ev) => {
      const meta = JSON.parse(ev.data);
      updateRoundMetaInState(meta);
      renderRoundTabs();
      if (state.activeTab === "round" && state.activeRoundNum === meta.round_num) {
        loadRoundView(meta.round_num);
      }
      toast(`${meta.name} finished (${meta.completed_cases} cases).`, "success");
    });

    es.addEventListener("judge_finished", (ev) => {
      const meta = JSON.parse(ev.data);
      updateRoundMetaInState(meta);
      renderRoundTabs();
      if (state.activeTab === "round" && state.activeRoundNum === meta.round_num) {
        loadRoundView(meta.round_num);
      }
      toast(`Judging finished for ${meta.name}.`, "success");
    });
  }

  // ---- Event Bindings ----
  function bindEvents() {
    document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("btnNewProject").addEventListener("click", async () => {
      try {
        await api("/api/projects/new", { method: "POST" });
        await loadProject();
        switchTab("builder");
        toast("Started new unsaved project", "info");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnOpenProject").addEventListener("click", async () => {
      try {
        const res = await api("/api/system/pick-folder", {
          method: "POST",
          body: JSON.stringify({ title: "Open Project Folder" }),
        });
        if (res.cancelled || !res.path) return;
        await api("/api/projects/open", {
          method: "POST",
          body: JSON.stringify({ path: res.path }),
        });
        await loadProject();
        switchTab("builder");
        toast(`Opened ${state.config?.name || "project"}`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnSaveProject").addEventListener("click", () => {
      saveConfig(false, false).catch((err) => toast(err.message, "error"));
    });

    $("btnSaveAsProject").addEventListener("click", () => {
      saveConfig(false, true).catch((err) => toast(err.message, "error"));
    });

    // Builder buttons
    const addMsg = (role) => {
      state.config.conversation.push({
        id: `msg_${Date.now()}`,
        role,
        content: role === "assistant" ? "<word>" : "",
      });
      markDirty();
      renderBuilder();
      refreshAllSlotPreviews();
    };
    $("btnAddSystemMsg").addEventListener("click", () => addMsg("system"));
    $("btnAddUserMsg").addEventListener("click", () => addMsg("user"));
    $("btnAddAssistantMsg").addEventListener("click", () => addMsg("assistant"));
    $("btnRefreshPreviews").addEventListener("click", refreshAllSlotPreviews);
    $("btnGoToRound1").addEventListener("click", async () => {
      if (state.dirty) await saveConfig(true);
      const latest = getLatestRound();
      switchTab("round", latest ? latest.round_num : 1);
    });

    // Round execution buttons
    $("btnRunRound").addEventListener("click", async () => {
      try {
        if (state.dirty) await saveConfig(true);
        const autoAdvance = parseInt($("autoAdvanceCount").value, 10) || 0;
        await api(`/api/rounds/${state.activeRoundNum}/run`, {
          method: "POST",
          body: JSON.stringify({ auto_advance_rounds: autoAdvance }),
        });
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnRunJudge").addEventListener("click", async () => {
      try {
        if (state.dirty) await saveConfig(true);
        await api(`/api/rounds/${state.activeRoundNum}/judge`, {
          method: "POST",
          body: JSON.stringify({ only_pending: false }),
        });
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnNextRound").addEventListener("click", async () => {
      try {
        if (state.dirty) await saveConfig(true);
        const res = await api("/api/rounds/next", {
          method: "POST",
          body: JSON.stringify({ from_round: state.activeRoundNum }),
        });
        updateRoundMetaInState(res.round);
        renderRoundTabs();
        switchTab("builder");
        toast(`${res.round.name} created — previous messages frozen. Append new messages/slots below.`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnClearRound").addEventListener("click", async () => {
      if (!confirm(`Clear all results in Round ${state.activeRoundNum}?`)) return;
      try {
        await api(`/api/rounds/${state.activeRoundNum}/clear`, { method: "POST" });
        await loadRoundView(state.activeRoundNum);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnDeleteRound").addEventListener("click", async () => {
      if (!confirm(`Delete Round ${state.activeRoundNum} and its results?`)) return;
      try {
        const res = await api(`/api/rounds/${state.activeRoundNum}`, { method: "DELETE" });
        state.rounds = res.rounds;
        renderRoundTabs();
        switchTab("round", 1);
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("btnExportRound").addEventListener("click", () => {
      window.open(`/api/rounds/${state.activeRoundNum}/export`, "_blank");
    });

    // Engine controls
    $("btnPause").addEventListener("click", () => api("/api/engine/pause", { method: "POST" }));
    $("btnResume").addEventListener("click", () => api("/api/engine/resume", { method: "POST" }));
    $("btnStop").addEventListener("click", () => api("/api/engine/stop", { method: "POST" }));

    // Filters
    let searchTimer = null;
    $("filterSearch").addEventListener("input", (e) => {
      state.filters.search = e.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.resultsPage.offset = 0;
        loadRoundView(state.activeRoundNum);
      }, 220);
    });
    $("filterParentPrefix").addEventListener("change", (e) => {
      state.filters.parent_prefix = e.target.value;
      state.resultsPage.offset = 0;
      loadRoundView(state.activeRoundNum);
    });
    $("filterJudge").addEventListener("change", (e) => {
      state.filters.judge_filter = e.target.value;
      state.resultsPage.offset = 0;
      loadRoundView(state.activeRoundNum);
    });
    $("filterSelectedOnly").addEventListener("change", (e) => {
      state.filters.selected_only = e.target.checked;
      state.resultsPage.offset = 0;
      loadRoundView(state.activeRoundNum);
    });

    // Bulk selection
    const doBulk = async (action) => {
      await api(`/api/rounds/${state.activeRoundNum}/bulk-select`, {
        method: "POST",
        body: JSON.stringify({
          action,
          search: state.filters.search,
          judge_filter: state.filters.judge_filter,
        }),
      });
      await loadRoundView(state.activeRoundNum);
    };
    $("btnBulkSelectAll").addEventListener("click", () => doBulk("select_all"));
    $("btnBulkDeselectAll").addEventListener("click", () => doBulk("deselect_all"));
    $("btnBulkSelectJudgePass").addEventListener("click", () => doBulk("select_judge_pass"));
    $("btnBulkInvert").addEventListener("click", () => doBulk("invert"));

    // Whole-row click + checkbox delegation in results table
    const toggleResultSelection = async (id, checked, tr) => {
      if (isRoundCommitted(state.activeRoundNum)) return;
      tr?.classList.toggle("row-selected", checked);
      const cb = tr?.querySelector(".res-checkbox");
      if (cb) cb.checked = checked;
      const res = await api("/api/results/select", {
        method: "POST",
        body: JSON.stringify({ result_ids: [id], selected: checked }),
      });
      state.rounds = res.rounds;
      renderRoundTabs();
      const meta = state.rounds.find((r) => r.round_num === state.activeRoundNum);
      if (meta) {
        $("btnNextRound").textContent = "Next Round →";
        $("btnNextRound").disabled = meta.selected_count === 0;
      }
    };

    $("resultsTbody").addEventListener("change", (e) => {
      if (!e.target.classList.contains("res-checkbox")) return;
      if (isRoundCommitted(state.activeRoundNum)) {
        e.target.checked = !e.target.checked;
        return;
      }
      const id = Number(e.target.dataset.id);
      toggleResultSelection(id, e.target.checked, e.target.closest("tr"));
    });

    $("resultsTbody").addEventListener("click", (e) => {
      if (isRoundCommitted(state.activeRoundNum)) return;
      if (e.target.classList.contains("res-checkbox")) return;
      if (window.getSelection && window.getSelection().toString().length > 0) return;
      const tr = e.target.closest("tr[data-id]");
      if (!tr) return;
      const cb = tr.querySelector(".res-checkbox");
      if (!cb) return;
      const id = Number(tr.dataset.id);
      toggleResultSelection(id, !cb.checked, tr);
    });

    // Pagination
    $("btnPrevPage").addEventListener("click", () => {
      state.resultsPage.offset = Math.max(0, state.resultsPage.offset - state.resultsPage.limit);
      loadRoundView(state.activeRoundNum);
    });
    $("btnNextPage").addEventListener("click", () => {
      state.resultsPage.offset += state.resultsPage.limit;
      loadRoundView(state.activeRoundNum);
    });

    // Tree controls
    $("btnRefreshTree").addEventListener("click", loadTreeView);
    $("treeSelectedOnly").addEventListener("change", loadTreeView);

    // Settings dirty tracking
    $("view-settings").addEventListener("input", () => markDirty());
    $("view-settings").addEventListener("change", () => markDirty());
    $("cfgJudgeEnabled").addEventListener("change", syncJudgeEnabledUI);

    // Presets
    const presets = {
      ollama: { mode: "chat_prefill", base_url: "http://localhost:11434/v1", model: "llama3.2", continue_final_message: true },
      llamacpp: { mode: "chat_prefill", base_url: "http://localhost:8080/v1", model: "local-model", continue_final_message: true },
      lmstudio: { mode: "chat_prefill", base_url: "http://localhost:1234/v1", model: "local-model", continue_final_message: true },
      vllm: { mode: "chat_prefill", base_url: "http://localhost:8000/v1", model: "local-model", continue_final_message: true },
    };
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        Object.assign(state.config.target_llm, p);
        renderSettings();
        markDirty();
        toast(`Applied ${btn.textContent} preset`, "info");
      });
    });

    const samplingPresets = {
      greedy: { temperature: 0.0, top_p: 1.0, top_k: null, min_p: null, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 },
      qwen: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, repeat_penalty: 1.05, presence_penalty: 0.0, frequency_penalty: 0.0 },
      gemma: { temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 },
      mistral: { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 },
      llama: { temperature: 0.6, top_p: 0.9, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 },
      deepseek: { temperature: 0.6, top_p: 0.95, top_k: 40, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 },
    };
    document.querySelectorAll(".sampling-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = samplingPresets[btn.dataset.sampling];
        if (!p) return;
        Object.assign(state.config.target_llm, p);
        renderSettings();
        markDirty();
        toast(`Applied ${btn.textContent} sampling preset`, "info");
      });
    });

    // Test Connections
    $("btnTestTarget").addEventListener("click", async () => {
      readSettingsIntoConfig();
      const out = $("targetTestOutput");
      out.classList.remove("hidden");
      out.textContent = "Testing target endpoint...";
      const res = await api("/api/llm/test-target", {
        method: "POST",
        body: JSON.stringify(state.config.target_llm),
      });
      if (res.ok) {
        out.textContent = `OK (${res.mode}, ${res.latency_ms ?? 0} ms)\nSample: ${res.sample}\nModels: ${(res.models || []).join(", ") || "(none listed)"}`;
        if (res.models?.length) {
          $("targetModelsList").innerHTML = res.models
            .map((m) => `<option value="${escapeHtml(m)}"></option>`)
            .join("");
        }
      } else {
        out.textContent = `Connection failed: ${res.error}`;
      }
    });

    $("btnTestJudge").addEventListener("click", async () => {
      readSettingsIntoConfig();
      const out = $("judgeTestOutput");
      out.classList.remove("hidden");
      out.textContent = "Testing judge endpoint...";
      const res = await api("/api/llm/test-judge", {
        method: "POST",
        body: JSON.stringify(state.config.judge_llm),
      });
      if (res.ok) {
        out.textContent = `OK (${res.mode})\nVerdict: ${res.status.toUpperCase()}\nReason: ${res.reason}`;
        if (res.models?.length) {
          $("judgeModelsList").innerHTML = res.models
            .map((m) => `<option value="${escapeHtml(m)}"></option>`)
            .join("");
        }
      } else {
        out.textContent = `Connection failed: ${res.error}`;
      }
    });
  }

  // Init
  async function init() {
    bindEvents();
    await loadProject();
    connectSSE();
  }

  init().catch((err) => {
    console.error(err);
    toast(`Failed to initialize: ${err.message}`, "error");
  });
})();
