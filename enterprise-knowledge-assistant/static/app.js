/* Knowledge Assistant front end — plain JS, no build step. */
(() => {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const icon = (id, cls = "i") => `<svg class="${cls}"><use href="#i-${id}"/></svg>`;
  const LOGO = `<svg viewBox="0 0 32 32"><path d="M16 4.5c1 6.6 4.9 10.5 11.5 11.5-6.6 1-10.5 4.9-11.5 11.5-1-6.6-4.9-10.5-11.5-11.5 6.6-1 10.5-4.9 11.5-11.5z"/></svg>`;

  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
  };

  async function api(path, opts = {}) {
    const init = { ...opts, headers: { ...(opts.headers || {}) } };
    if (opts.json !== undefined) {
      init.body = JSON.stringify(opts.json);
      init.headers["Content-Type"] = "application/json";
    }
    let res;
    try { res = await fetch(path, init); } catch {
      throw new Error("Can't reach the server. Is `python app.py` still running?");
    }
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const d = data && data.detail;
      throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `Request failed (${res.status})`);
    }
    return data;
  }

  function relTime(iso) {
    if (!iso) return "";
    const t = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z").getTime();
    const s = Math.max(0, (Date.now() - t) / 1000);
    if (s < 60) return "just now";
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    if (s < 86400 * 7) return `${Math.floor(s / 86400)} d ago`;
    return new Date(t).toLocaleDateString();
  }

  const HUES = {
    "Policy & Compliance": 250, "Human Resources": 330, "Finance & Accounting": 145,
    "Legal & Contracts": 25, "Technical & Engineering": 205, "Product & Sales": 280,
    "Operations": 45, "Research & Reports": 175, "Other": 220,
  };
  const hue = (c) => HUES[c] ?? [...(c || "")].reduce((h, ch) => (h * 31 + ch.charCodeAt(0)) % 360, 7);

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind === "err" ? "err" : ""}`;
    el.innerHTML = `${icon(kind === "err" ? "alert" : "check")}<div>${esc(msg)}</div>`;
    $("#toasts").append(el);
    setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .3s"; }, 4200);
    setTimeout(() => el.remove(), 4600);
  }

  // ------------------------------------------------------------------ state
  const state = {
    status: null,
    conversations: [],
    activeId: null,
    documents: [],
    scope: { categories: new Set(store.get("scope.categories", [])), docs: new Set(store.get("scope.docs", [])) },
    rerank: store.get("scope.rerank", true),
    strict: store.get("scope.strict", false),
    busy: false,
  };
  const saveScope = () => {
    store.set("scope.categories", [...state.scope.categories]);
    store.set("scope.docs", [...state.scope.docs]);
    store.set("scope.rerank", state.rerank);
    store.set("scope.strict", state.strict);
  };

  // ------------------------------------------------------------------ theme
  function applyTheme(t) {
    if (t) document.documentElement.dataset.theme = t;
    else delete document.documentElement.dataset.theme;
  }
  function currentTheme() {
    return document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  applyTheme(store.get("theme", null) || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("#theme-toggle").addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    applyTheme(next); store.set("theme", next);
  });

  // ------------------------------------------------------------------ layout (drawers)
  const app = $("#app");
  if (store.get("panel.closed", false) || innerWidth <= 1180) app.classList.add("panel-closed");
  const closeDrawers = () => {
    app.classList.remove("sidebar-open");
    if (innerWidth <= 1180) app.classList.add("panel-closed");
  };
  $("#open-panel").addEventListener("click", () => {
    app.classList.toggle("panel-closed");
    store.set("panel.closed", app.classList.contains("panel-closed"));
  });
  $("#close-panel").addEventListener("click", () => { app.classList.add("panel-closed"); store.set("panel.closed", true); });
  $("#open-sidebar").addEventListener("click", () => app.classList.add("sidebar-open"));
  $("#scrim").addEventListener("click", closeDrawers);
  const openPanel = (tab = "library") => { app.classList.remove("panel-closed"); switchTab(tab); };

  function switchTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $("#tab-library").hidden = name !== "library";
    $("#tab-inspector").hidden = name !== "inspector";
  }
  $$(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

  // ------------------------------------------------------------------ status
  async function loadStatus() {
    try {
      state.status = await api("/api/status");
    } catch (e) { state.status = null; }
    const s = state.status;
    const el = $("#status");
    if (!s) {
      el.innerHTML = `<div class="status-row"><span class="dot bad"></span><span>Server unavailable</span></div>`;
      return;
    }
    el.innerHTML = `
      <div class="status-row"><span class="dot ${s.has_key ? "ok" : "bad"}"></span>
        <span>${s.has_key ? "Gemini connected" : "No GEMINI_API_KEY in .env"}</span></div>
      <div class="status-row muted"><span>Model</span><code>${esc(s.model)}</code></div>
      <div class="status-row muted">${s.documents} document${s.documents === 1 ? "" : "s"} · ${s.chunks} passages indexed</div>`;
  }

  // ------------------------------------------------------------------ conversations
  async function loadConversations() {
    state.conversations = await api("/api/conversations");
    renderConversations();
  }

  function renderConversations() {
    const list = $("#conv-list");
    if (!state.conversations.length) {
      list.innerHTML = `<div class="conv-empty">No conversations yet. Ask a question to start one.</div>`;
      return;
    }
    list.innerHTML = state.conversations.map((c) => `
      <div class="conv ${c.id === state.activeId ? "active" : ""}" data-id="${esc(c.id)}" tabindex="0">
        ${icon("chat")}
        <div class="conv-text">
          <span class="conv-title-text">${esc(c.title)}</span>
          <span class="conv-time">${esc(relTime(c.updated_at))}</span>
        </div>
        <button class="icon-btn danger" data-del="${esc(c.id)}" aria-label="Delete conversation">${icon("trash")}</button>
      </div>`).join("");
  }

  $("#conv-list").addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del]");
    if (del) {
      e.stopPropagation();
      if (!confirm("Delete this conversation?")) return;
      await api(`/api/conversations/${del.dataset.del}`, { method: "DELETE" });
      if (state.activeId === del.dataset.del) newChat();
      loadConversations();
      return;
    }
    const conv = e.target.closest(".conv");
    if (conv) { openConversation(conv.dataset.id); closeDrawers(); }
  });
  $("#conv-list").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.classList.contains("conv")) openConversation(e.target.dataset.id);
  });

  function newChat() {
    state.activeId = null;
    store.set("activeId", null);
    setUrl(null);
    $("#conv-title").textContent = "New conversation";
    renderConversations();
    renderEmpty();
    $("#question").focus();
  }
  $("#new-chat").addEventListener("click", () => { newChat(); closeDrawers(); });

  function setUrl(id) {
    try { history.replaceState(null, "", id ? `/?c=${encodeURIComponent(id)}` : "/"); } catch { /* ignore */ }
  }

  async function openConversation(id) {
    state.activeId = id;
    store.set("activeId", id);
    setUrl(id);
    const conv = state.conversations.find((c) => c.id === id);
    $("#conv-title").textContent = conv ? conv.title : "Conversation";
    renderConversations();
    const msgs = await api(`/api/conversations/${id}/messages`);
    const box = $("#messages");
    box.innerHTML = "";
    if (!msgs.length) { renderEmpty(); return; }
    for (const m of msgs) {
      box.append(m.role === "user" ? userMsg(m.content) : assistantMsg(m));
    }
    box.scrollTop = box.scrollHeight;
  }

  // ------------------------------------------------------------------ message rendering
  function citeChip(n, cites) {
    const c = cites.find((x) => String(x.number) === String(n));
    if (!c) return `[${esc(n)}]`;
    return `<button class="cite" data-n="${esc(n)}" type="button">${esc(n)}<span class="tip"><b>${esc(c.filename)} · page ${esc(c.page)}</b>“${esc(c.cited_text)}”</span></button>`;
  }

  function inline(text, cites) {
    let s = esc(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/\[(\d+)\]/g, (_, n) => citeChip(n, cites));
    return s;
  }

  function markdown(text, cites = []) {
    const out = [];
    let para = [];
    let list = null; // { tag, items: [] }
    const flushPara = () => { if (para.length) out.push(`<p>${para.map((l) => inline(l, cites)).join("<br>")}</p>`); para = []; };
    const flushList = () => {
      if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i, cites)}</li>`).join("")}</${list.tag}>`);
      list = null;
    };
    for (const raw of String(text || "").split("\n")) {
      const line = raw.replace(/\s+$/, "");
      const ul = line.match(/^\s*[-*•]\s+(.*)$/);
      const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
      const h = line.match(/^#{1,4}\s+(.*)$/);
      if (!line.trim()) { flushPara(); flushList(); continue; }
      if (ul || ol) {
        flushPara();
        const tag = ul ? "ul" : "ol";
        if (list && list.tag !== tag) flushList();
        if (!list) list = { tag, items: [] };
        list.items.push((ul || ol)[1]);
      } else if (h) {
        flushPara(); flushList();
        out.push(`<h4>${inline(h[1], cites)}</h4>`);
      } else if (list && /^\s{2,}/.test(raw)) {
        list.items[list.items.length - 1] += " " + line.trim();
      } else {
        flushList();
        para.push(line);
      }
    }
    flushPara(); flushList();
    return out.join("");
  }

  function userMsg(text) {
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `<div class="bubble">${esc(text)}</div>`;
    return el;
  }

  function sourcesHtml(cites) {
    if (!cites.length) return "";
    const VISIBLE = 3;
    const cards = cites.map((c, i) => `
      <div class="source" data-n="${esc(c.number)}" ${i >= VISIBLE ? "hidden" : ""}>
        <div class="source-num">${esc(c.number)}</div>
        <div style="min-width:0">
          <div class="source-head">${icon("file", "i i-sm")}<span class="name">${esc(c.filename)}</span><span class="page-pill">p. ${esc(c.page)}</span></div>
          <div class="source-quote">${esc(c.cited_text)}</div>
        </div>
      </div>`).join("");
    const more = cites.length > VISIBLE
      ? `<button class="sources-more" type="button">Show ${cites.length - VISIBLE} more source${cites.length - VISIBLE > 1 ? "s" : ""}</button>` : "";
    return `<div class="sources"><div class="sources-title">Sources</div>${cards}${more}</div>`;
  }

  function assistantMsg(m) {
    const cites = m.citations || [];
    const el = document.createElement("div");
    el.className = "msg assistant";
    const meta = [];
    if (m.search_query && m.search_query !== m.question) meta.push(`Searched for “${esc(m.search_query)}”`);
    if (m.model) meta.push(esc(m.model));
    if (m.elapsed_s !== undefined) meta.push(`${esc(m.elapsed_s)} s`);
    el.innerHTML = `
      <div class="avatar">${LOGO}</div>
      <div class="msg-body">
        <div class="answer">${markdown(m.content, cites)}</div>
        ${sourcesHtml(cites)}
        <div class="msg-meta">
          <button class="icon-btn copy" type="button" aria-label="Copy answer" title="Copy answer">${icon("copy")}</button>
          ${meta.map((x) => `<span>${x}</span>`).join("<span>·</span>")}
        </div>
      </div>`;
    el._plain = m.content;
    return el;
  }

  function typingMsg() {
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.innerHTML = `<div class="avatar">${LOGO}</div>
      <div class="msg-body"><div class="typing"><span class="dots"><i></i><i></i><i></i></span>
      <span class="typing-text">Searching your documents…</span></div></div>`;
    const steps = ["Reading the most relevant passages…", "Writing an answer with citations…"];
    let i = 0;
    el._timer = setInterval(() => {
      if (i < steps.length) $(".typing-text", el).textContent = steps[i++];
    }, 2200);
    return el;
  }

  function errorMsg(message, retry) {
    const el = document.createElement("div");
    el.className = "msg assistant";
    el.innerHTML = `<div class="avatar">${LOGO}</div><div class="msg-body">
      <div class="error-card">${icon("alert")}<div>${esc(message)}</div>
      <button class="btn btn-ghost btn-sm" type="button">Retry</button></div></div>`;
    $(".btn", el).addEventListener("click", () => { el.remove(); retry(); });
    return el;
  }

  // interactions inside messages: citation chips, "show more", copy
  $("#messages").addEventListener("click", async (e) => {
    const chip = e.target.closest(".cite");
    if (chip) {
      const msg = chip.closest(".msg");
      const card = $(`.source[data-n="${chip.dataset.n}"]`, msg);
      if (!card) return;
      if (card.hidden) { $$(".source", msg).forEach((s) => (s.hidden = false)); $(".sources-more", msg)?.remove(); }
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1400);
      return;
    }
    const more = e.target.closest(".sources-more");
    if (more) {
      $$(".source", more.closest(".sources")).forEach((s) => (s.hidden = false));
      more.remove();
      return;
    }
    const copy = e.target.closest(".copy");
    if (copy) {
      const text = copy.closest(".msg")._plain || copy.closest(".msg-body").innerText;
      try { await navigator.clipboard.writeText(text); toast("Answer copied"); } catch { toast("Couldn't copy", "err"); }
      return;
    }
    const sug = e.target.closest(".suggestion");
    if (sug) { ask(sug.dataset.q); return; }
    if (e.target.closest("[data-open-library]")) openPanel("library");
  });

  function renderEmpty() {
    const docs = state.documents;
    let body;
    if (!docs.length) {
      body = `
        <p>Upload your PDFs — policies, contracts, runbooks, reports — then ask questions in plain language.
           Every answer links back to the exact page it came from.</p>
        <button class="btn btn-primary" data-open-library type="button">${icon("upload")} Upload PDFs</button>`;
    } else {
      const sugg = [];
      for (const d of docs.slice(0, 2)) {
        sugg.push({ t: "Summarize", q: `Summarize the key points of ${d.filename}.` , d: d.filename });
      }
      const tags = [...new Set(docs.flatMap((d) => d.tags || []))].slice(0, 4);
      for (const t of tags.slice(0, 4 - sugg.length)) {
        sugg.push({ t: "Explore", q: `What do the documents say about ${t.toLowerCase()}?`, d: t });
      }
      body = `
        <p>Ask anything about your ${docs.length} document${docs.length === 1 ? "" : "s"}. Answers cite the exact passages they're based on.</p>
        <div class="suggestions">${sugg.map((s) => `
          <button class="suggestion" data-q="${esc(s.q)}" type="button"><b>${esc(s.t)}</b>${esc(s.q)}</button>`).join("")}
        </div>`;
    }
    $("#messages").innerHTML = `
      <div class="empty">
        <div class="empty-logo">${LOGO}</div>
        <h2>What would you like to know?</h2>
        ${body}
        <div class="features">
          <span class="feature">Hybrid search</span><span class="feature">Transformer reranking</span>
          <span class="feature">Page-level citations</span><span class="feature">Remembers the conversation</span>
        </div>
      </div>`;
  }

  // ------------------------------------------------------------------ asking
  const textarea = $("#question");
  const sendBtn = $("#send");
  const autosize = () => {
    textarea.style.height = "auto";
    textarea.style.height = Math.min(textarea.scrollHeight, 200) + "px";
    sendBtn.disabled = state.busy || !textarea.value.trim();
  };
  textarea.addEventListener("input", autosize);
  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = textarea.value.trim();
    if (!q || state.busy) return;
    textarea.value = "";
    autosize();
    ask(q);
  });

  async function ask(question) {
    if (state.busy) return;
    state.busy = true;
    sendBtn.disabled = true;
    const box = $("#messages");
    if ($(".empty", box)) box.innerHTML = "";
    box.append(userMsg(question));
    const typing = typingMsg();
    box.append(typing);
    box.scrollTop = box.scrollHeight;

    try {
      if (!state.activeId) {
        const conv = await api("/api/conversations", { method: "POST" });
        state.activeId = conv.id;
        store.set("activeId", conv.id);
        setUrl(conv.id);
      }
      const res = await api(`/api/conversations/${state.activeId}/ask`, {
        method: "POST",
        json: {
          question,
          document_ids: [...state.scope.docs],
          categories: [...state.scope.categories],
          use_reranker: state.rerank,
          strict: state.strict,
        },
      });
      typing.replaceWith(assistantMsg({
        content: res.answer, citations: res.citations, search_query: res.search_query,
        model: res.model, question, elapsed_s: res.elapsed_s,
      }));
      await loadConversations();
      const conv = state.conversations.find((c) => c.id === state.activeId);
      if (conv) $("#conv-title").textContent = conv.title;
    } catch (err) {
      const userEl = typing.previousElementSibling;
      typing.replaceWith(errorMsg(err.message, () => { userEl?.remove(); ask(question); }));
    } finally {
      clearInterval(typing._timer);
      state.busy = false;
      autosize();
      box.scrollTop = box.scrollHeight;
    }
  }

  // ------------------------------------------------------------------ documents
  async function loadDocuments() {
    state.documents = await api("/api/documents");
    const ids = new Set(state.documents.map((d) => d.id));
    for (const id of [...state.scope.docs]) if (!ids.has(id)) state.scope.docs.delete(id);
    saveScope();
    $("#doc-count").textContent = state.documents.length;
    renderDocuments();
    renderScope();
    if ($(".empty", $("#messages"))) renderEmpty();
  }

  function renderDocuments() {
    const q = $("#doc-filter").value.trim().toLowerCase();
    const docs = state.documents.filter((d) => !q || [d.filename, d.category, d.summary, ...(d.tags || [])]
      .join(" ").toLowerCase().includes(q));
    const list = $("#doc-list");
    if (!state.documents.length) {
      list.innerHTML = `<div class="lib-empty">No documents yet.<br>Upload PDFs above to build your knowledge base.</div>`;
      return;
    }
    if (!docs.length) { list.innerHTML = `<div class="lib-empty">No documents match “${esc(q)}”.</div>`; return; }
    const canClassify = state.status?.has_key;
    list.innerHTML = docs.map((d) => `
      <div class="doc" data-id="${esc(d.id)}">
        <div class="doc-top">
          <div class="doc-icon">${icon("file")}</div>
          <div class="doc-main">
            <div class="doc-name" title="${esc(d.filename)}">${esc(d.filename)}</div>
            <div class="doc-sub">${d.num_pages} page${d.num_pages === 1 ? "" : "s"} · added ${esc(relTime(d.created_at))}</div>
          </div>
          <div class="doc-actions">
            <button class="icon-btn" data-act="classify" title="${canClassify ? "Re-classify" : "Needs GEMINI_API_KEY"}" ${canClassify ? "" : "disabled"}>${icon("tag")}</button>
            <button class="icon-btn danger" data-act="delete" title="Delete">${icon("trash")}</button>
          </div>
        </div>
        ${d.category
          ? `<span class="badge" style="--h:${hue(d.category)}">${esc(d.category)}<span class="conf">${Math.round((d.confidence || 0) * 100)}%</span></span>`
          : `<span class="badge none">Unclassified</span>`}
        ${d.summary ? `<p class="doc-summary" title="Click to expand">${esc(d.summary)}</p>` : ""}
        ${(d.tags || []).length ? `<div class="tags">${d.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>` : ""}
      </div>`).join("");
  }
  $("#doc-filter").addEventListener("input", renderDocuments);

  $("#doc-list").addEventListener("click", async (e) => {
    const sum = e.target.closest(".doc-summary");
    if (sum) { sum.classList.toggle("open"); return; }
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const card = btn.closest(".doc");
    const id = card.dataset.id;
    const doc = state.documents.find((d) => d.id === id);
    if (btn.dataset.act === "delete") {
      if (!confirm(`Delete “${doc.filename}” from the knowledge base?`)) return;
      card.classList.add("busy");
      try { await api(`/api/documents/${id}`, { method: "DELETE" }); toast(`Deleted ${doc.filename}`); }
      catch (err) { toast(err.message, "err"); }
    } else {
      card.classList.add("busy");
      try { await api(`/api/documents/${id}/classify`, { method: "POST" }); toast(`Re-classified ${doc.filename}`); }
      catch (err) { toast(err.message, "err"); }
    }
    await Promise.all([loadDocuments(), loadStatus()]);
  });

  // uploads
  const dz = $("#dropzone");
  const fileInput = $("#file-input");
  fileInput.addEventListener("change", () => { upload([...fileInput.files]); fileInput.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => upload([...e.dataTransfer.files]));
  // allow dropping anywhere on the page
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    if (e.target.closest("#dropzone")) return;
    e.preventDefault();
    const files = [...(e.dataTransfer?.files || [])];
    if (files.length) { openPanel("library"); upload(files); }
  });

  async function upload(files) {
    const pdfs = files.filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (pdfs.length < files.length) toast("Only PDF files can be added.", "err");
    if (!pdfs.length) return;
    const queue = $("#upload-queue");
    const items = pdfs.map((f) => {
      const el = document.createElement("div");
      el.className = "upload-item";
      el.innerHTML = `<span class="spinner" hidden></span><span class="name">${esc(f.name)}</span><span class="state">Waiting…</span>`;
      queue.append(el);
      return el;
    });
    let added = 0;
    for (let i = 0; i < pdfs.length; i++) {
      const el = items[i];
      $(".spinner", el).hidden = false;
      $(".state", el).textContent = state.status?.has_key ? "Indexing & classifying…" : "Indexing…";
      const fd = new FormData();
      fd.append("file", pdfs[i]);
      try {
        const res = await api("/api/documents", { method: "POST", body: fd });
        $(".spinner", el).remove();
        el.classList.add("ok");
        $(".state", el).textContent = res.duplicate ? "Already in library"
          : `${res.chunks} passages${res.document.category ? " · " + res.document.category : ""}`;
        if (res.warning) toast(`${pdfs[i].name}: ${res.warning}`, "err");
        if (!res.duplicate) added++;
        setTimeout(() => el.remove(), 5000);
      } catch (err) {
        $(".spinner", el).remove();
        el.classList.add("err");
        $(".state", el).textContent = err.message;
        setTimeout(() => el.remove(), 12000);
      }
      await loadDocuments();
    }
    loadStatus();
    if (added) toast(`Added ${added} document${added > 1 ? "s" : ""} to the library`);
  }

  // ------------------------------------------------------------------ search scope
  const scopeBtn = $("#scope-btn");
  const scopePop = $("#scope-pop");
  scopeBtn.addEventListener("click", (e) => { e.stopPropagation(); scopePop.hidden = !scopePop.hidden; });
  document.addEventListener("click", (e) => {
    if (!scopePop.hidden && !e.target.closest(".scope-wrap")) scopePop.hidden = true;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { scopePop.hidden = true; closeDrawers(); }
  });

  function renderScope() {
    const cats = [...new Set(state.documents.map((d) => d.category || "Other"))].sort();
    for (const c of [...state.scope.categories]) if (!cats.includes(c)) state.scope.categories.delete(c);
    $("#scope-categories").innerHTML = cats.length
      ? cats.map((c) => `<button class="chip ${state.scope.categories.has(c) ? "on" : ""}" data-cat="${esc(c)}" type="button">${esc(c)}</button>`).join("")
      : `<span class="empty-note">Categories appear once documents are classified.</span>`;
    $("#scope-docs").innerHTML = state.documents.length
      ? state.documents.map((d) => `
          <label class="check-row"><input type="checkbox" data-doc="${esc(d.id)}" ${state.scope.docs.has(d.id) ? "checked" : ""}>
          <span title="${esc(d.filename)}">${esc(d.filename)}</span></label>`).join("")
      : `<span class="empty-note">No documents yet.</span>`;
    $("#rerank-toggle").checked = state.rerank;
    $("#strict-toggle").checked = state.strict;

    const parts = [];
    if (state.scope.categories.size) parts.push(state.scope.categories.size === 1 ? [...state.scope.categories][0] : `${state.scope.categories.size} categories`);
    if (state.scope.docs.size) parts.push(`${state.scope.docs.size} doc${state.scope.docs.size > 1 ? "s" : ""}`);
    if (state.strict) parts.push("Documents only");
    $("#scope-label").textContent = parts.length ? parts.join(" · ") : "All documents";
    scopeBtn.classList.toggle("active", parts.length > 0 || !state.rerank);
  }

  $("#scope-categories").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-cat]");
    if (!chip) return;
    const c = chip.dataset.cat;
    state.scope.categories.has(c) ? state.scope.categories.delete(c) : state.scope.categories.add(c);
    saveScope(); renderScope();
  });
  $("#scope-docs").addEventListener("change", (e) => {
    const id = e.target.dataset.doc;
    if (!id) return;
    e.target.checked ? state.scope.docs.add(id) : state.scope.docs.delete(id);
    saveScope(); renderScope();
  });
  $("#rerank-toggle").addEventListener("change", (e) => { state.rerank = e.target.checked; saveScope(); renderScope(); });
  $("#strict-toggle").addEventListener("change", (e) => { state.strict = e.target.checked; saveScope(); renderScope(); });
  $("#scope-reset").addEventListener("click", () => {
    state.scope.categories.clear(); state.scope.docs.clear(); state.rerank = true; state.strict = false;
    saveScope(); renderScope();
  });

  // ------------------------------------------------------------------ inspector
  $("#inspector-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#inspector-q").value.trim();
    const out = $("#inspector-results");
    if (!q) return;
    out.innerHTML = `<div class="typing"><span class="dots"><i></i><i></i><i></i></span> Searching…</div>`;
    const params = new URLSearchParams({
      q, use_reranker: state.rerank,
      document_ids: [...state.scope.docs].join(","), categories: [...state.scope.categories].join(","),
    });
    try {
      const hits = await api(`/api/search?${params}`);
      if (!hits.length) { out.innerHTML = `<div class="lib-empty">No matching passages.</div>`; return; }
      const maxRrf = Math.max(...hits.map((h) => h.rrf_score)) || 1;
      const rr = hits.map((h) => h.rerank_score).filter((x) => x !== null);
      const [rmin, rmax] = rr.length ? [Math.min(...rr), Math.max(...rr)] : [0, 1];
      const pct = (v, lo, hi) => (hi === lo ? 100 : Math.round(((v - lo) / (hi - lo)) * 85 + 15));
      out.innerHTML = hits.map((h, i) => `
        <div class="hit">
          <div class="hit-head"><span class="rank">#${i + 1}</span><span class="name">${esc(h.filename)}</span>
            <span class="page-pill">p. ${h.page}</span></div>
          <div class="stats">
            <div class="stat"><small>Dense</small><span>${h.dense_rank ?? "—"}</span></div>
            <div class="stat"><small>BM25</small><span>${h.sparse_rank ?? "—"}</span></div>
            <div class="stat"><small>RRF</small><span>${h.rrf_score.toFixed(4)}</span>
              <div class="bar"><i style="width:${pct(h.rrf_score, 0, maxRrf)}%"></i></div></div>
            <div class="stat"><small>Rerank</small><span>${h.rerank_score === null ? "off" : h.rerank_score.toFixed(2)}</span>
              ${h.rerank_score === null ? "" : `<div class="bar"><i style="width:${pct(h.rerank_score, rmin, rmax)}%"></i></div>`}</div>
          </div>
          <div class="hit-text">${esc(h.text)}</div>
        </div>`).join("");
    } catch (err) {
      out.innerHTML = `<div class="error-card">${icon("alert")}<div>${esc(err.message)}</div></div>`;
    }
  });

  // ------------------------------------------------------------------ boot
  async function boot() {
    renderEmpty();
    await loadStatus();
    try {
      await Promise.all([loadDocuments(), loadConversations()]);
    } catch (err) { toast(err.message, "err"); return; }
    const fromUrl = new URLSearchParams(location.search).get("c");
    const last = fromUrl || store.get("activeId", null);
    if (last && state.conversations.some((c) => c.id === last)) await openConversation(last);
    else newChat();
    if (!state.documents.length && innerWidth > 1180) openPanel("library");
    if (state.status && !state.status.has_key) {
      toast("Add GEMINI_API_KEY to your .env file to enable answers.", "err");
    }
    autosize();
  }
  boot();
  setInterval(() => renderConversations(), 60_000); // keep "x min ago" fresh
})();
