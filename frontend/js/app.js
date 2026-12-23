/* LocalRAG frontend — SSE streaming chat, document manager, and live Retrieval Inspector */

(() => {
  const state = {
    mode: "hybrid",
    topK: 5,
    lastQuery: "",
    isStreaming: false,
  };

  const els = {
    healthPill: document.getElementById("health-pill"),
    healthText: document.getElementById("health-text"),
    themeToggle: document.getElementById("theme-toggle"),
    themeIcon: document.getElementById("theme-icon"),
    docCounter: document.getElementById("doc-counter"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    uploadStatus: document.getElementById("upload-status"),
    docList: document.getElementById("doc-list"),
    activeModeBadge: document.getElementById("active-mode-badge"),
    clearChatBtn: document.getElementById("clear-chat-btn"),
    chatMessages: document.getElementById("chat-messages"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
    latencyBadge: document.getElementById("latency-badge"),
    modeSwitcher: document.getElementById("mode-switcher"),
    topkRange: document.getElementById("topk-range"),
    topkValue: document.getElementById("topk-value"),
    inspectorQueryBar: document.getElementById("inspector-query-bar"),
    inspectorQueryText: document.getElementById("inspector-query-text"),
    inspectorResults: document.getElementById("inspector-results"),
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /* Theme Toggle */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.themeIcon.textContent = theme === "dark" ? "Light" : "Dark";
    try {
      localStorage.setItem("localrag_theme", theme);
    } catch (_) {}
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem("localrag_theme") || "dark";
    } catch (_) {
      return "dark";
    }
  })();
  applyTheme(savedTheme);

  els.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  /* Health & Documents */
  async function refreshHealth() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) throw new Error("API unavailable");
      const data = await resp.json();
      els.healthPill.classList.remove("offline");
      els.healthPill.classList.add("online");
      els.healthText.textContent = `${data.embed_model} · ${data.chat_model} · ${data.chunks} chunks`;
    } catch (_) {
      els.healthPill.classList.remove("online");
      els.healthPill.classList.add("offline");
      els.healthText.textContent = "Backend offline";
    }
  }

  async function refreshDocuments() {
    try {
      const resp = await fetch("/api/documents");
      if (!resp.ok) return;
      const data = await resp.json();
      const docs = data.documents || [];
      els.docCounter.textContent = `${docs.length} ${docs.length === 1 ? "file" : "files"}`;

      if (!docs.length) {
        els.docList.innerHTML = `<div class="empty-state">No documents indexed yet. Upload a file to begin.</div>`;
        return;
      }

      els.docList.innerHTML = docs
        .map(
          (doc) => `
          <div class="doc-item" data-doc-id="${escapeHtml(doc.doc_id)}">
            <div class="doc-info">
              <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
              <div class="doc-meta">${doc.num_pages}p · ${doc.chunk_count} chunks</div>
            </div>
            <button class="delete-btn" type="button" data-delete-id="${escapeHtml(doc.doc_id)}" title="Remove document">Remove</button>
          </div>
        `
        )
        .join("");

      els.docList.querySelectorAll("[data-delete-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const docId = btn.getAttribute("data-delete-id");
          if (!docId) return;
          btn.disabled = true;
          await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
          await Promise.all([refreshDocuments(), refreshHealth()]);
        });
      });
    } catch (_) {}
  }

  /* File Upload */
  function setUploadStatus(message, kind = "") {
    els.uploadStatus.textContent = message;
    els.uploadStatus.className = `upload-status ${kind}`.trim();
  }

  async function uploadFile(file) {
    if (!file) return;
    setUploadStatus(`Indexing ${file.name}...`);
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Upload failed");
      }
      setUploadStatus(`Indexed ${data.filename} (${data.num_chunks} chunks)`, "ok");
      await Promise.all([refreshDocuments(), refreshHealth()]);
    } catch (err) {
      setUploadStatus(err.message || "Upload failed", "error");
    }
  }

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files[0]) {
      uploadFile(els.fileInput.files[0]);
      els.fileInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    els.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    els.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  /* Retrieval Inspector Rendering */
  function formatScore(val, rank) {
    if (val === null || val === undefined) return "—";
    const num = Number(val).toFixed(3);
    return rank ? `${num} #${rank}` : num;
  }

  function renderInspector(sources, retrievalMs, query) {
    if (query) {
      els.inspectorQueryBar.classList.remove("hidden");
      els.inspectorQueryText.textContent = query;
    }
    els.latencyBadge.textContent =
      retrievalMs !== null && retrievalMs !== undefined ? `${Number(retrievalMs).toFixed(1)} ms` : "— ms";

    if (!sources || !sources.length) {
      els.inspectorResults.innerHTML = `<div class="empty-state">No matching chunks found for mode "${escapeHtml(state.mode)}".</div>`;
      return;
    }

    els.inspectorResults.innerHTML = sources
      .map((item, idx) => {
        const citeNum = idx + 1;
        const c = item.chunk;
        return `
          <article class="chunk-card" id="source-card-${citeNum}" data-cite="${citeNum}">
            <div class="chunk-head">
              <div class="chunk-citation">
                <span class="chunk-num">[${citeNum}]</span>
                <span class="chunk-file" title="${escapeHtml(c.filename)}">${escapeHtml(c.filename)}</span>
              </div>
              <span class="chunk-page">p. ${c.page_number} · c${c.chunk_index}</span>
            </div>
            <div class="score-grid">
              <div class="score-pill">
                <span class="score-label">Vector</span>
                <span class="score-val">${formatScore(item.vector_score, item.vector_rank)}</span>
              </div>
              <div class="score-pill">
                <span class="score-label">BM25</span>
                <span class="score-val">${formatScore(item.bm25_score, item.bm25_rank)}</span>
              </div>
              <div class="score-pill">
                <span class="score-label">RRF</span>
                <span class="score-val">${item.rrf_score !== null && item.rrf_score !== undefined ? Number(item.rrf_score).toFixed(4) : "—"}</span>
              </div>
            </div>
            <p class="chunk-snippet">${escapeHtml(c.text)}</p>
          </article>
        `;
      })
      .join("");
  }

  function highlightSourceCard(citeNum) {
    els.inspectorResults.querySelectorAll(".chunk-card.highlighted").forEach((el) => {
      el.classList.remove("highlighted");
    });
    const card = document.getElementById(`source-card-${citeNum}`);
    if (card) {
      card.classList.add("highlighted");
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  /* Live Mode & Top-k Switching */
  async function rerunSearchPreview() {
    if (!state.lastQuery) return;
    try {
      const resp = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: state.lastQuery,
          mode: state.mode,
          top_k: state.topK,
        }),
      });
      if (!resp.ok) return;
      const data = await resp.json();
      renderInspector(data.results, data.retrieval_ms, state.lastQuery);
    } catch (_) {}
  }

  function updateModeBadge() {
    const labels = { hybrid: "HYBRID (RRF)", vector: "VECTOR", bm25: "BM25" };
    els.activeModeBadge.textContent = labels[state.mode] || state.mode.toUpperCase();
  }

  els.modeSwitcher.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.modeSwitcher.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.getAttribute("data-mode") || "hybrid";
      updateModeBadge();
      rerunSearchPreview();
    });
  });

  els.topkRange.addEventListener("input", () => {
    state.topK = Number(els.topkRange.value);
    els.topkValue.textContent = String(state.topK);
  });
  els.topkRange.addEventListener("change", () => {
    rerunSearchPreview();
  });

  /* Chat Rendering & SSE Streaming */
  function renderAnswerWithCitations(rawText) {
    const safe = escapeHtml(rawText);
    return safe.replace(/\[(\d+)\]/g, (_, num) => {
      return `<button type="button" class="cite-pill" data-cite-jump="${num}" title="Inspect source [${num}]">[${num}]</button>`;
    });
  }

  function bindCitationClicks(container) {
    container.querySelectorAll("[data-cite-jump]").forEach((btn) => {
      btn.addEventListener("click", () => {
        highlightSourceCard(btn.getAttribute("data-cite-jump"));
      });
    });
  }

  function appendMessage(role, initialText = "") {
    const welcome = els.chatMessages.querySelector(".welcome-card");
    if (welcome) welcome.remove();

    const wrapper = document.createElement("div");
    wrapper.className = `msg ${role}`;
    wrapper.innerHTML = `
      <span class="msg-role">${role === "user" ? "You" : "LocalRAG"}</span>
      <div class="msg-bubble">${escapeHtml(initialText)}</div>
      <div class="msg-footer"></div>
    `;
    els.chatMessages.appendChild(wrapper);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
    return wrapper;
  }

  async function sendChat(query) {
    if (!query.trim() || state.isStreaming) return;
    state.isStreaming = true;
    state.lastQuery = query.trim();
    els.sendBtn.disabled = true;

    appendMessage("user", state.lastQuery);
    const assistantMsg = appendMessage("assistant", "");
    const bubble = assistantMsg.querySelector(".msg-bubble");
    const footer = assistantMsg.querySelector(".msg-footer");
    bubble.textContent = "Retrieving & generating...";

    let fullAnswer = "";

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: state.lastQuery,
          mode: state.mode,
          top_k: state.topK,
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Request failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const line = frame.trim();
          if (!line.startsWith("data: ")) continue;
          const event = JSON.parse(line.slice(6));

          if (event.type === "sources") {
            renderInspector(event.sources, event.retrieval_ms, state.lastQuery);
          } else if (event.type === "token") {
            fullAnswer += event.content;
            bubble.innerHTML = renderAnswerWithCitations(fullAnswer);
            bindCitationClicks(bubble);
            els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
          } else if (event.type === "done") {
            footer.textContent = `${state.mode.toUpperCase()} · retrieval ${event.retrieval_ms}ms · total ${event.total_ms}ms`;
          } else if (event.type === "error") {
            bubble.textContent = `Error: ${event.message}`;
          }
        }
      }
    } catch (err) {
      bubble.textContent = `Error: ${err.message || "Streaming failed"}`;
    } finally {
      state.isStreaming = false;
      els.sendBtn.disabled = false;
      els.chatInput.focus();
    }
  }

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = els.chatInput.value.trim();
    if (!q) return;
    els.chatInput.value = "";
    sendChat(q);
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  els.clearChatBtn.addEventListener("click", () => {
    els.chatMessages.innerHTML = `
      <div class="welcome-card">
        <h3>Conversation cleared</h3>
        <p>Ask a new question grounded in your uploaded documents.</p>
      </div>
    `;
  });

  document.querySelectorAll(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.getAttribute("data-prompt");
      if (prompt) sendChat(prompt);
    });
  });

  /* Initial Load */
  updateModeBadge();
  refreshHealth();
  refreshDocuments();
})();
