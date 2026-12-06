/**
 * Floating CivicLens AI Assistant widget.
 * Uses DOM textContent to prevent XSS and communicates with POST /api/chat.
 */
(function () {
  document.addEventListener("DOMContentLoaded", function () {
    const toggleBtn = document.getElementById("clChatToggle");
    const closeBtn = document.getElementById("clChatClose");
    const chatWindow = document.getElementById("clChatWindow");
    const messagesEl = document.getElementById("clChatMessages");
    const suggestionsEl = document.getElementById("clChatSuggestions");
    const chatForm = document.getElementById("clChatForm");
    const chatInput = document.getElementById("clChatInput");
    const sendBtn = document.getElementById("clChatSend");
    const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";

    if (!toggleBtn || !chatWindow || !messagesEl || !chatForm || !chatInput) return;

    function scrollToBottom() {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function appendMessage(role, text, links) {
      const wrap = document.createElement("div");
      wrap.className = `cl-chat-msg cl-chat-msg-${role}`;

      const bubble = document.createElement("div");
      bubble.className = "cl-chat-bubble";
      bubble.textContent = text;
      wrap.appendChild(bubble);

      if (Array.isArray(links) && links.length > 0) {
        const linkBar = document.createElement("div");
        linkBar.className = "cl-chat-links";
        links.forEach((item) => {
          if (!item || !item.url || !item.label) return;
          const a = document.createElement("a");
          a.href = item.url;
          a.className = "cl-chat-link-pill";
          a.textContent = item.label;
          linkBar.appendChild(a);
        });
        wrap.appendChild(linkBar);
      }

      messagesEl.appendChild(wrap);
      scrollToBottom();
      return wrap;
    }

    function renderSuggestions(items) {
      if (!suggestionsEl) return;
      suggestionsEl.innerHTML = "";
      (items || []).forEach((text) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "cl-chat-chip";
        chip.textContent = text;
        chip.addEventListener("click", function () {
          sendQuery(text);
        });
        suggestionsEl.appendChild(chip);
      });
    }

    function setOpen(open) {
      chatWindow.classList.toggle("open", open);
      toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) {
        chatInput.focus();
      }
    }

    toggleBtn.addEventListener("click", function () {
      setOpen(!chatWindow.classList.contains("open"));
    });

    closeBtn?.addEventListener("click", function () {
      setOpen(false);
    });

    async function sendQuery(text) {
      const clean = (text || "").trim();
      if (!clean) return;

      appendMessage("user", clean);
      chatInput.value = "";
      chatInput.disabled = true;
      if (sendBtn) sendBtn.disabled = true;

      const loadingEl = appendMessage("bot", "Thinking...");

      try {
        const resp = await fetch("/api/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          },
          body: JSON.stringify({ message: clean }),
        });
        const data = await resp.json();
        loadingEl.remove();

        if (!resp.ok) {
          appendMessage("bot", data.error || "Sorry, I could not process that request.");
        } else {
          appendMessage("bot", data.reply, data.links);
          if (data.suggestions) {
            renderSuggestions(data.suggestions);
          }
        }
      } catch (_err) {
        loadingEl.remove();
        appendMessage("bot", "Network error reaching CivicLens assistant. Please try again.");
      } finally {
        chatInput.disabled = false;
        if (sendBtn) sendBtn.disabled = false;
        chatInput.focus();
      }
    }

    chatForm.addEventListener("submit", function (e) {
      e.preventDefault();
      sendQuery(chatInput.value);
    });

    // Initial greeting & quick chips
    appendMessage(
      "bot",
      "Hi! I'm the CivicLens AI Assistant. Ask me to look up a complaint ID (e.g. CL-DEMO-001), show live stats, or help categorize an issue."
    );
    renderSuggestions(["Platform stats", "Check CL-DEMO-001", "How to report an issue?"]);
  });
})();
