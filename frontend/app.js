// ============================================================
// app.js — Medical Health RAG Chatbot frontend logic
// ============================================================

const API_BASE = ""; // same origin (FastAPI serves this frontend too)

// ---------- DOM references ----------
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const messagesEl = document.getElementById("messages");
const welcomeScreen = document.getElementById("welcomeScreen");
const suggestedPrompts = document.getElementById("suggestedPrompts");

const modalOverlay = document.getElementById("modalOverlay");
const editProfileBtn = document.getElementById("editProfileBtn");
const healthProfileNavBtn = document.getElementById("healthProfileNavBtn");
const closeModalBtn = document.getElementById("closeModalBtn");
const profileForm = document.getElementById("profileForm");
const profileSummary = document.getElementById("profileSummary");
const knowledgeSummary = document.getElementById("knowledgeSummary");
const newChatBtn = document.getElementById("newChatBtn");
const knowledgeBaseNavBtn = document.getElementById("knowledgeBaseNavBtn");

// ============================================================
// HEALTH PROFILE (stored in localStorage)
// ============================================================
const PROFILE_KEY = "medicalRagHealthProfile";

function getEmptyProfile() {
  return { age: "", gender: "", height: "", weight: "", allergies: "", history: "" };
}

function loadProfile() {
  const raw = localStorage.getItem(PROFILE_KEY);
  return raw ? JSON.parse(raw) : getEmptyProfile();
}

function saveProfile(profile) {
  localStorage.setItem(PROFILE_KEY, JSON.stringify(profile));
}

function renderProfileSummary() {
  const profile = loadProfile();
  const hasAnyValue = Object.values(profile).some((v) => v && v.trim());

  if (!hasAnyValue) {
    profileSummary.innerHTML = `<p class="empty-state">No profile saved yet. Add your details so answers can be personalized.</p>`;
    return;
  }

  const rows = [
    ["Age", profile.age],
    ["Gender", profile.gender],
    ["Height", profile.height],
    ["Weight", profile.weight],
    ["Allergies", profile.allergies],
    ["History", profile.history],
  ];

  profileSummary.innerHTML = rows
    .filter(([, value]) => value && value.trim())
    .map(
      ([label, value]) =>
        `<div class="profile-row"><span class="label">${label}</span><span>${escapeHtml(value)}</span></div>`
    )
    .join("");
}

function openModal() {
  const profile = loadProfile();
  document.getElementById("age").value = profile.age;
  document.getElementById("gender").value = profile.gender;
  document.getElementById("height").value = profile.height;
  document.getElementById("weight").value = profile.weight;
  document.getElementById("allergies").value = profile.allergies;
  document.getElementById("history").value = profile.history;
  modalOverlay.classList.add("open");
}

function closeModal() {
  modalOverlay.classList.remove("open");
}

editProfileBtn.addEventListener("click", openModal);
healthProfileNavBtn.addEventListener("click", openModal);
closeModalBtn.addEventListener("click", closeModal);
modalOverlay.addEventListener("click", (e) => {
  if (e.target === modalOverlay) closeModal();
});

profileForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const profile = {
    age: document.getElementById("age").value.trim(),
    gender: document.getElementById("gender").value.trim(),
    height: document.getElementById("height").value.trim(),
    weight: document.getElementById("weight").value.trim(),
    allergies: document.getElementById("allergies").value.trim(),
    history: document.getElementById("history").value.trim(),
  };
  saveProfile(profile);
  renderProfileSummary();
  closeModal();
});

// ============================================================
// KNOWLEDGE BASE (GET /api/library)
// ============================================================
async function loadKnowledgeBase() {
  try {
    const res = await fetch(`${API_BASE}/api/library`);
    const data = await res.json();

    if (!data.documents || data.documents.length === 0) {
      knowledgeSummary.innerHTML = `<p class="empty-state">No documents indexed yet. Run build_db.py on the backend.</p>`;
      return;
    }

    const docsHtml = data.documents
      .map((doc) => `<div class="doc-item"><span class="doc-dot"></span>${escapeHtml(doc)}</div>`)
      .join("");

    knowledgeSummary.innerHTML = `${docsHtml}<p class="chunk-count">${data.chunks} indexed chunks</p>`;
  } catch (err) {
    knowledgeSummary.innerHTML = `<p class="empty-state">Could not reach the backend. Is it running?</p>`;
  }
}

knowledgeBaseNavBtn.addEventListener("click", () => {
  document.getElementById("knowledgeCard").scrollIntoView({ behavior: "smooth" });
});

// ============================================================
// CHAT
// ============================================================
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function addUserMessage(text) {
  welcomeScreen.style.display = "none";
  const row = document.createElement("div");
  row.className = "msg msg--user";
  row.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addBotMessage(answer, sources) {
  const row = document.createElement("div");
  row.className = "msg msg--bot";

  let sourcesHtml = "";
  if (sources && sources.length > 0) {
    const items = sources
      .map((s) => `<span class="source-item">${escapeHtml(s.name)} (Page ${s.page})</span>`)
      .join("");
    sourcesHtml = `<div class="sources"><strong>Sources</strong>${items}</div>`;
  }

  row.innerHTML = `<div class="bubble">${escapeHtml(answer)}${sourcesHtml}</div>`;
  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg msg--bot";
  row.id = "typingRow";
  row.innerHTML = `<div class="bubble typing">Thinking…</div>`;
  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeTypingIndicator() {
  const row = document.getElementById("typingRow");
  if (row) row.remove();
}

async function sendMessage(query) {
  if (!query.trim()) return;

  addUserMessage(query);
  chatInput.value = "";
  sendBtn.disabled = true;
  addTypingIndicator();

  const profile = loadProfile();

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile, query }),
    });
    const data = await res.json();

    removeTypingIndicator();
    addBotMessage(data.answer, data.sources);
  } catch (err) {
    removeTypingIndicator();
    addBotMessage("Sorry, I couldn't reach the backend. Please make sure the server is running.", []);
  } finally {
    sendBtn.disabled = false;
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

suggestedPrompts.addEventListener("click", (e) => {
  if (e.target.classList.contains("prompt-chip")) {
    sendMessage(e.target.textContent);
  }
});

newChatBtn.addEventListener("click", () => {
  messagesEl.innerHTML = "";
  welcomeScreen.style.display = "block";
});

// ============================================================
// INIT
// ============================================================
renderProfileSummary();
loadKnowledgeBase();
