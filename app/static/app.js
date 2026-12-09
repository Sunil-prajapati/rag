// The page for the API. Text from documents and from the model is untrusted,
// so it is only ever added with textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);

const passageCount = (n) => `${n} passage${n === 1 ? "" : "s"}`;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// Calls the API and turns every failure into an Error with a readable message
async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the app. Is it still running?");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body && body.detail;
    if (Array.isArray(detail)) throw new Error(detail.map((d) => d.msg).join("; "));
    throw new Error(detail || `The app returned error ${response.status}`);
  }
  return body;
}

async function showStatus() {
  const status = $("status");
  try {
    const health = await api("/health");
    const rerank = health.rerank ? " + re-ranker" : "";
    status.textContent =
      `Ready · ${health.store} · ${health.method} search${rerank}` +
      ` · answers by ${health.llm}`;
    status.className = "status";
  } catch (error) {
    status.textContent = error.message;
    status.className = "status bad";
  }
}

function button(label, className, onClick) {
  const node = element("button", label, className);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

// Deleting cannot be undone, so it takes a second click
function deleteControls(doc) {
  const box = element("div", undefined, "actions");
  const start = () => {
    const first = button("Delete", "quiet", confirm);
    first.setAttribute("aria-label", `Delete ${doc.file}`);
    box.replaceChildren(first);
  };
  const confirm = () => {
    const cancel = button("Cancel", "quiet", start);
    box.replaceChildren(
      element("span", "Delete this file for good?", "note"),
      button("Yes, delete", "danger", () => deleteDocument(doc, box)),
      cancel
    );
    cancel.focus();
  };
  start();
  return box;
}

async function deleteDocument(doc, box) {
  const message = $("documents-message");
  for (const node of box.querySelectorAll("button")) node.disabled = true;
  message.className = "note";
  message.textContent = `Deleting ${doc.file}...`;
  try {
    const result = await api(`/documents/${doc.id}`, { method: "DELETE" });
    message.textContent = [`Deleted ${result.file}`, ...result.warnings].join(". ");
  } catch (error) {
    message.textContent = error.message;
    message.className = "note error";
  }
  await showDocuments();
}

async function showDocuments() {
  const list = $("documents");
  try {
    const documents = await api("/documents");
    list.replaceChildren(
      ...documents.map((doc) => {
        const pending = doc.chunks - doc.embedded;
        const item = element("li", doc.file);
        const extra = pending ? `, ${pending} not searchable yet` : "";
        item.append(
          element("div", passageCount(doc.chunks) + extra, "note"),
          deleteControls(doc)
        );
        return item;
      })
    );
    if (!documents.length) list.append(element("li", "No documents yet", "note"));
  } catch (error) {
    list.replaceChildren(element("li", error.message, "error"));
  }
}

// Shows [1] or [2] in the answer as buttons-like marks that open the passage
function answerText(answer, passages) {
  const paragraph = element("p", undefined, "answer");
  for (const part of answer.split(/(\[\d+\])/)) {
    const match = part.match(/^\[(\d+)\]$/);
    const target = match && passages.get(Number(match[1]));
    if (!target) {
      paragraph.append(part);
      continue;
    }
    const mark = element("button", part, "cite");
    mark.type = "button";
    mark.title = "Show this passage";
    mark.addEventListener("click", () => {
      target.open = true;
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    paragraph.append(mark);
  }
  return paragraph;
}

function passageBox(passage, cited) {
  const box = element("details", undefined, cited ? "cited" : "");
  const where = passage.page ? `${passage.file}, page ${passage.page}` : passage.file;
  const summary = element("summary", `[${passage.number}] ${where}`);
  if (cited) summary.append(element("span", "cited", "tag"));
  box.append(summary, element("p", passage.content, "passage"));
  return box;
}

function showResult(card, result, seconds) {
  const cited = new Set(result.sources.map((source) => source.number));
  const passages = new Map(
    result.passages.map((p) => [p.number, passageBox(p, cited.has(p.number))])
  );
  card.append(answerText(result.answer, passages));
  for (const warning of result.warnings) {
    card.append(element("div", `Warning: ${warning}`, "warning"));
  }
  card.append(element("p", `Answered in ${seconds} s`, "note"));

  // One answer on screen: show what it cited, and fold the rest away
  const shown = [...passages].filter(([n]) => cited.has(n)).map(([, box]) => box);
  const others = [...passages].filter(([n]) => !cited.has(n)).map(([, box]) => box);
  if (shown.length) {
    card.append(element("p", shown.length > 1 ? "Sources:" : "Source:", "note"), ...shown);
  }
  if (others.length) {
    const group = element("details", undefined, "others");
    const label = shown.length
      ? `Other passages the model read (${others.length})`
      : `Passages the model read (${others.length}), none cited`;
    group.append(element("summary", label, "note"), ...others);
    card.append(group);
  }
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("ask-button");
  const question = $("question").value.trim();
  if (button.disabled || question.length < 3) return;

  button.disabled = true;
  $("empty").hidden = true;
  const card = element("article", undefined, "card");
  const waiting = element("p", "Searching and writing the answer...", "note");
  card.append(element("h3", question), waiting);
  $("answers").prepend(card);

  // A model on a CPU can take minutes, so show that something is happening
  const started = Date.now();
  const elapsed = () => Math.round((Date.now() - started) / 1000);
  const timer = setInterval(() => {
    waiting.textContent = `Searching and writing the answer... ${elapsed()} s`;
  }, 1000);

  try {
    const result = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    showResult(card, result, elapsed());
    $("question").value = "";
  } catch (error) {
    card.append(element("p", error.message, "error"));
  } finally {
    clearInterval(timer);
    waiting.remove();
    button.disabled = false;
  }
});

$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const button = $("upload-button");
  const message = $("upload-message");
  const data = new FormData();
  data.append("file", file);

  button.disabled = true;
  message.className = "note";
  message.textContent = "Uploading and preparing the file...";
  try {
    const result = await api("/upload", { method: "POST", body: data });
    const verb = result.replaced ? "Replaced" : "Added";
    message.textContent = `${verb} ${result.file}: ${passageCount(result.chunks)}`;
    event.target.reset();
    await showDocuments();
  } catch (error) {
    message.textContent = error.message;
    message.className = "note error";
  } finally {
    button.disabled = false;
  }
});

showStatus();
showDocuments();
