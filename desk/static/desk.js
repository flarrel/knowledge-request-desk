"use strict";

const account = document.querySelector("#account");
const intent = document.querySelector("#intent");
const message = document.querySelector("#message");
const form = document.querySelector("#intake");
const submit = document.querySelector("#submit");
const result = document.querySelector("#result");
const queue = document.querySelector("#queue");
let pendingEvent = null;
let refreshVersion = 0;

async function request(path, options = {}, selectedAccount = account.value) {
  const response = await fetch(path, {
    ...options,
    headers: { Authorization: `Bearer ${selectedAccount}`, "Content-Type": "application/json" },
  });
  const data = await response.json();
  if (!response.ok && !data.status) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Check the request and try again.");
  }
  return data;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function badge(status) {
  const waiting = ["awaiting_approval", "needs_review", "failed"].includes(status);
  return element("span", status.replaceAll("_", " "), waiting ? "status wait" : "status");
}

function show(item) {
  result.replaceChildren(badge(item.status));
  result.append(element("p", item.answer || "The desk is processing this request."));
  if (item.ticket_id) {
    result.append(element("p", `Ticket ${item.ticket_id.slice(0, 13)} · ${item.category}`, "muted"));
  }
  for (const source of item.sources || []) {
    const reference = element("div", "", "reference");
    reference.append(element("strong", source.title));
    if (source.url) {
      const link = element("a", "Open release");
      link.href = source.url;
      reference.append(element("p", source.text), link);
    } else {
      reference.append(element("p", source.text));
    }
    result.append(reference);
  }
  if (item.steps?.length) {
    result.append(element("p", item.steps.map((step) => step.replaceAll("_", " ")).join(" → "), "muted"));
  }
  if (item.status === "awaiting_approval" && account.value.endsWith("-approver")) {
    const actions = element("div", "", "actions");
    for (const [label, approve] of [["Approve", true], ["Decline", false]]) {
      const button = element("button", label, approve ? "primary" : "");
      button.addEventListener("click", async () => {
        const selected = account.value;
        button.disabled = true;
        try {
          const updated = await request(`/api/requests/${item.id}/review`, {
            method: "POST", body: JSON.stringify({ approve }),
          }, selected);
          if (selected === account.value) show(updated);
          await refreshQueue();
        } catch (error) {
          if (selected === account.value) result.append(element("p", error.message, "muted"));
        } finally {
          button.disabled = false;
        }
      });
      actions.append(button);
    }
    result.append(actions);
  }
}

async function refreshQueue() {
  const version = ++refreshVersion;
  try {
    const items = await request("/api/requests");
    if (version !== refreshVersion) return;
    queue.replaceChildren();
    if (!items.length) queue.append(element("li", "No requests yet.", "muted"));
    for (const item of items) {
      const li = element("li", "");
      const button = element("button", "");
      button.append(element("span", item.message), badge(item.status));
      button.addEventListener("click", () => show(item));
      li.append(button);
      queue.append(li);
    }
  } catch (error) {
    if (version === refreshVersion) queue.replaceChildren(element("li", error.message, "muted"));
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const selected = account.value;
  const draft = { intent: intent.value, message: message.value.trim() };
  if (!draft.message) return;
  const fingerprint = JSON.stringify([selected, draft]);
  if (pendingEvent?.fingerprint !== fingerprint) {
    pendingEvent = { fingerprint, id: crypto.randomUUID() };
  }
  const eventId = pendingEvent.id;
  submit.disabled = true;
  result.replaceChildren(element("p", "Processing request…", "muted"));
  try {
    const item = await request("/api/requests", {
      method: "POST", body: JSON.stringify({ ...draft, event_id: eventId }),
    }, selected);
    if (selected === account.value) show(item);
    if (!["failed", "processing"].includes(item.status) && pendingEvent?.id === eventId) pendingEvent = null;
    await refreshQueue();
  } catch (error) {
    if (selected === account.value) result.replaceChildren(element("p", error.message, "muted"));
  } finally {
    submit.disabled = false;
  }
});

account.addEventListener("change", () => {
  pendingEvent = null;
  result.replaceChildren(element("p", "Submit a request or open one from the queue.", "muted"));
  queue.replaceChildren();
  refreshQueue();
});

for (const example of document.querySelectorAll("[data-message]")) {
  example.addEventListener("click", () => {
    intent.value = example.dataset.intent;
    message.value = example.dataset.message;
    message.focus();
  });
}

refreshQueue();
