const byId = (id) => document.getElementById(id);
const chatURL = document.body.dataset.chatUrl;
const projectURL = document.body.dataset.projectUrl;
const form = byId("chat");
const input = byId("message");
const viewport = byId("viewport");
const thread = byId("thread");
const actionDialog = byId("action-dialog");
const actionContent = byId("action-content");
const searchDialog = byId("search-dialog");
const searchInput = byId("search-input");
const mobile = window.matchMedia("(max-width: 760px)");
const busy = new Map();
const pages = {};
let projectList = [];
let view = { type: "home" };
let version = 0;
let creating = false;
let noticeTimer;
let searchTimer;
let sidebarRevision = 0;
let expandedProject = null;
let lastChatId = null;

async function api(url, method = "GET", payload) {
  const options = { method, headers: { Accept: "application/json" } };
  if (method !== "GET") {
    options.headers["X-CSRFToken"] = form.elements.csrfmiddlewaretoken.value;
  }
  if (payload !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(url, options);
  if (response.status === 204) return {};
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.error || (response.status === 404 ? "That item could not be found." : "The workspace request failed. Try again."));
  }
  return data;
}

function notify(message) {
  const notice = byId("notice");
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { notice.hidden = true; }, 4500);
}

function run(task) {
  return Promise.resolve().then(task).catch((error) => notify(error.message));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, className, callback) {
  const node = element("button", className, text);
  node.type = "button";
  node.addEventListener("click", callback);
  return node;
}

function showDialog(title, nodes) {
  byId("action-title").textContent = title;
  actionContent.replaceChildren(...nodes);
  if (!actionDialog.open) actionDialog.showModal();
}

function menu(title, options) {
  const list = element("div", "action-menu");
  for (const option of options) {
    if (option.href) {
      const link = element("a", "dialog-button", option.label);
      link.href = option.href;
      list.append(link);
    } else {
      list.append(button(option.label, "dialog-button" + (option.danger ? " danger" : ""), () => run(option.action)));
    }
  }
  showDialog(title, [list]);
}

function dialogForm(title, label, control, submitLabel, onSubmit, danger = false) {
  const dialogForm = element("form");
  const actions = element("div", "dialog-actions");
  const status = element("p", "dialog-error");
  status.role = "alert";
  const submit = element("button", "dialog-button " + (danger ? "danger" : "primary"), submitLabel);
  actions.append(button("Cancel", "dialog-button", () => actionDialog.close()), submit);
  if (control) {
    control.id = "action-field";
    const fieldLabel = element("label", "visually-hidden", label);
    fieldLabel.htmlFor = control.id;
    dialogForm.append(fieldLabel, control);
  } else {
    dialogForm.append(element("p", "empty", label));
  }
  dialogForm.append(status, actions);
  dialogForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    submit.disabled = true;
    status.textContent = "";
    try {
      await onSubmit(control?.value);
      actionDialog.close();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });
  showDialog(title, [dialogForm]);
  control?.focus();
}

function nameDialog(title, current, maxLength, save) {
  const field = element("input");
  field.required = true;
  field.maxLength = maxLength;
  field.value = current || "";
  field.placeholder = "Enter a name";
  dialogForm(title, "Name", field, "Save", save);
  field.select();
}

function selectProject(title, current, save) {
  const select = element("select");
  select.add(new Option("No project", ""));
  for (const project of projectList) select.add(new Option(project.name, project.id));
  select.value = current || "";
  dialogForm(title, "Project", select, "Save", (value) => save(value || null));
}

function closeSidebarOnMobile() {
  if (mobile.matches) {
    byId("shell").classList.remove("mobile-open");
    updateSidebarButtons();
  }
}

function updateSidebarButtons() {
  const shell = byId("shell");
  const expanded = mobile.matches ? shell.classList.contains("mobile-open") : !shell.classList.contains("collapsed");
  for (const control of document.querySelectorAll(".sidebar-toggle")) {
    control.setAttribute("aria-expanded", String(expanded));
    control.setAttribute("aria-controls", "sidebar");
  }
}

for (const toggle of document.querySelectorAll(".sidebar-toggle")) {
  toggle.addEventListener("click", () => {
    const changed = byId("shell").classList.toggle(mobile.matches ? "mobile-open" : "collapsed");
    updateSidebarButtons();
    const expanded = mobile.matches ? changed : !changed;
    document.querySelector(expanded ? ".brand .sidebar-toggle" : ".open-sidebar").focus();
  });
}
mobile.addEventListener("change", updateSidebarButtons);
updateSidebarButtons();

function row(item, type = "chat") {
  const entry = element("li");
  entry.dataset.itemId = item.id;
  entry.dataset.itemType = type;
  const label = type === "project" ? item.name : item.title;
  const link = button(undefined, "item-link", () => {
    if (searchDialog.open) searchDialog.close();
    closeSidebarOnMobile();
    run(() => navigate({ type, id: item.id }));
  });
  const marker = element("span", "item-icon", type === "project" ? "▱" : item.pinned ? "◆" : "◌");
  marker.setAttribute("aria-hidden", "true");
  link.append(marker, element("span", "", label));
  link.title = label;
  const actions = button("⋯", "icon-button item-menu", () => {
    if (searchDialog.open) searchDialog.close();
    if (type === "project") projectMenu(item); else chatMenu(item);
  });
  actions.setAttribute("aria-label", "Actions for " + label);
  entry.append(link, actions);
  return entry;
}

function markSelection() {
  for (const entry of document.querySelectorAll("[data-item-id]")) {
    const selected = entry.dataset.itemId === view.id && entry.dataset.itemType === view.type;
    entry.classList.toggle("current", selected);
    entry.firstElementChild.setAttribute("aria-current", selected ? "true" : "false");
  }
}

async function listPage(key, params, list, more, empty, reset = true) {
  if (reset) {
    pages[key] = { before: null };
    list.replaceChildren();
    more.hidden = true;
    if (empty) empty.hidden = true;
  }
  const page = pages[key];
  if (!page || page.loading || (!reset && !page.before)) return;
  const query = new URLSearchParams(params);
  if (page.before) query.set("before", page.before);
  page.loading = true;
  more.disabled = true;
  try {
    const result = await api(chatURL + "?" + query);
    if (pages[key] !== page) return;
    page.before = result.before;
    for (const chat of result.chats) {
      if (!Array.from(list.children).some((entry) => entry.dataset.itemId === chat.id)) list.append(row(chat));
    }
    more.hidden = !page.before;
    if (empty) empty.hidden = list.childElementCount > 0;
    markSelection();
  } finally {
    if (pages[key] === page) {
      page.loading = false;
      more.disabled = false;
    }
  }
}

function sidePage(scope, reset = true) {
  return listPage(scope, { scope }, byId(scope + "-list"), byId(scope + "-more"), byId(scope + "-empty"), reset);
}

async function renderProjects() {
  const parent = byId("project-list");
  let children;
  parent.replaceChildren(...projectList.map((project) => {
    const entry = row(project, "project");
    entry.classList.add("project-node");
    const open = project.id === expandedProject;
    const toggle = button(open ? "⌄" : "›", "icon-button project-toggle", () => {
      expandedProject = open ? null : project.id;
      run(renderProjects);
    });
    toggle.setAttribute("aria-label", (open ? "Collapse " : "Expand ") + project.name);
    toggle.setAttribute("aria-expanded", String(open));
    entry.insertBefore(toggle, entry.children[1]);
    if (open) {
      children = element("ul", "side-list project-children");
      entry.append(children);
    }
    return entry;
  }));
  markSelection();
  if (!children) return;
  const project = expandedProject;
  const query = new URLSearchParams({ scope: "project", project });
  const data = await api(chatURL + "?" + query);
  if (!children.isConnected) return;
  children.replaceChildren(...data.chats.slice(0, 6).map((chat) => row(chat)));
  if (data.chats.length === 0) children.append(element("li", "side-empty", "No chats yet."));
  if (data.chats.length > 6 || data.before) {
    const more = element("li");
    more.append(button("View all chats", "subtle-button", () => {
      closeSidebarOnMobile();
      run(() => navigate({ type: "project", id: project }));
    }));
    children.append(more);
  }
  markSelection();
}

async function refreshSidebar() {
  const refresh = ++sidebarRevision;
  const [results] = await Promise.all([api(projectURL), sidePage("pinned"), sidePage("recent")]);
  if (refresh !== sidebarRevision) return;
  projectList = results.projects;
  if (view.type === "projects") renderProjectOverview();
  await renderProjects();
  if (refresh !== sidebarRevision) return;
  byId("pinned-section").hidden = byId("pinned-list").childElementCount === 0;
  updateHeader();
  markSelection();
}

function projectName(id) {
  return projectList.find((project) => project.id === id)?.name;
}

function renderProjectOverview() {
  byId("overview-project-list").replaceChildren(...projectList.map((project) => row(project, "project")));
  byId("overview-empty").hidden = projectList.length > 0;
}

function updateHeader() {
  const project = view.type === "project" ? view.id : view.chat?.project || view.project;
  const title = view.chat?.title || (view.type === "archive" ? "Archived chats" : projectName(project));
  byId("view-title").textContent = title || "";
  byId("view-title").hidden = !title;
  byId("view-actions").hidden = !view.chat && view.type !== "project";
  byId("archive-status").hidden = !view.chat?.archived;
  const projectsView = view.type === "projects" || view.type === "project";
  byId("chat-view").setAttribute("aria-pressed", String(!projectsView));
  byId("projects-view").setAttribute("aria-pressed", String(projectsView));
  byId("composer-project-label").textContent = projectName(project) || "Choose project";
  byId("composer-area").hidden = view.type === "archive" || view.type === "projects" || Boolean(view.chat?.archived);
  byId("prompt-shortcuts").hidden = view.type !== "home";
  const active = busy.get(view.id);
  const generating = Boolean(view.pending || active);
  byId("submit").hidden = generating;
  byId("submit").disabled = creating || generating;
  byId("stop-reply").hidden = !generating;
  byId("stop-reply").disabled = !(active?.attempt || view.pending?.attempt);
  updateJump();
}

function refreshView() {
  if (view.type === "project" || view.type === "archive") return loadCollection();
}

async function updateChat(chat, payload) {
  const data = await api(chatURL + chat.id + "/", "PATCH", payload);
  if (view.chat?.id === chat.id) view.chat = data.chat;
  updateHeader();
  await Promise.all([refreshSidebar(), refreshView()]);
}

function chatMenu(chat) {
  menu(chat.title, [
    { label: chat.pinned ? "Unpin chat" : "Pin chat", action: async () => {
      await updateChat(chat, { pinned: !chat.pinned });
      actionDialog.close();
    } },
    { label: "Rename chat", action: () => nameDialog("Rename chat", chat.title, 120, (title) => updateChat(chat, { title })) },
    { label: "Move to project", action: () => selectProject("Move to project", chat.project, (project) => updateChat(chat, { project })) },
    { label: chat.archived ? "Restore chat" : "Archive chat", action: async () => {
      await updateChat(chat, { archived: !chat.archived });
      actionDialog.close();
    } },
    { label: "Export as Markdown", href: chatURL + chat.id + "/export/" },
    { label: "Delete chat", danger: true, action: () => dialogForm("Delete chat?", "This permanently removes the conversation and its messages.", null, "Delete chat", async () => {
      await api(chatURL + chat.id + "/", "DELETE");
      if (lastChatId === chat.id) lastChatId = null;
      if (view.id === chat.id) await navigate({ type: "home" });
      await Promise.all([refreshSidebar(), refreshView()]);
    }, true) },
  ]);
}

function projectMenu(project) {
  menu(project.name, [
    { label: "New chat in this project", action: async () => {
      actionDialog.close();
      await navigate({ type: "home", project: project.id });
      input.focus();
    } },
    { label: "Rename project", action: () => nameDialog("Rename project", project.name, 80, async (name) => {
      await api(projectURL + project.id + "/", "PATCH", { name });
      await refreshSidebar();
      if (view.type === "project" && view.id === project.id) byId("collection-title").textContent = name;
    }) },
    { label: "Delete project", danger: true, action: () => dialogForm("Delete project?", "Its conversations will move out of the project and stay in your workspace.", null, "Delete project", async () => {
      await api(projectURL + project.id + "/", "DELETE");
      if (view.id === project.id || view.project === project.id) await navigate({ type: "home" });
      if (view.chat?.project === project.id) view.chat.project = null;
      await refreshSidebar();
    }, true) },
  ]);
}

function scrollBottom() {
  viewport.scrollTop = viewport.scrollHeight;
  updateJump();
}

function updateJump() {
  byId("jump-latest").hidden = view.type !== "chat" || thread.hidden
    || viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop < 130;
}

viewport.addEventListener("scroll", updateJump, { passive: true });
window.addEventListener("resize", updateJump);
byId("jump-latest").addEventListener("click", scrollBottom);

function sizeInput() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
}

input.addEventListener("input", sizeInput);

async function copyText(text) {
  await navigator.clipboard.writeText(text);
  notify("Copied to clipboard.");
}

function showTurn(turn) {
  const entry = element("li", "turn");
  entry.dataset.requestId = turn.request_id;
  const source = element("section", "message source");
  const userMessage = element("p", "", turn.message);
  userMessage.dir = "auto";
  source.append(element("div", "message-header", "You"), userMessage);
  const reply = element("section", "message target" + (turn.state === "failed" ? " failed" : ""));
  const answer = turn.answer || (turn.state === "failed" ? turn.error : "Writing a reply…");
  const replyText = element("p", "reply-text", answer);
  replyText.dir = "auto";
  reply.append(element("div", "message-header", "✦ Aster AI"), replyText);
  if (turn.state !== "pending" && turn.answer) {
    replyText.replaceWith(formatReply(answer));
  }
  if (turn.error && turn.answer) reply.append(element("p", "reply-error", turn.error));
  if (turn.sources?.length) {
    const links = element("div", "source-links");
    for (const item of turn.sources) {
      if (!item.url.startsWith("https://")) continue;
      const link = element("a", "", item.title + " ↗");
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      links.append(link);
    }
    if (links.childElementCount) reply.append(links);
  }
  const actions = element("div", "message-actions");
  const chat = view.chat;
  if (turn.state === "complete") {
    actions.append(button("Copy", "subtle-button", () => run(() => copyText(turn.answer))));
    const latestVersion = /\b(current|latest|newest|abhi|aaj|ajj|today)\b/i.test(turn.message)
        && /\b(version|versions|release|stable)\b/i.test(turn.message);
    const phpFollowup = /^(?:or|aur|and|ya|what about|how about)\s+php(?:\s+k[aei])?[?.!]*$/i.test(turn.message.trim());
    const releaseNotes = /\b(?:features?|changes?|changed|change\s*log|release notes|what(?:'s| is) new)\b/i.test(turn.message)
        && /\b(?:v?\d{1,3}(?:\.\d{1,3}){0,2}|latest|current)\b/i.test(turn.message);
    const incompleteAnswer = /^(?:Web search (?:mein|for) \*\*|Exact jawab verify nahi hua|Is sawal par mujhe reliable jawab nahi mila|Is sawal ki aaj ki information|I could not verify current information|I couldn't (?:verify a direct answer|find a reliable answer))/i.test(turn.answer);
    if (chat && !chat.archived && (latestVersion || phpFollowup || releaseNotes || incompleteAnswer)) {
      const label = releaseNotes ? "Check release notes" : latestVersion || phpFollowup ? "Check latest" : "Ask again";
      actions.append(button(label, "subtle-button", () => run(
        () => sendReply(chat, turn.message, crypto.randomUUID()),
      )));
    }
  } else if (turn.state === "failed" && turn.request_id === view.latestRequest && !chat?.archived) {
    actions.append(button("Retry reply", "subtle-button", () => run(() => sendReply(chat, turn.message, turn.request_id, true))));
  }
  reply.append(actions);
  entry.append(source, reply);
  return entry;
}

function formatReply(answer) {
  const wrapper = element("div", "formatted-reply");
  const blocks = answer.split(/(?:^|\n)```[^\n]*\n([\s\S]*?)\n```(?=\n|$)/);
  blocks.forEach((block, index) => {
    if (index % 2) {
      const pre = element("pre");
      pre.append(element("code", "", block));
      wrapper.append(pre);
    } else if (block.trim()) {
      appendProse(wrapper, block.trim());
    }
  });
  return wrapper;
}

function appendInline(node, text) {
  for (const part of text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/)) {
    if (part.startsWith("**") && part.endsWith("**")) node.append(element("strong", "", part.slice(2, -2)));
    else if (part.startsWith("`") && part.endsWith("`")) node.append(element("code", "", part.slice(1, -1)));
    else node.append(document.createTextNode(part));
  }
  node.dir = "auto";
}

function appendProse(wrapper, block) {
  let paragraph = null;
  let list = null;
  for (const line of block.split("\n")) {
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    const bullet = line.match(/^\s*([-*]|\d+[.)])\s+(.+)$/);
    if (heading) {
      const title = element("h3");
      appendInline(title, heading[1]);
      wrapper.append(title);
    } else if (bullet) {
      paragraph = null;
      const tag = /^\d/.test(bullet[1]) ? "ol" : "ul";
      if (list?.localName !== tag) {
        list = element(tag);
        wrapper.append(list);
      }
      const item = element("li");
      appendInline(item, bullet[2]);
      list.append(item);
      continue;
    } else if (line.trim()) {
      if (!paragraph) {
        paragraph = element("p");
        wrapper.append(paragraph);
      } else paragraph.append("\n");
      appendInline(paragraph, line);
      list = null;
      continue;
    }
    paragraph = list = null;
  }
}

async function loadChat(id, preserveReadingPosition = false) {
  const current = version;
  const data = await api(chatURL + id + "/");
  if (current !== version || view.type !== "chat" || view.id !== id) return;
  const offset = viewport.scrollTop;
  const wasReading = preserveReadingPosition && !byId("jump-latest").hidden;
  view.chat = data.chat;
  lastChatId = id;
  view.before = data.before;
  view.latestRequest = data.turns.at(-1)?.request_id;
  view.pending = data.turns.at(-1)?.state === "pending" ? data.turns.at(-1) : null;
  thread.replaceChildren(...data.turns.map(showTurn));
  thread.hidden = data.turns.length === 0;
  byId("welcome").hidden = data.turns.length > 0;
  byId("older-messages").hidden = !data.before;
  updateHeader();
  if (wasReading) {
    viewport.scrollTop = offset;
    updateJump();
  } else scrollBottom();
  if (view.pending && !busy.has(id)) {
    setTimeout(() => {
      if (current === version && !busy.has(id)) run(() => loadChat(id, true));
    }, 2200);
  }
}

async function loadCollection(reset = true) {
  const project = view.type === "project";
  const params = project ? { scope: "project", project: view.id } : { scope: "archived" };
  byId("collection-title").textContent = project ? projectName(view.id) || "Project" : "Archived chats";
  byId("collection-empty").textContent = project ? "Start a chat to add it to this project." : "No archived chats.";
  await listPage("collection", params, byId("collection-list"), byId("collection-more"), byId("collection-empty"), reset);
}

function locationView() {
  const query = new URLSearchParams(location.search);
  if (query.has("chat")) return { type: "chat", id: query.get("chat") };
  if (query.has("project")) return { type: "project", id: query.get("project") };
  if (query.has("archive")) return { type: "archive" };
  if (query.get("view") === "projects") return { type: "projects" };
  return { type: "home", project: query.get("draft") };
}

async function navigate(next, writeHistory = true) {
  version++;
  view = next;
  delete pages.collection;
  if (writeHistory) {
    const url = new URL(location.href);
    url.search = "";
    if (next.type === "chat" || next.type === "project") url.searchParams.set(next.type, next.id);
    else if (next.type === "archive") url.searchParams.set("archive", "1");
    else if (next.type === "projects") url.searchParams.set("view", "projects");
    else if (next.project) url.searchParams.set("draft", next.project);
    if (url.href !== location.href) window.history.pushState(null, "", url);
  }
  byId("workspace").dataset.view = next.type;
  byId("welcome").hidden = next.type !== "home";
  byId("project-overview").hidden = next.type !== "projects";
  byId("collection").hidden = next.type !== "project" && next.type !== "archive";
  byId("older-messages").hidden = true;
  thread.replaceChildren();
  thread.hidden = true;
  input.value = "";
  sizeInput();
  viewport.scrollTop = 0;
  updateHeader();
  markSelection();
  if (next.type === "chat") await loadChat(next.id);
  if (next.type === "projects") renderProjectOverview();
  if (next.type === "project" || next.type === "archive") await loadCollection();
}

async function sendReply(chat, message, requestId, retry = false) {
  if (busy.has(chat.id)) return;
  const active = { requestId, controller: new AbortController(), text: "" };
  busy.set(chat.id, active);
  if (view.id === chat.id) {
    view.latestRequest = requestId;
    const previous = Array.from(thread.children).find((item) => item.dataset.requestId === requestId);
    const pending = showTurn({ request_id: requestId, message, state: "pending" });
    if (previous) previous.replaceWith(pending); else thread.append(pending);
    byId("welcome").hidden = true;
    thread.hidden = false;
    updateHeader();
    scrollBottom();
  }
  let failed = false;
  try {
    await readReply(chat, active, message, retry);
  } catch (error) {
    if (error.name !== "AbortError") {
      failed = true;
      throw error;
    }
  } finally {
    busy.delete(chat.id);
    if (view.id === chat.id) {
      try {
        await loadChat(chat.id, true);
      } finally {
        if (failed && view.id === chat.id && !input.value && view.latestRequest !== requestId) input.value = message;
        updateHeader();
      }
    }
    await refreshSidebar();
  }
}

async function readReply(chat, active, message, retry) {
  const response = await fetch(chatURL + chat.id + "/reply/", {
    method: "POST",
    headers: {
      Accept: "application/x-ndjson, application/json",
      "Content-Type": "application/json",
      "X-CSRFToken": form.elements.csrfmiddlewaretoken.value,
    },
    body: JSON.stringify({ message, request_id: active.requestId, retry }),
    signal: active.controller.signal,
  });
  if (!response.headers.get("Content-Type")?.includes("application/x-ndjson")) {
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) throw new Error(data?.error || "Could not get a reply.");
    return;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n")) !== -1) {
      const line = buffer.slice(0, end);
      buffer = buffer.slice(end + 1);
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.event === "started") {
        active.attempt = event.turn.attempt;
        if (view.id === chat.id) {
          view.chat = event.chat;
          view.pending = event.turn;
          updateHeader();
        }
        run(refreshSidebar);
      } else if (event.event === "delta" || event.event === "checking_sources") {
        if (event.event === "delta") active.text += event.text;
        if (view.id === chat.id) {
          const nearBottom = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 130;
          const pending = Array.from(thread.children).find((item) => item.dataset.requestId === active.requestId);
          const text = pending?.querySelector(".reply-text");
          if (text) text.textContent = event.event === "checking_sources" ? "Checking sources…" : active.text;
          if (nearBottom) scrollBottom();
        }
      } else if (event.event === "finished") {
        finished = true;
      }
    }
  }
  if (!finished) throw new Error("The connection closed before the reply finished.");
}

byId("stop-reply").addEventListener("click", () => run(async () => {
  const id = view.id;
  const active = busy.get(id);
  const attempt = active?.attempt || view.pending?.attempt;
  const requestId = active?.requestId || view.pending?.request_id;
  if (!attempt) return;
  byId("stop-reply").disabled = true;
  try {
    await api(chatURL + id + "/stop/", "POST", { request_id: requestId, attempt });
    if (active) active.controller.abort();
    else if (view.id === id) await loadChat(id);
  } finally {
    updateHeader();
  }
}));

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || byId("submit").disabled) return;
  run(async () => {
    const current = version;
    let chat = view.chat;
    if (!chat) {
      creating = true;
      updateHeader();
      try {
        chat = (await api(chatURL, "POST", { project: view.type === "project" ? view.id : view.project || null })).chat;
        if (version === current) await navigate({ type: "chat", id: chat.id, chat });
      } finally {
        creating = false;
        updateHeader();
      }
    } else {
      input.value = "";
      sizeInput();
    }
    await sendReply(chat, message, crypto.randomUUID());
  });
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!byId("submit").disabled) form.requestSubmit();
  }
});

byId("reset").addEventListener("click", () => run(async () => {
  closeSidebarOnMobile();
  await navigate({ type: "home" });
  input.focus();
}));
byId("chat-view").addEventListener("click", () => {
  if (view.type !== "home" && view.type !== "chat") {
    run(() => navigate(lastChatId ? { type: "chat", id: lastChatId } : { type: "home" }));
  }
});
byId("projects-view").addEventListener("click", () => {
  if (view.type !== "projects") run(() => navigate({ type: "projects" }));
});
byId("overview-create").addEventListener("click", () => byId("project-new").click());
byId("prompt-shortcuts").addEventListener("click", (event) => {
  const prompt = event.target.closest("[data-prompt]");
  if (!prompt) return;
  const previous = Array.from(byId("prompt-shortcuts").querySelectorAll("[data-prompt]"))
    .find((button) => input.value.startsWith(button.dataset.prompt));
  const draft = previous ? input.value.slice(previous.dataset.prompt.length) : input.value;
  input.value = (prompt.dataset.prompt + draft).slice(0, input.maxLength);
  sizeInput();
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
});
byId("archive-open").addEventListener("click", () => {
  closeSidebarOnMobile();
  run(() => navigate({ type: "archive" }));
});
byId("project-new").addEventListener("click", () => nameDialog("New project", "", 80, async (name) => {
  const { project } = await api(projectURL, "POST", { name });
  await refreshSidebar();
  closeSidebarOnMobile();
  await navigate({ type: "project", id: project.id });
}));
byId("composer-project").addEventListener("click", () => {
  if (!projectList.length) {
    byId("project-new").click();
    return;
  }
  if (view.chat) {
    const chat = view.chat;
    selectProject("Move to project", chat.project, (project) => updateChat(chat, { project }));
  } else {
    const draft = input.value;
    selectProject("Choose project", view.type === "project" ? view.id : view.project, async (project) => {
      await navigate({ type: "home", project });
      input.value = draft;
    });
  }
});
byId("view-actions").addEventListener("click", () => {
  if (view.chat) chatMenu(view.chat);
  else {
    const project = projectList.find((item) => item.id === view.id);
    if (project) projectMenu(project);
  }
});
for (const scope of ["recent", "pinned"]) {
  byId(scope + "-more").addEventListener("click", () => run(() => sidePage(scope, false)));
}
byId("collection-more").addEventListener("click", () => run(() => loadCollection(false)));
byId("older-messages").addEventListener("click", () => run(async () => {
  const current = version;
  const cursor = view.before;
  const control = byId("older-messages");
  control.disabled = true;
  try {
    const result = await api(chatURL + view.id + "/?before=" + cursor);
    if (current !== version || view.before !== cursor) return;
    const height = viewport.scrollHeight;
    const position = viewport.scrollTop;
    thread.prepend(...result.turns.map(showTurn));
    view.before = result.before;
    control.hidden = !result.before;
    viewport.scrollTop = position + viewport.scrollHeight - height;
  } finally {
    control.disabled = false;
  }
}));

function search(reset = true) {
  byId("search-empty").textContent = "No matching chats.";
  return listPage("search", { scope: "search", q: searchInput.value }, byId("search-list"), byId("search-more"), byId("search-empty"), reset);
}

function openSearch() {
  if (actionDialog.open || searchDialog.open) return;
  searchDialog.showModal();
  searchInput.focus();
  run(search);
}

byId("search-open").addEventListener("click", openSearch);
byId("search-more").addEventListener("click", () => run(() => search(false)));
searchInput.addEventListener("input", () => {
  delete pages.search;
  byId("search-list").replaceChildren();
  byId("search-more").hidden = true;
  byId("search-empty").hidden = true;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => run(search), 200);
});
window.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    openSearch();
  }
});
window.addEventListener("popstate", () => run(() => navigate(locationView(), false)));

run(async () => {
  await refreshSidebar();
  await navigate(locationView(), false);
});
