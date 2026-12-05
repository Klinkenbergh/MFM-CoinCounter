"use strict";

// --- Constants ------------------------------------------------------------

const GROUP_COLORS = {
  copper: "#e06c4b",
  gold: "#e6c04b",
  bimetallic: "#5b9bd5",
};
const GROUP_ORDER = ["copper", "gold", "bimetallic"];

// --- State ----------------------------------------------------------------

const state = {
  images: [],
  index: -1,
  stem: null,
  image: null, // ImageBitmap
  width: 0,
  height: 0,
  objects: [], // {cx, cy, r, confidence, group, denom, id, source}
  selected: -1,
  groups: { copper: [], gold: [], bimetallic: [] },
  dirty: false,
  done: false,
  // Scene state
  scenes: [], // confirmed [{id, stems, reference}]
  selectedScene: -1,
  sceneResults: {}, // scene_id -> analysis result
  analysisRunning: false,
  rough: {}, // stem -> [{cx, cy, r}] rough annotations for the next analysis
  roughMode: false,
};

// Pan/zoom view transform: screen = image * scale + (tx, ty)
let view = { scale: 1, tx: 0, ty: 0 };

// --- DOM ------------------------------------------------------------------

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const imageList = document.getElementById("image-list");
const progressBar = document.getElementById("progress-bar");
const progressLabel = document.getElementById("progress-label");
const imageTitle = document.getElementById("image-title");
const statusEl = document.getElementById("status");
const selectedInfo = document.getElementById("selected-info");
const emptyHint = document.getElementById("empty-hint");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = document.getElementById("loading-text");
const sceneList = document.getElementById("scene-list");
const sceneStats = document.getElementById("scene-stats");
const sceneRefSelect = document.getElementById("scene-ref-select");
const doneBtn = document.getElementById("btn-done");
const analyzeBtn = document.getElementById("btn-analyze-scene");
const rematchBtn = document.getElementById("btn-rematch-scene");
const roughBtn = document.getElementById("btn-rough");

// --- Helpers --------------------------------------------------------------

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return res.json();
}

function setStatus(msg) {
  statusEl.textContent = msg;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function setLoading(text) {
  loadingText.textContent = text || "Loading…";
  loadingOverlay.classList.add("show");
}

function clearLoading() {
  loadingOverlay.classList.remove("show");
}

function groupOfDenom(denom) {
  for (const g of GROUP_ORDER) {
    if (state.groups[g] && state.groups[g].includes(denom)) return g;
  }
  return null;
}

function displayGroup(obj) {
  if (obj.group) return obj.group;
  if (obj.denom != null) return groupOfDenom(obj.denom);
  return null;
}

// --- View transform -------------------------------------------------------

function canvasSize() {
  return { w: canvas.clientWidth, h: canvas.clientHeight };
}

function fitView() {
  if (!state.image) return;
  const { w, h } = canvasSize();
  const scale = Math.min(w / state.width, h / state.height);
  view.scale = scale;
  view.tx = (w - state.width * scale) / 2;
  view.ty = (h - state.height * scale) / 2;
}

function imgToScreen(x, y) {
  return { x: x * view.scale + view.tx, y: y * view.scale + view.ty };
}

function screenToImg(x, y) {
  return { x: (x - view.tx) / view.scale, y: (y - view.ty) / view.scale };
}

// --- Rendering ------------------------------------------------------------

function render() {
  const { w, h } = canvasSize();
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);
  if (!state.image) return;

  ctx.drawImage(state.image, view.tx, view.ty, state.width * view.scale, state.height * view.scale);

  drawRough();
  for (let i = 0; i < state.objects.length; i++) {
    drawCoin(i);
  }
  drawSelected();
}

function drawRough() {
  const rough = state.rough[state.stem];
  if (!rough || !rough.length) return;
  ctx.save();
  ctx.strokeStyle = "#f0c040";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 2;
  rough.forEach((rc) => {
    const c = imgToScreen(rc.cx, rc.cy);
    const r = Math.max(3, rc.r * view.scale);
    ctx.beginPath();
    ctx.arc(c.x, c.y, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#f0c040";
    ctx.font = `${Math.max(10, r * 0.2)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("~", c.x, c.y + r + 2);
  });
  ctx.restore();
}

function isLowSupport(obj) {
  const scene = state.scenes[state.selectedScene];
  if (!scene || !state.stem || !scene.stems.includes(state.stem)) return false;
  const result = state.sceneResults[scene.id];
  if (!result || obj.id == null) return false;
  const sup = result.coin_support ? result.coin_support[obj.id] : undefined;
  if (sup !== undefined) return sup < 2;
  return (result.low_support || []).includes(obj.id);
}

function drawCoin(i) {
  const obj = state.objects[i];
  const c = imgToScreen(obj.cx, obj.cy);
  const r = obj.r * view.scale;
  const group = displayGroup(obj);
  const hasGroup = !!group;
  const color = hasGroup ? GROUP_COLORS[group] : "#e0e0ea";
  ctx.beginPath();
  ctx.arc(c.x, c.y, r, 0, Math.PI * 2);
  ctx.strokeStyle = color;
  ctx.lineWidth = hasGroup ? 2.5 : 3;
  if (!hasGroup) ctx.setLineDash([6, 4]); // dashed = unclassified / needs review
  ctx.stroke();
  ctx.setLineDash([]);

  // Low-support coin (appears in few views) — warn the user to review it.
  if (isLowSupport(obj)) {
    ctx.save();
    ctx.strokeStyle = "#ff5b5b";
    ctx.lineWidth = 2;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.arc(c.x, c.y, r + 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Denomination label near the circle.
  if (obj.denom != null) {
    ctx.fillStyle = color;
    ctx.font = `${Math.max(12, r * 0.28)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(denomLabel(obj.denom), c.x, c.y - r - 2);
  }

  // Scene coin id label (top of the circle).
  if (obj.id != null) {
    ctx.fillStyle = "#ffffff";
    ctx.font = `${Math.max(10, r * 0.22)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(`#${obj.id}`, c.x, c.y + r + 2);
  }
}

function drawSelected() {
  if (state.selected < 0 || state.selected >= state.objects.length) return;
  const obj = state.objects[state.selected];
  const c = imgToScreen(obj.cx, obj.cy);
  const r = obj.r * view.scale;
  ctx.beginPath();
  ctx.arc(c.x, c.y, r, 0, Math.PI * 2);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 3;
  ctx.stroke();

  // Rim resize handle at 45 degrees.
  const ha = -Math.PI / 4;
  const hx = c.x + r * Math.cos(ha);
  const hy = c.y + r * Math.sin(ha);
  ctx.beginPath();
  ctx.arc(hx, hy, 7, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function denomLabel(denom) {
  return denom === 100 ? "1€" : denom === 200 ? "2€" : `${denom}c`;
}

// --- Hit testing ----------------------------------------------------------

const HANDLE_R = 9; // px, screen space

function hitTest(sx, sy) {
  for (let i = state.objects.length - 1; i >= 0; i--) {
    const obj = state.objects[i];
    const c = imgToScreen(obj.cx, obj.cy);
    const r = obj.r * view.scale;
    const dx = sx - c.x;
    const dy = sy - c.y;
    if (Math.hypot(dx, dy) <= r) {
      const ha = -Math.PI / 4;
      const hx = c.x + r * Math.cos(ha);
      const hy = c.y + r * Math.sin(ha);
      const nearHandle = Math.hypot(sx - hx, sy - hy) <= HANDLE_R;
      return { index: i, part: nearHandle ? "resize" : "move" };
    }
  }
  return null;
}

// --- Interaction ----------------------------------------------------------

let drag = null; // {type: 'pan'|'move'|'resize'|'add', ...}

canvas.addEventListener("mousedown", (e) => {
  if (!state.image) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;

  if (e.button === 1 || e.button === 2) {
    // Middle / right: pan.
    drag = { type: "pan", sx, sy, tx: view.tx, ty: view.ty };
    return;
  }

  if (e.button === 0 && state.roughMode) {
    // Rough mode: every left-click places an approximate coin position.
    const p = screenToImg(sx, sy);
    const rough = state.rough[state.stem] || (state.rough[state.stem] = []);
    rough.push({ cx: p.x, cy: p.y, r: 0 });
    drag = { type: "rough-add", index: rough.length - 1 };
    render();
    return;
  }

  const hit = hitTest(sx, sy);
  if (hit) {
    state.selected = hit.index;
    if (hit.part === "resize") {
      drag = { type: "resize", index: hit.index, startR: state.objects[hit.index].r };
    } else {
      drag = { type: "move", index: hit.index, offX: state.objects[hit.index].cx - screenToImg(sx, sy).x, offY: state.objects[hit.index].cy - screenToImg(sx, sy).y };
    }
    updateDenomBar();
    render();
  } else if (e.button === 0) {
    // Empty space: start panning (or add if in add mode).
    if (addMode) {
      const p = screenToImg(sx, sy);
      state.objects.push({ cx: p.x, cy: p.y, r: 0, confidence: 1, group: null, denom: null, id: null, source: "manual" });
      state.selected = state.objects.length - 1;
      drag = { type: "add", index: state.selected };
      scheduleAutosave();
      updateDenomBar();
      render();
    } else {
      state.selected = -1;
      drag = { type: "pan", sx, sy, tx: view.tx, ty: view.ty };
      updateDenomBar();
      render();
    }
  }
});

window.addEventListener("mousemove", (e) => {
  if (!drag) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;

  if (drag.type === "pan") {
    view.tx = drag.tx + (sx - drag.sx);
    view.ty = drag.ty + (sy - drag.sy);
    render();
  } else if (drag.type === "move") {
    const p = screenToImg(sx, sy);
    const obj = state.objects[drag.index];
    obj.cx = p.x + drag.offX;
    obj.cy = p.y + drag.offY;
    scheduleAutosave();
    render();
  } else if (drag.type === "resize") {
    const obj = state.objects[drag.index];
    const c = imgToScreen(obj.cx, obj.cy);
    const r = Math.hypot(sx - c.x, sy - c.y) / view.scale;
    obj.r = Math.max(3, r);
    scheduleAutosave();
    render();
  } else if (drag.type === "add") {
    const obj = state.objects[drag.index];
    const c = imgToScreen(obj.cx, obj.cy);
    const r = Math.hypot(sx - c.x, sy - c.y) / view.scale;
    obj.r = Math.max(3, r);
    render();
  } else if (drag.type === "rough-add") {
    const rough = state.rough[state.stem];
    if (!rough || !rough[drag.index]) return;
    const rc = rough[drag.index];
    const c = imgToScreen(rc.cx, rc.cy);
    const r = Math.hypot(sx - c.x, sy - c.y) / view.scale;
    rc.r = Math.max(3, r);
    render();
  }
});

window.addEventListener("mouseup", () => {
  if (drag) {
    if (drag.type !== "rough-add") scheduleAutosave();
    drag = null;
  }
});

// --- Zoom ------------------------------------------------------------------

canvas.addEventListener("wheel", (e) => {
  if (!state.image) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const before = screenToImg(sx, sy);
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  view.scale = Math.max(0.05, Math.min(20, view.scale * factor));
  view.tx = sx - before.x * view.scale;
  view.ty = sy - before.y * view.scale;
  render();
});

// --- Denomination bar -----------------------------------------------------

const denomButtons = Array.from(document.querySelectorAll(".denom"));

function updateDenomBar() {
  denomButtons.forEach((btn) => {
    const denom = parseInt(btn.dataset.denom, 10);
    btn.classList.remove("suggested", "selected", "matched");
  });
  const sel = state.selected >= 0 ? state.objects[state.selected] : null;
  if (!sel) {
    selectedInfo.textContent = "No coin selected";
    return;
  }
  const group = displayGroup(sel);
  if (group) {
    denomButtons.forEach((btn) => {
      const denom = parseInt(btn.dataset.denom, 10);
      if (state.groups[group].includes(denom)) btn.classList.add("suggested");
    });
  }
  if (sel.denom != null) {
    const btn = denomButtons.find((b) => parseInt(b.dataset.denom, 10) === sel.denom);
    if (btn) btn.classList.add("selected");
  }
  const parts = [`cx=${sel.cx.toFixed(0)}`, `cy=${sel.cy.toFixed(0)}`, `r=${sel.r.toFixed(0)}`];
  if (sel.denom != null) parts.push(denomLabel(sel.denom));
  else if (group) parts.push(group);
  else parts.push("unclassified");
  if (sel.id != null) parts.push(`id=${sel.id}`);
  if (sel.source) parts.push(sel.source);
  selectedInfo.textContent = parts.join(" · ");
}

denomButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    if (state.selected < 0) return;
    const denom = parseInt(btn.dataset.denom, 10);
    const obj = state.objects[state.selected];
    obj.denom = denom;
    obj.group = groupOfDenom(denom);
    scheduleAutosave();
    updateDenomBar();
    render();
  });
});

// --- Toolbar / list -------------------------------------------------------

const addModeEl = document.getElementById("btn-add");
let addMode = false;

function setAddMode(on) {
  addMode = on;
  canvas.style.cursor = on ? "copy" : "crosshair";
  addModeEl.classList.toggle("active", on);
  setStatus(on ? "Add mode: click to place a coin, drag to set radius." : "");
}

addModeEl.addEventListener("click", () => setAddMode(!addMode));

function setRoughMode(on) {
  state.roughMode = on;
  if (on) setAddMode(false);
  canvas.style.cursor = on ? "crosshair" : addMode ? "copy" : "default";
  roughBtn.classList.toggle("active", on);
  setStatus(
    on
      ? `Rough mode: click to place an approximate coin position (${state.stem || "no image"}). Click Analyze to refine detection.`
      : ""
  );
}

roughBtn.addEventListener("click", () => setRoughMode(!state.roughMode));

document.getElementById("btn-clear-rough").addEventListener("click", () => {
  state.rough[state.stem] = [];
  setRoughMode(false);
  render();
  setStatus(`Cleared rough annotations for ${state.stem}.`);
});

function refreshList() {
  imageList.innerHTML = "";
  const scene = state.scenes[state.selectedScene];
  state.images.forEach((img, i) => {
    const inScene = scene && scene.stems.includes(img.stem);
    const item = document.createElement("div");
    item.className = "image-item" + (i === state.index ? " active" : "") + (inScene ? " in-scene" : "");
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = img.stem;
    if (inScene) {
      const sceneBadge = document.createElement("span");
      sceneBadge.className = "scene-badge";
      sceneBadge.textContent = `S${scene.id}`;
      item.appendChild(sceneBadge);
    }
    const badge = document.createElement("span");
    badge.className = "badge " + (img.status === "done" ? "done" : img.status === "in-progress" ? "in-progress" : "");
    badge.textContent = img.status === "done" ? "✓" : img.status === "in-progress" ? "…" : "";
    item.appendChild(name);
    item.appendChild(badge);
    item.addEventListener("click", () => loadImage(i));
    imageList.appendChild(item);
  });
  const done = state.images.filter((i) => i.done).length;
  const total = state.images.length;
  const pct = total ? Math.round((done / total) * 100) : 0;
  progressBar.style.width = pct + "%";
  progressLabel.textContent = `${done} / ${total} done`;
}

function updateSidebarSelection() {
  const items = imageList.querySelectorAll(".image-item");
  items.forEach((item, i) => item.classList.toggle("active", i === state.index));
  imageList.querySelectorAll(".image-item")[state.index]?.scrollIntoView({ block: "nearest" });
}

function updateDoneButton() {
  if (state.done) {
    doneBtn.textContent = "✓ Done";
    doneBtn.classList.add("active");
    doneBtn.title = "Marked done (click to un-mark)";
  } else {
    doneBtn.textContent = "Mark done";
    doneBtn.classList.remove("active");
    doneBtn.title = "Mark image as done (Ctrl+S)";
  }
}

// --- Loading --------------------------------------------------------------

async function loadDataset() {
  const data = await fetchJSON("/api/dataset");
  state.images = data.images;
  state.groups = data.groups;
  if (!state.images.length) {
    emptyHint.style.display = "flex";
    setStatus("No images found.");
    return;
  }
  refreshList();
  await loadImage(0);
  await loadScenes();
}

async function fetchImage(stem) {
  const res = await fetch(`/api/images/${stem}`);
  if (!res.ok) throw new Error(`failed to load image ${stem}`);
  const blob = await res.blob();
  return createImageBitmap(blob);
}

let loadSeq = 0;

async function loadImage(index) {
  if (index < 0 || index >= state.images.length) return;

  // Flush any pending edits for the current image before switching.
  if (state.stem && state.dirty) {
    try { await save(true); } catch (e) { /* best-effort */ }
  }
  clearTimeout(autosaveTimer);

  const seq = ++loadSeq; // token: ignore any response from an earlier load
  state.index = index;
  state.stem = state.images[index].stem;
  state.selected = -1;
  state.done = !!state.images[index].done;
  imageTitle.textContent = state.stem;
  updateDoneButton();
  setLoading("Loading image…");
  setStatus("Loading…");
  try {
    const img = await fetchImage(state.stem);
    if (seq !== loadSeq) {
      img.close();
      return;
    }
    state.image = img;
    state.width = img.width;
    state.height = img.height;

    setLoading("Loading saved labels…");
    const labels = await fetchJSON(`/api/images/${state.stem}/labels`);
    if (seq !== loadSeq) return;
    if (labels.exists) {
      state.objects = labels.objects;
      state.done = !!labels.done;
      updateDoneButton();
      setStatus(`Loaded ${labels.objects.length} saved coin(s).${state.done ? " [done]" : ""}`);
    } else {
      setLoading("Running detection…");
      const dets = await fetchJSON(`/api/images/${state.stem}/detections`);
      if (seq !== loadSeq) return;
      state.objects = dets.objects;
      setStatus(`Detected ${dets.objects.length} coin(s) — review and classify.`);
    }
    state.dirty = false;
    clearLoading();
    fitView();
    render();
    updateDenomBar();
    updateSidebarSelection();
    updateSceneMembership();
  } catch (err) {
    if (seq !== loadSeq) return;
    clearLoading();
    setStatus("Error: " + err.message);
  }
}

// --- Auto-save / done / export -------------------------------------------

let autosaveTimer = null;

function scheduleAutosave() {
  state.dirty = true;
  clearTimeout(autosaveTimer);
  autosaveTimer = setTimeout(() => { save(true).catch(() => {}); }, 500);
}

async function save(silent = false) {
  if (!state.stem) return;
  const payload = {
    done: state.done,
    objects: state.objects.map((o) => ({
      cx: o.cx,
      cy: o.cy,
      r: o.r,
      confidence: o.confidence,
      group: o.group,
      denom: o.denom,
      id: o.id,
      source: o.source,
    })),
  };
  const res = await fetch(`/api/images/${state.stem}/labels`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`save failed: ${res.status}`);
  state.dirty = false;
  if (!silent) setStatus(`Saved ${payload.objects.length} coin(s).`);
}

async function toggleDone() {
  if (!state.stem) return;
  const newDone = !state.done;
  state.done = newDone;
  await save(true);
  const res = await fetch(`/api/images/${state.stem}/done`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ done: newDone }),
  });
  if (!res.ok) throw new Error(`done failed: ${res.status}`);
  const img = state.images[state.index];
  if (img) { img.done = newDone; img.status = newDone ? "done" : "in-progress"; }
  updateDoneButton();
  setStatus(newDone ? `Marked ${state.stem} as done.` : `Unmarked ${state.stem} — no longer done.`);
  await refreshFromServer();
}

async function refreshFromServer() {
  const data = await fetchJSON("/api/dataset");
  state.images = data.images;
  refreshList();
}

async function doExport() {
  setStatus("Exporting…");
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ copy_images: false }),
  });
  if (!res.ok) throw new Error(`export failed: ${res.status}`);
  const data = await res.json();
  setStatus(`Exported ${data.summary.written} done images to ${data.out} (${data.summary.not_done} not done).`);
}

function prevImage() { loadImage(state.index - 1); }
function nextImage() { loadImage(state.index + 1); }

// --- Scenes ---------------------------------------------------------------

async function loadScenes() {
  const data = await fetchJSON("/api/scenes");
  state.scenes = data.confirmed;
  if (state.selectedScene < 0 && state.scenes.length) state.selectedScene = 0;
  selectScene(state.selectedScene);
}

function renderSceneList() {
  sceneList.innerHTML = "";
  state.scenes.forEach((scene, i) => {
    const item = document.createElement("div");
    item.className = "scene-item" + (i === state.selectedScene ? " active" : "");
    const name = document.createElement("span");
    name.className = "scene-name";
    name.textContent = `Scene ${scene.id}`;
    const count = document.createElement("span");
    count.className = "scene-count";
    count.textContent = scene.stems.length;
    item.appendChild(name);
    item.appendChild(count);
    item.addEventListener("click", () => selectScene(i));
    sceneList.appendChild(item);
  });
  populateRefSelect();
  updateSceneStats();
}

function populateRefSelect() {
  const scene = state.scenes[state.selectedScene];
  sceneRefSelect.innerHTML = "";
  if (!scene) return;
  scene.stems.forEach((stem) => {
    const opt = document.createElement("option");
    opt.value = stem;
    opt.textContent = stem;
    if (stem === scene.reference) opt.selected = true;
    sceneRefSelect.appendChild(opt);
  });
}

function selectScene(i) {
  state.selectedScene = i;
  renderSceneList();
  updateSceneStats();
  updateSceneMembership();
  refreshList();
  loadCachedSceneResult(i);
}

function loadCachedSceneResult(i) {
  const scene = state.scenes[i];
  if (!scene || state.sceneResults[scene.id]) return;
  // Restore a previously-analyzed result (incl. homographies / low-support flags)
  // from the cache so they survive a page reload.
  fetchJSON(`/api/scenes/${scene.id}/result`)
    .then((res) => {
      state.sceneResults[scene.id] = res;
      updateSceneStats();
      if (state.stem && scene.stems.includes(state.stem)) render();
    })
    .catch(() => { /* not analyzed yet */ });
}

function updateSceneMembership() {
  const scene = state.scenes[state.selectedScene];
  const label = document.getElementById("scene-member-label");
  const btn = document.getElementById("btn-toggle-scene");
  if (!scene || !state.stem) {
    label.textContent = "No scene selected";
    btn.textContent = "Add to scene";
    btn.disabled = true;
    return;
  }
  btn.disabled = false;
  const inScene = scene.stems.includes(state.stem);
  if (inScene) {
    label.textContent = `In scene ${scene.id}`;
    btn.textContent = "Remove from scene";
    btn.classList.add("active");
  } else {
    label.textContent = `Not in scene ${scene.id}`;
    btn.textContent = "Add to scene";
    btn.classList.remove("active");
  }
}

async function toggleSceneMembership() {
  const scene = state.scenes[state.selectedScene];
  if (!scene || !state.stem) return;
  const pos = scene.stems.indexOf(state.stem);
  if (pos >= 0) {
    if (scene.stems.length <= 1) {
      setStatus("Cannot remove the last image of a scene.");
      return;
    }
    scene.stems.splice(pos, 1);
    if (scene.reference === state.stem) scene.reference = scene.stems[0];
    setStatus(`Removed ${state.stem} from scene ${scene.id}.`);
  } else {
    scene.stems.push(state.stem);
    setStatus(`Added ${state.stem} to scene ${scene.id}.`);
  }
  try {
    await saveScenes();
  } catch (e) {
    setStatus("Error: " + e.message);
    return;
  }
  selectScene(state.selectedScene);
}

function updateSceneStats() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) {
    sceneStats.textContent = "No scene selected";
    return;
  }
  const result = state.sceneResults[scene.id];
  sceneStats.textContent = result
    ? `Scene ${scene.id}: ${result.stats.matched} matched, ${result.stats.added} added, ${result.stats.unmatched} unmatched` +
      (result.low_support && result.low_support.length
        ? `; ${result.low_support.length} low-support coin(s) flagged`
        : "") +
      (result.homographies ? `; homography saved for ${Object.keys(result.homographies).length} image(s)` : "") +
      "."
    : `Scene ${scene.id} (${scene.stems.length} images). Reference: ${scene.reference}. Not analyzed yet.`;
}

async function saveScenes() {
  const res = await fetch("/api/scenes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenes: state.scenes }),
  });
  if (!res.ok) throw new Error(`save scenes failed: ${res.status}`);
}

async function setReference() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) return;
  const stem = sceneRefSelect.value;
  if (!stem || !scene.stems.includes(stem)) return;
  scene.reference = stem;
  await saveScenes();
  selectScene(state.selectedScene);
  setStatus(`Reference for scene ${scene.id} set to ${stem}.`);
}

function updateSceneProgress(job, scene) {
  const el = document.getElementById("scene-progress");
  const text = document.getElementById("scene-progress-text");
  const bar = document.getElementById("scene-progress-bar");
  if (job.status === "running" || job.status === "pending") {
    el.classList.remove("hidden");
    const pct = job.total ? Math.round((job.done / job.total) * 100) : 0;
    bar.style.width = pct + "%";
    text.textContent = `Analyzing scene ${scene.id}: ${job.done}/${job.total} images${job.current_stem ? ` (${job.current_stem})` : ""}`;
  } else {
    hideSceneProgress();
  }
}

function hideSceneProgress() {
  const el = document.getElementById("scene-progress");
  if (el) el.classList.add("hidden");
}

async function pollAnalysisJob(jobId, scene, t0) {
  while (true) {
    const job = await fetchJSON(`/api/jobs/${jobId}`);
    updateSceneProgress(job, scene);
    if (job.status === "done" || job.status === "error") {
      hideSceneProgress();
      if (job.status === "error") throw new Error(job.error || "analysis failed");
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[analyze] scene ${scene.id} finished in ${dt.toFixed(1)}s — ` +
        `${job.stats.matched} matched, ${job.stats.added} added, ${job.stats.unmatched} unmatched.`
      );
      return job;
    }
    await sleep(500);
  }
}

async function analyzeScene() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) return;
  if (state.analysisRunning) {
    setStatus("An analysis is already running.");
    return;
  }
  const t0 = performance.now();
  console.log(`[analyze] scene ${scene.id} started (${scene.stems.length} images, reference ${scene.reference})`);
  setStatus(`Analyzing scene ${scene.id}…`);
  setLoading("Running correspondence…");
  state.analysisRunning = true;
  analyzeBtn.disabled = true;
  try {
    const hasRough = Object.keys(state.rough).some((s) => (state.rough[s] || []).length > 0);
    const opts = { method: "POST" };
    if (hasRough) {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify({ rough: state.rough });
    }
    const res = await fetch(`/api/scenes/${scene.id}/analyze`, opts);
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `analyze failed: ${res.status}`);
    }
    const data = await res.json();
    console.log(`[analyze] scene ${scene.id} queued as job ${data.job_id} (${data.total} images); polling…`);
    const job = await pollAnalysisJob(data.job_id, scene, t0);
    const result = job.result || job;
    state.sceneResults[scene.id] = result;
    const lowN = (result.low_support || []).length;
    setStatus(
      `Scene ${scene.id}: ${result.stats.matched} matched, ${result.stats.added} added, ${result.stats.unmatched} unmatched` +
      (lowN ? `; ${lowN} low-support coin(s) flagged` : "") +
      (result.stats.skipped_done ? `; ${result.stats.skipped_done} done image(s) left untouched` : "") + "."
    );
    selectScene(state.selectedScene);
    await refreshFromServer();
    if (scene.stems.includes(state.stem)) await loadImage(state.index);
  } catch (e) {
    setStatus("Error: " + e.message);
    console.error(`[analyze] scene ${scene.id} failed:`, e);
  } finally {
    state.analysisRunning = false;
    analyzeBtn.disabled = false;
    clearLoading();
    hideSceneProgress();
  }
}

async function propagateScene() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) return;
  const t0 = performance.now();
  console.log(`[propagate] scene ${scene.id} started (reference ${scene.reference})`);
  setStatus(`Propagating scene ${scene.id}…`);
  try {
    const refRes = await fetchJSON(`/api/images/${scene.reference}/labels`);
    const reference_denoms = {};
    for (const o of refRes.objects) {
      if (o.id != null && o.denom != null) reference_denoms[o.id] = o.denom;
    }
    if (Object.keys(reference_denoms).length === 0) {
      setStatus("No denominations set on the reference image yet.");
      console.warn(`[propagate] scene ${scene.id}: no denominations on reference ${scene.reference}.`);
      return;
    }
    const res = await fetch(`/api/scenes/${scene.id}/propagate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reference_stem: scene.reference, reference_denoms }),
    });
    if (!res.ok) throw new Error(`propagate failed: ${res.status}`);
    const data = await res.json();
    const dt = (performance.now() - t0) / 1000;
    const nDenoms = Object.keys(reference_denoms).length;
    const nUpdated = Object.values(data.stem_objects).reduce(
      (acc, objs) => acc + objs.filter((o) => o.denom != null).length, 0
    );
    console.log(`[propagate] scene ${scene.id} finished in ${dt.toFixed(1)}s — ${nDenoms} denomination(s) from reference, ${nUpdated} coin(s) now labeled.`);
    const skipped = data.skipped_done || 0;
    setStatus(`Propagated ${nDenoms} denomination(s) across scene ${scene.id} (${nUpdated} coins labeled).` +
      (skipped ? ` ${skipped} done image(s) left untouched.` : ""));
    await refreshFromServer();
    // Refresh the current view if it belongs to this scene.
    if (scene.stems.includes(state.stem)) await loadImage(state.index);
  } catch (e) {
    setStatus("Error: " + e.message);
    console.error(`[propagate] scene ${scene.id} failed:`, e);
  }
}

async function pollRematchJob(jobId, scene, t0) {
  while (true) {
    const job = await fetchJSON(`/api/jobs/${jobId}`);
    updateSceneProgress(job, scene);
    if (job.status === "done" || job.status === "error") {
      hideSceneProgress();
      if (job.status === "error") throw new Error(job.error || "re-match failed");
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[rematch] scene ${scene.id} finished in ${dt.toFixed(1)}s — ` +
        `${job.stats.matched} assigned, ${job.stats.skipped} skipped.`
      );
      return job;
    }
    await sleep(500);
  }
}

async function rematchScene() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) return;
  if (state.analysisRunning) {
    setStatus("An analysis is already running.");
    return;
  }
  const t0 = performance.now();
  console.log(`[rematch] scene ${scene.id} started (reference ${scene.reference}); re-matching not-done images only`);
  setStatus(`Re-matching scene ${scene.id} (not-done images)…`);
  setLoading("Re-running correspondence…");
  state.analysisRunning = true;
  analyzeBtn.disabled = true;
  try {
    const res = await fetch(`/api/scenes/${scene.id}/rematch`, { method: "POST" });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `re-match failed: ${res.status}`);
    }
    const data = await res.json();
    console.log(`[rematch] scene ${scene.id} queued as job ${data.job_id} (${data.total} images); polling…`);
    const job = await pollRematchJob(data.job_id, scene, t0);
    setStatus(
      `Scene ${scene.id}: re-matched ${job.stats.matched} coin(s), ${job.stats.skipped} image(s) skipped.`
    );
    await refreshFromServer();
    if (scene.stems.includes(state.stem)) await loadImage(state.index);
  } catch (e) {
    setStatus("Error: " + e.message);
    console.error(`[rematch] scene ${scene.id} failed:`, e);
  } finally {
    state.analysisRunning = false;
    analyzeBtn.disabled = false;
    clearLoading();
    hideSceneProgress();
  }
}

function splitScene() {
  const scene = state.scenes[state.selectedScene];
  if (!scene) return;
  // Split at the current image (if it is inside the scene, after the first).
  const pos = scene.stems.indexOf(state.stem);
  if (pos <= 0 || pos >= scene.stems.length - 1) {
    setStatus("Split needs the current image to be an interior scene image.");
    return;
  }
  const first = { id: scene.id, stems: scene.stems.slice(0, pos), reference: scene.reference };
  const second = {
    id: `scene-${Date.now()}`,
    stems: scene.stems.slice(pos),
    reference: scene.stems[pos],
  };
  if (scene.reference === scene.stems[pos] || !first.stems.includes(scene.reference)) {
    first.reference = first.stems[0];
  }
  state.scenes.splice(state.selectedScene, 1, first, second);
  saveScenes().then(() => { renderSceneList(); selectScene(state.selectedScene); setStatus(`Split scene into ${first.stems.length} + ${second.stems.length}.`); })
    .catch((e) => setStatus("Error: " + e.message));
}

function mergeScene() {
  const i = state.selectedScene;
  if (i < 0 || i >= state.scenes.length - 1) {
    setStatus("Merge needs a selected scene with a next scene.");
    return;
  }
  const a = state.scenes[i];
  const b = state.scenes[i + 1];
  const merged = { id: a.id, stems: a.stems.concat(b.stems), reference: a.reference };
  state.scenes.splice(i, 2, merged);
  saveScenes().then(() => { renderSceneList(); selectScene(i); setStatus(`Merged scenes into ${merged.stems.length} images.`); })
    .catch((e) => setStatus("Error: " + e.message));
}

// --- Wire up controls -----------------------------------------------------

document.getElementById("btn-prev").addEventListener("click", prevImage);
document.getElementById("btn-next").addEventListener("click", nextImage);
document.getElementById("btn-done").addEventListener("click", () => toggleDone().catch((err) => setStatus("Error: " + err.message)));
document.getElementById("btn-export").addEventListener("click", () => doExport().catch((err) => setStatus("Error: " + err.message)));
document.getElementById("btn-delete").addEventListener("click", () => {
  if (state.selected >= 0) {
    state.objects.splice(state.selected, 1);
    state.selected = -1;
    scheduleAutosave();
    updateDenomBar();
    render();
  }
});

document.getElementById("btn-refresh-scenes").addEventListener("click", () => loadScenes().catch((e) => setStatus("Error: " + e.message)));
document.getElementById("btn-set-reference").addEventListener("click", () => setReference().catch((e) => setStatus("Error: " + e.message)));
document.getElementById("btn-toggle-scene").addEventListener("click", () => toggleSceneMembership().catch((e) => setStatus("Error: " + e.message)));
document.getElementById("btn-analyze-scene").addEventListener("click", () => analyzeScene());
document.getElementById("btn-propagate-scene").addEventListener("click", () => propagateScene());
document.getElementById("btn-rematch-scene").addEventListener("click", () => rematchScene());
document.getElementById("btn-split-scene").addEventListener("click", splitScene);
document.getElementById("btn-merge-scene").addEventListener("click", mergeScene);

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  if ((e.ctrlKey || e.metaKey) && e.key === "s") {
    e.preventDefault();
    toggleDone().catch((err) => setStatus("Error: " + err.message));
  } else if (e.key === "ArrowLeft") {
    prevImage();
  } else if (e.key === "ArrowRight") {
    nextImage();
  } else if (e.key === "a" || e.key === "A") {
    setAddMode(!addMode);
  } else if (e.key === "Delete" || e.key === "Backspace") {
    if (state.selected >= 0) {
      state.objects.splice(state.selected, 1);
      state.selected = -1;
      scheduleAutosave();
      updateDenomBar();
      render();
    }
  } else if (e.key === "Escape") {
    state.selected = -1;
    setAddMode(false);
    setRoughMode(false);
    updateDenomBar();
    render();
  }
});

window.addEventListener("resize", () => {
  if (state.image) {
    const { w, h } = canvasSize();
    canvas.width = w;
    canvas.height = h;
    render();
  }
});

// Best-effort flush on page unload.
window.addEventListener("beforeunload", () => {
  if (state.stem && state.dirty) {
    const payload = {
      done: state.done,
      objects: state.objects.map((o) => ({
        cx: o.cx, cy: o.cy, r: o.r, confidence: o.confidence,
        group: o.group, denom: o.denom, id: o.id, source: o.source,
      })),
    };
    fetch(`/api/images/${state.stem}/labels`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive: true,
    });
  }
});

// --- Boot ------------------------------------------------------------------

loadDataset().catch((err) => setStatus("Failed to load dataset: " + err.message));
