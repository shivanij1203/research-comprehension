// A 3D map of the 100 papers. Dots are papers (bigger = cited more), lines are
// citations between them. Drag to turn, hover for a title, click to open one.
import * as THREE from "/static/vendor/three.module.min.js";

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const DRAG_THRESHOLD = 4;
const IDLE_SPIN = 0.0016;
const STAGGER_MS = 110;       // gap between papers lighting up after an answer
const MAX_LABELS = 5;         // more than this and the names pile on top of each other
const WAVE_MS = 900, WAVE_WIDTH = 0.25;
const LABEL_CHARS = 34;

function cssColor(name) {
  return new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888");
}

/** "AffectNet: A Database for..." -> "AffectNet"; long titles are cut at a word. */
function shortTitle(title) {
  const head = title.split(/[:?]/)[0].trim();
  if (head.length <= LABEL_CHARS) return head;
  return head.slice(0, LABEL_CHARS).replace(/\s+\S*$/, "") + "…";
}

/**
 * @param {HTMLElement} container
 * @param {{nodes: {id: string, title: string, year: number, citations: number, pos: number[]}[], edges: number[][]}} graph
 * @param {{onPick?: (id: string) => void, labelTop?: number, fogVar?: string}} options
 */
export function createMap(container, graph, { onPick, labelTop = 0, fogVar = "--bg" } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  container.appendChild(renderer.domElement);
  const tip = document.createElement("div");
  tip.className = "map-tip";
  tip.hidden = true;
  container.appendChild(tip);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 20);
  camera.position.set(0, 0, 3.6);
  scene.fog = new THREE.Fog(0xffffff, 3, 5.4); // papers at the back fade, so it reads as depth
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb0b0b0, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(1.5, 2, 3);
  scene.add(sun);
  const world = new THREE.Group();
  world.rotation.x = 0.25;
  scene.add(world);

  const nodes = graph.nodes;
  const maxCites = Math.max(...nodes.map((n) => n.citations), 1);
  const radius = nodes.map((n) => 0.014 + 0.04 * Math.sqrt(n.citations / maxCites));
  const fromCenter = nodes.map((n) => Math.hypot(...n.pos));
  const byCites = (a, b) => nodes[b].citations - nodes[a].citations;

  const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshLambertMaterial(), nodes.length);
  world.add(dots);

  const linePos = new Float32Array(graph.edges.length * 6);
  graph.edges.forEach(([a, b], i) => { linePos.set(nodes[a].pos, i * 6); linePos.set(nodes[b].pos, i * 6 + 3); });
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(linePos.length), 3));
  world.add(new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.8 })));

  // Per-paper state: lit is where the dot is heading, glow is where it is now.
  const lit = new Float32Array(nodes.length);
  const glow = new Float32Array(nodes.length);
  const flash = new Float32Array(nodes.length);
  let mode = "idle"; // idle | some
  let pending = [];  // papers waiting their turn to light up: {i, at}
  let waveStart = -1;
  let palette = {};
  let dirtyEdges = true;
  const readPalette = () => {
    palette = { node: cssColor("--map-node"), hi: cssColor("--map-hi"), edge: cssColor("--map-edge"), dim: cssColor("--map-dim") };
    scene.fog.color.copy(cssColor(fogVar));
    dirtyEdges = true;
  };
  readPalette();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", readPalette);

  /* ---------- names next to dots ---------- */
  const labels = new Map(); // node index -> element, in priority order
  function setLabels(indices, highlighted) {
    if (indices.length === 0 || highlighted) for (const el of labels.values()) el.remove();
    if (highlighted) labels.clear();
    const keep = new Set(indices);
    for (const [i, el] of labels) if (!keep.has(i)) { el.remove(); labels.delete(i); }
    for (const i of indices) {
      if (labels.has(i)) continue;
      const el = document.createElement("span");
      el.className = "map-label" + (highlighted ? " hi" : "");
      el.textContent = shortTitle(nodes[i].title);
      container.appendChild(el);
      labels.set(i, el);
    }
  }
  const v = new THREE.Vector3();
  function placeLabels(w, h) {
    const placed = [];
    for (const i of labels.keys()) {
      const el = labels.get(i);
      v.fromArray(nodes[i].pos).applyMatrix4(world.matrixWorld);
      const depth = v.z; // toward the camera is positive
      v.project(camera);
      const width = el.offsetWidth;
      const dotX = (v.x + 1) / 2 * w, y = (1 - v.y) / 2 * h - 11;
      // Names sit right of their dot, or left of it near the right edge.
      const x = dotX + 12 + width > w - 4 ? dotX - 12 - width : dotX + 12;
      // Skip a name that would sit on top of a more-cited one, or on a paper at the back.
      const clash = placed.some(([px, py, pw]) => Math.abs(py - y) < 22 && x < px + pw && px < x + width);
      const ready = mode === "idle" || glow[i] > 0.5;
      const shown = ready && !clash && depth > -0.25;
      el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      el.style.opacity = shown ? 1 : 0;
      if (shown) placed.push([x, y, width]);
    }
  }
  if (labelTop) setLabels(nodes.map((_, i) => i).sort(byCites).slice(0, labelTop), false);

  /* ---------- drawing ---------- */
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3(), c = new THREE.Color();
  function drawDots(now) {
    const front = waveStart >= 0 ? (now - waveStart) / WAVE_MS : -1;
    for (let i = 0; i < nodes.length; i++) {
      glow[i] += (lit[i] - glow[i]) * 0.12;
      flash[i] *= 0.9;
      if (front >= 0) {
        // A corpus-wide answer: a ripple runs out from the middle through every paper.
        const d = Math.abs(front - fromCenter[i]);
        if (d < WAVE_WIDTH) flash[i] = Math.max(flash[i], 1 - d / WAVE_WIDTH);
      }
      const g = Math.max(glow[i], flash[i]);
      c.copy(mode === "some" ? palette.dim : palette.node).lerp(palette.hi, g);
      dots.setColorAt(i, c);
      s.setScalar(radius[i] * (1 + 0.35 * g));
      p.fromArray(nodes[i].pos);
      dots.setMatrixAt(i, m.compose(p, q, s));
    }
    if (front > 1 + WAVE_WIDTH) waveStart = -1;
    dots.instanceMatrix.needsUpdate = true;
    dots.instanceColor.needsUpdate = true;
  }
  function drawEdges() {
    const col = lineGeo.attributes.color;
    graph.edges.forEach(([a, b], i) => {
      const on = mode === "some" && lit[a] > 0.5 && lit[b] > 0.5;
      const touch = mode === "some" && (lit[a] > 0.5 || lit[b] > 0.5);
      c.copy(on ? palette.hi : touch || mode !== "some" ? palette.edge : palette.dim);
      col.setXYZ(i * 2, c.r, c.g, c.b);
      col.setXYZ(i * 2 + 1, c.r, c.g, c.b);
    });
    col.needsUpdate = true;
    dirtyEdges = false;
  }

  /* ---------- turning: drag with inertia, slow spin when idle, ease toward an answer ---------- */
  let velocity = 0, targetYaw = null, dragging = false, moved = 0, last = null, hovered = -1, idleUntil = 0;
  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", (e) => { dragging = true; moved = 0; last = [e.clientX, e.clientY]; targetYaw = null; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", (e) => {
    dragging = false;
    if (moved < DRAG_THRESHOLD && hovered >= 0 && onPick) onPick(nodes[hovered].id);
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (dragging && last) {
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      moved += Math.abs(dx) + Math.abs(dy);
      velocity = dx * 0.006;
      world.rotation.y += velocity;
      world.rotation.x = Math.max(-1, Math.min(1, world.rotation.x + dy * 0.005));
      last = [e.clientX, e.clientY];
      idleUntil = performance.now() + 2500;
    }
    pick(e);
  });
  canvas.addEventListener("pointerleave", () => { hovered = -1; tip.hidden = true; canvas.style.cursor = ""; });

  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function pick(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObject(dots)[0];
    hovered = hit ? hit.instanceId : -1;
    canvas.style.cursor = hovered >= 0 ? "pointer" : dragging ? "grabbing" : "grab";
    if (hovered < 0) { tip.hidden = true; return; }
    const n = nodes[hovered];
    tip.textContent = n.subtitle ? `${n.title} · ${n.subtitle}` : `${n.title} (${n.year}) · cited ${n.citations.toLocaleString()} times`;
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 260) + "px";
    tip.style.top = e.clientY - r.top + 14 + "px";
  }

  let size = [0, 0];
  function resize() {
    const { width, height } = container.getBoundingClientRect();
    if (!width || !height) return;
    size = [width, height];
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.position.z = width < 520 ? 3.1 : 3.6;
    scene.fog.near = camera.position.z - 0.6;
    scene.fog.far = camera.position.z + 1.8;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(container);
  resize();

  let visible = true, scanning = false, nextScan = 0;
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }).observe(container);

  let alive = true;
  function frame(t) {
    if (!alive) return;
    requestAnimationFrame(frame);
    if (!visible) return;
    if (scanning && t > nextScan) { flash[Math.floor(Math.random() * nodes.length)] = 1; nextScan = t + 70; }
    while (pending.length && pending[0].at <= t) { lit[pending.shift().i] = 1; dirtyEdges = true; }
    if (!dragging) {
      if (targetYaw !== null) {
        const d = Math.atan2(Math.sin(targetYaw - world.rotation.y), Math.cos(targetYaw - world.rotation.y));
        world.rotation.y += d * 0.06;
        if (Math.abs(d) < 0.002) targetYaw = null;
      } else {
        velocity *= 0.94;
        world.rotation.y += velocity + (reduceMotion || t < idleUntil ? 0 : IDLE_SPIN * (scanning ? 4 : 1));
      }
    }
    drawDots(t);
    if (dirtyEdges) drawEdges();
    renderer.render(scene, camera);
    if (labels.size) placeLabels(size[0], size[1]);
  }
  requestAnimationFrame(frame);

  const indexOf = new Map(nodes.map((n, i) => [n.id, i]));
  function clear() {
    scanning = false; mode = "idle"; pending = []; lit.fill(0); dirtyEdges = true;
    if (!labelTop) setLabels([], true);
  }
  return {
    /** Light up these paper ids one by one; an empty list sends a ripple through all 100. Returns how many matched. */
    highlight(ids) {
      clear();
      // Keep the answer's own order: its first source lights first and gets the first name.
      const hits = [...new Set(ids.map((id) => indexOf.get(id)).filter((i) => i !== undefined))];
      if (!hits.length) { waveStart = performance.now(); return 0; }
      mode = "some";
      const now = performance.now();
      pending = hits.map((i, k) => ({ i, at: now + (reduceMotion ? 0 : 350 + k * STAGGER_MS) }));
      setLabels(hits.slice(0, MAX_LABELS), true);
      const cx = hits.reduce((a, i) => a + nodes[i].pos[0], 0) / hits.length;
      const cz = hits.reduce((a, i) => a + nodes[i].pos[2], 0) / hits.length;
      targetYaw = Math.atan2(-cx, cz);
      idleUntil = now + 8000;
      return hits.length;
    },
    /** Point at one paper, e.g. while its row in the source list is hovered. */
    focus(id) {
      const i = indexOf.get(id);
      if (i !== undefined) flash[i] = 1.4;
    },
    scan() { clear(); scanning = true; },
    /** Stop drawing and remove the canvas, e.g. before building a new map. */
    dispose() {
      alive = false;
      renderer.dispose();
      container.replaceChildren();
    },
    reset: clear,
  };
}
