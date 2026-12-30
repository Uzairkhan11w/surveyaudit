/* The 3D view of a survey: one block per row, or per few rows in a large file.
   Blocks rise where a row has a mistake, and a pin marks the one being explained. Draws only while something moves. */
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";

const REST = 0.24, SIZE = 0.86, DEPTH = 9, GAP_X = 1.5, GAP_Z = 2.4;
const COLOR = { base: 0xb3c2ff, hot: 0xff5230, pick: 0xffdc4a };
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

/* A box with rounded edges, its top at y = 0 and its foot far below the floor. */
function block(radius, steps) {
  const seg = steps * 2 + 1, geo = new THREE.BoxGeometry(1, 1, 1, seg, seg, seg).toNonIndexed();
  const pos = geo.attributes.position, nor = geo.attributes.normal, half = 0.5 / seg;
  const box = new THREE.Vector3(SIZE, DEPTH, SIZE).divideScalar(2).subScalar(radius), p = new THREE.Vector3(), n = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i);
    n.set(p.x - Math.sign(p.x) * half, p.y - Math.sign(p.y) * half, p.z - Math.sign(p.z) * half).normalize();
    pos.setXYZ(i, box.x * Math.sign(p.x) + n.x * radius, box.y * Math.sign(p.y) + n.y * radius - DEPTH / 2, box.z * Math.sign(p.z) + n.z * radius);
    nor.setXYZ(i, n.x, n.y, n.z);
  }
  return geo;
}

const bits = (v) => { let c = 0; while (v) { v &= v - 1; c++; } return c; };

export function createField(host, { onHover, onPick }) {
  const small = innerWidth < 860, MAX = small ? 1000 : 2400;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.localClippingEnabled = true;
  const canvas = renderer.domElement, labels = document.createElement("div");
  labels.className = "labels";
  const pins = document.createElement("div");
  pins.className = "labels pins";
  host.append(canvas, labels, pins);

  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(22, 1, 1, 4000), free = new THREE.PerspectiveCamera(22, 1, 1, 4000);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x3a58ff, 2.1));
  const sun = new THREE.DirectionalLight(0xffffff, 2.3);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(small ? 1024 : 2048);
  sun.shadow.radius = 5;
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.03;
  scene.add(sun, sun.target);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ color: 0x0a1a8c, opacity: 0.42 }));
  floor.receiveShadow = true;
  scene.add(floor);

  /* the light that sweeps across while the checks run */
  const beamPaint = document.createElement("canvas");
  beamPaint.width = 1; beamPaint.height = 128;
  const ink = beamPaint.getContext("2d"), fade = ink.createLinearGradient(0, 0, 0, 128);
  fade.addColorStop(0, "rgba(255,255,255,0)"); fade.addColorStop(1, "rgba(255,255,255,.75)");
  ink.fillStyle = fade; ink.fillRect(0, 0, 1, 128);
  const beam = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0).rotateY(Math.PI / 2), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(beamPaint), transparent: true, depthWrite: false, side: THREE.DoubleSide }));
  beam.visible = false;
  scene.add(beam);

  const material = new THREE.MeshStandardMaterial({ roughness: 0.62, metalness: 0, clippingPlanes: [new THREE.Plane(new THREE.Vector3(0, 1, 0), 0)], clipShadows: true });
  let mesh = null, room = 0;
  const now = {}, aim = {};
  function reserve(n) {
    if (mesh && n <= room) return;
    if (mesh) { scene.remove(mesh); mesh.dispose(); mesh.geometry.dispose(); }
    const old = now.x ? { ...now } : null;
    room = Math.max(n, 256);
    for (const k of ["x", "y", "z", "r", "g", "b", "vy"]) { now[k] = new Float32Array(room); if (old) now[k].set(old[k].subarray(0, Math.min(room, old[k].length))); }
    for (const k of ["x", "y", "z", "r", "g", "b"]) aim[k] = new Float32Array(room);
    mesh = new THREE.InstancedMesh(block(0.13, n > 1300 || small ? 1 : 2), material, room);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(room * 3), 3);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
    scene.add(mesh);
  }

  /* ---- which rows each block holds, and where it stands ---- */
  let data = null, by = null, lens = null, count = 0, per = 1, order = null, from = null, to = null, home = null, plots = [], bounds = { x: 1, z: 1 };
  let revealed = new Uint8Array(0), hovered = -1, picked = new Map(); // block -> the name on its pin

  const mask = () => {
    if (!data || !data.flags) return 0;
    if (lens) return 1 << data.ids.indexOf(lens);
    return data.ids.reduce((m, _, i) => data.raised[i] ? m | (1 << i) : m, 0);
  };

  function arrange() {
    const n = data.n, g = by == null ? null : data.groups[by], all = mask();
    per = Math.max(1, Math.ceil(n / MAX));
    let sets = [{ label: null, rows: null }];
    if (g) {
      sets = g.labels.map((label) => ({ label, rows: [], hits: 0 }));
      for (let i = 0; i < n; i++) sets[g.codes[i]].rows.push(i);
      if (data.flags) for (const s of sets) for (const i of s.rows) if (data.flags[i] & all) s.hits++;
      sets = sets.filter((s) => s.rows.length);
      if (data.flags) sets.sort((a, b) => b.hits / b.rows.length - a.hits / a.rows.length);
      if (sets.length > 90) sets = [{ label: null, rows: sets.flatMap((s) => s.rows) }];
    }
    if (!sets[0].rows) sets[0].rows = Array.from({ length: n }, (_, i) => i);
    count = sets.reduce((t, s) => t + Math.ceil(s.rows.length / per), 0);
    reserve(count);
    order = new Uint32Array(n); from = new Uint32Array(count); to = new Uint32Array(count); home = new Uint16Array(count);
    if (revealed.length < room) { const r = new Uint8Array(room); r.set(revealed); revealed = r; }

    const shape = Math.min(2.7, Math.max(0.9, (W - inset.left - inset.right) / Math.max(1, H - inset.top - inset.bottom) * 1.05));
    let area = 0;
    for (const s of sets) {
      s.tiles = Math.ceil(s.rows.length / per);
      s.cols = Math.max(1, Math.round(Math.sqrt(s.tiles * (sets.length === 1 ? shape : 1))));
      s.deep = Math.ceil(s.tiles / s.cols);
      area += (s.cols + GAP_X) * (s.deep + GAP_Z);
    }
    const width = Math.max(...sets.map((s) => s.cols), Math.sqrt(area * shape)), shelves = [[]];
    let used = 0;
    for (const s of sets) {
      if (used && used + s.cols > width) { shelves.push([]); used = 0; }
      shelves.at(-1).push(s);
      used += s.cols + GAP_X;
    }
    const wide = shelves.map((r) => r.reduce((t, s) => t + s.cols + GAP_X, -GAP_X)), deep = shelves.map((r) => Math.max(...r.map((s) => s.deep)));
    const across = Math.max(...wide), D = deep.reduce((t, d) => t + d + GAP_Z, -GAP_Z);
    bounds = { x: across / 2, z: D / 2 };
    plots = [];
    let tile = 0, at = 0, front = D / 2;
    shelves.forEach((row, r) => {
      let left = -wide[r] / 2;
      for (const s of row) {
        for (let t = 0; t < s.tiles; t++, tile++) {
          const start = at;
          for (let q = t * per; q < Math.min(s.rows.length, (t + 1) * per); q++) order[at++] = s.rows[q];
          const slot = per === 1 ? order[start] : tile;
          from[slot] = start; to[slot] = at; home[slot] = plots.length;
          aim.x[slot] = left + (t % s.cols) + 0.5;
          aim.z[slot] = front - Math.floor(t / s.cols) - 0.5;
        }
        plots.push({ label: s.label, rows: s.rows, x: left + s.cols / 2, z: front + 0.55 });
        left += s.cols + GAP_X;
      }
      front -= deep[r] + GAP_Z;
    });
    for (let i = count; i < room; i++) aim.y[i] = now.y[i] = -1;
    labels.replaceChildren(...plots.map((p) => {
      const el = p.el = document.createElement("span");
      el.hidden = p.label == null;
      return el;
    }));
    tag();
    sun.target.position.set(0, 0, 0);
    const far = Math.hypot(across, D) / 2 + 4;
    sun.position.set(-far * 0.75, far * 1.5, far * 0.35);
    Object.assign(sun.shadow.camera, { left: -far, right: far, top: far, bottom: -far, near: 0.1, far: far * 5 });
    sun.shadow.camera.updateProjectionMatrix();
    fit();
  }

  /* A group where the check shown flags more than 4 rows in 10 gets its count spelled out. */
  function tag() {
    const m = mask();
    for (const p of plots) {
      if (p.label == null) continue;
      const hits = m ? p.rows.reduce((t, i) => t + (data.flags[i] & m ? 1 : 0), 0) : 0, hot = hits / p.rows.length > 0.4 && (!lens || data.raised[data.ids.indexOf(lens)]);
      p.el.className = hot ? "hot" : "";
      p.el.textContent = hot ? `${p.label}: ${hits} of ${p.rows.length}` : p.label;
      p.w = 0;
    }
  }

  const paint = Object.fromEntries(Object.entries(COLOR).map(([k, v]) => [k, new THREE.Color(v)]));
  function strength(slot) {
    const m = mask();
    if (!m) return 0;
    if (per === 1) return bits(data.flags[slot] & m);
    let hits = 0;
    for (let q = from[slot]; q < to[slot]; q++) if (data.flags[order[q]] & m) hits++;
    return hits / (to[slot] - from[slot]);
  }
  function target(slot) {
    const s = revealed[slot] ? strength(slot) : 0;
    let y = REST, a = paint.base, b = paint.hot, mix = 0;
    if (s > 0) { y = REST + (per === 1 ? 0.6 + 0.6 * s : 0.55 + 3.1 * s); mix = per === 1 ? 1 : Math.min(1, 0.6 + s); }
    if (slot === hovered) y += 0.35;
    if (picked.has(slot)) { a = b = paint.pick; y += 1.1; }
    aim.y[slot] = y;
    aim.r[slot] = a.r + (b.r - a.r) * mix; aim.g[slot] = a.g + (b.g - a.g) * mix; aim.b[slot] = a.b + (b.b - a.b) * mix;
    if (slot === hovered && !picked.has(slot)) { aim.r[slot] += (1 - aim.r[slot]) * 0.35; aim.g[slot] += (1 - aim.g[slot]) * 0.35; aim.b[slot] += (1 - aim.b[slot]) * 0.35; }
  }
  const retarget = () => { for (let i = 0; i < count; i++) target(i); };

  /* ---- camera ---- */
  const HOME = { turn: -0.44, tilt: 0.76, zoom: 1 };
  const view = { ...HOME }, want = { ...HOME };
  let inset = { left: 0, top: 0, right: 0, bottom: 0 }, W = 1, H = 1, reach = 50;
  const spot = new THREE.Vector3();
  function place(cam, turn, tilt, dist) {
    cam.position.set(Math.sin(turn) * Math.cos(tilt) * dist, Math.sin(tilt) * dist, Math.cos(turn) * Math.cos(tilt) * dist);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
  }
  function fit() {
    const fw = Math.max(120, W - inset.left - inset.right), fh = Math.max(120, H - inset.top - inset.bottom);
    free.aspect = camera.aspect = fw / fh;
    free.updateProjectionMatrix();
    let lo = 5, hi = 3000, middle = [0, 0];
    for (let i = 0; i < 26; i++) {
      const mid = (lo + hi) / 2;
      place(free, HOME.turn, HOME.tilt, mid);
      const box = [9, -9, 9, -9];
      let behind = false;
      for (const x of [-1, 1]) for (const z of [-1, 1]) for (const y of [0, 2.4]) {
        spot.set(x * (bounds.x + 0.4), y, z * (bounds.z + 0.6)).project(free);
        if (spot.z > 1) behind = true;
        box[0] = Math.min(box[0], spot.x); box[1] = Math.max(box[1], spot.x); box[2] = Math.min(box[2], spot.y); box[3] = Math.max(box[3], spot.y);
      }
      if (!behind && box[1] - box[0] < 1.96 && box[3] - box[2] < 1.96) { hi = mid; middle = [(box[0] + box[1]) / 2, (box[2] + box[3]) / 2]; } else lo = mid;
    }
    reach = hi;
    camera.setViewOffset(fw, fh, middle[0] * fw / 2 - inset.left, -middle[1] * fh / 2 - inset.top, W, H);
  }
  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    W = w; H = h;
    renderer.setSize(w, h);
    if (data) { arrange(); retarget(); }
    wake();
  }

  /* ---- the sweep ---- */
  let sweep = null;
  function startSweep(loop) {
    if (reduced.matches) { revealed.fill(loop ? 0 : 1); retarget(); sweep = null; return wake(); }
    revealed.fill(0);
    retarget();
    sweep = { t: loop ? 0 : -0.12, loop };
    wake();
  }

  /* ---- one frame ---- */
  const m4 = new THREE.Matrix4();
  let raf = 0, last = 0, seen = true, slow = 0, frames = 0;
  function wake() { if (!raf && seen) { last = performance.now(); raf = requestAnimationFrame(frame); } }
  function frame(t) {
    raf = 0;
    const gap = t - last, dt = Math.min(0.04, Math.max(0.001, gap / 1000));
    last = t;
    if (gap > 45 && gap < 500) slow++; // longer gaps mean a hidden tab, not a slow computer
    if (++frames === 40 && slow > 20) { renderer.setPixelRatio(1); renderer.shadowMap.enabled = false; material.needsUpdate = floor.material.needsUpdate = true; }
    let moving = false, edge = null;
    if (sweep) {
      moving = true;
      sweep.t += dt / (sweep.loop ? 1.7 : 1.5);
      const span = bounds.x + 2;
      edge = -span + 2 * span * sweep.t;
      beam.visible = sweep.t >= 0;
      beam.position.set(edge, 0, 0);
      beam.scale.set(1, 3.4, bounds.z * 2 + 3);
      if (sweep.t > 1) { if (sweep.loop) sweep.t = -0.05; else { sweep = null; beam.visible = false; revealed.fill(1); retarget(); } }
    } else beam.visible = false;
    if (mesh && data) {
      const slide = reduced.matches ? 1 : 1 - Math.exp(-dt * 7), tint = reduced.matches ? 1 : 1 - Math.exp(-dt * 11), M = mesh.instanceMatrix.array, C = mesh.instanceColor.array;
      for (let i = 0; i < count; i++) {
        if (sweep && !sweep.loop && !revealed[i] && now.x[i] < edge) { revealed[i] = 1; target(i); }
        const dx = aim.x[i] - now.x[i], dz = aim.z[i] - now.z[i], dy = aim.y[i] - now.y[i];
        now.x[i] += dx * slide; now.z[i] += dz * slide;
        if (reduced.matches) now.y[i] = aim.y[i];
        else { now.vy[i] += (dy * 150 - now.vy[i] * 15) * dt; now.y[i] += now.vy[i] * dt; }
        for (const k of ["r", "g", "b"]) now[k][i] += (aim[k][i] - now[k][i]) * tint;
        if (Math.abs(dx) + Math.abs(dz) + Math.abs(dy) + Math.abs(now.vy[i]) * 0.2 + Math.abs(aim.g[i] - now.g[i]) > 0.012) moving = true;
        const q = edge == null ? 9 : now.x[i] - edge, bump = edge == null ? 0 : Math.exp(-q * q / 2.4), o = i * 16, c = i * 3;
        m4.makeTranslation(now.x[i], now.y[i] + bump * 0.7, now.z[i]).toArray(M, o);
        C[c] = now.r[i] + (1 - now.r[i]) * bump * 0.7; C[c + 1] = now.g[i] + (1 - now.g[i]) * bump * 0.7; C[c + 2] = now.b[i] + (1 - now.b[i]) * bump * 0.7;
      }
      mesh.count = count;
      mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
    }
    const ease = reduced.matches ? 1 : 1 - Math.exp(-dt * 6);
    for (const k of ["turn", "tilt", "zoom"]) { const d = want[k] - view[k]; view[k] += d * ease; if (Math.abs(d) > 0.0008) moving = true; }
    place(camera, view.turn, view.tilt, reach / view.zoom);
    renderer.render(scene, camera);
    drawLabels();
    if (moving) wake();
  }
  function drawLabels() {
    const kept = [];
    for (const p of plots) {
      if (p.label == null) continue;
      spot.set(p.x, 0, p.z).project(camera);
      const x = (spot.x + 1) / 2 * W, y = (1 - spot.y) / 2 * H, w = p.w || (p.w = p.el.offsetWidth), box = [x - w / 2, y - 9, x + w / 2, y + 9];
      const clash = kept.some((k) => box[0] < k[2] + 6 && box[2] > k[0] - 6 && box[1] < k[3] && box[3] > k[1]) || box[0] < inset.left - 10 || box[2] > W;
      p.el.style.visibility = clash ? "hidden" : "visible";
      p.el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-50%)`;
      if (!clash) kept.push(box);
    }
    const placed = [];
    for (const [slot, el] of picked) {
      spot.set(now.x[slot], Math.max(0, now.y[slot]), now.z[slot]).project(camera);
      const x = (spot.x + 1) / 2 * W, w = el.offsetWidth;
      let y = (1 - spot.y) / 2 * H;
      for (const p of placed) if (Math.abs(p.x - x) < (p.w + w) / 2 + 4 && Math.abs(p.y - y) < 32) y = p.y - 34;
      placed.push({ x, y, w });
      el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-100%)`;
      el.style.visibility = revealed[slot] ? "visible" : "hidden";
    }
  }

  /* ---- pointer ---- */
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function under(e) {
    if (!mesh || !data || sweep) return -1;
    const r = canvas.getBoundingClientRect();
    ndc.set((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObject(mesh, false).find((h) => h.point.y >= 0);
    return hit && hit.instanceId < count ? hit.instanceId : -1;
  }
  const describe = (slot) => slot < 0 ? null : { rows: [...order.subarray(from[slot], to[slot])], group: plots[home[slot]].label };
  function hover(slot, e) {
    if (slot !== hovered) {
      const old = hovered;
      hovered = slot;
      if (old >= 0 && old < count) target(old);
      if (slot >= 0) target(slot);
      canvas.style.cursor = slot >= 0 ? "pointer" : "grab";
      wake();
    }
    onHover(describe(slot), e);
  }
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, turn: want.turn, tilt: want.tilt, moved: false }; if (e.pointerType === "mouse") canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return hover(under(e), e);
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    if (!drag.moved) { drag.moved = true; hover(-1, e); canvas.style.cursor = "grabbing"; }
    want.turn = drag.turn - dx * 0.006;
    want.tilt = Math.min(1.45, Math.max(0.3, drag.tilt + dy * 0.004));
    wake();
  });
  const release = (e) => {
    if (drag && !drag.moved && e.type === "pointerup") {
      const slot = under(e);
      if (slot >= 0) onPick(describe(slot));
      if (e.pointerType !== "mouse") hover(slot, e);
    }
    drag = null;
    canvas.style.cursor = "grab";
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", (e) => { if (!drag) hover(-1, e); });
  new ResizeObserver(resize).observe(host);
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) wake(); }).observe(host);

  let pinned = [];
  function unpin() { pinned = []; picked.clear(); pins.replaceChildren(); }
  function pin(rows) {
    pinned = rows;
    for (const { row, name } of rows) {
      let slot = per === 1 ? row : -1;
      if (per > 1) { const at = order.indexOf(row); for (let i = 0; i < count; i++) if (at >= from[i] && at < to[i]) { slot = i; break; } }
      if (slot < 0 || slot >= count || picked.has(slot)) continue;
      const el = document.createElement("span");
      el.textContent = name;
      pins.append(el);
      picked.set(slot, el);
    }
    retarget();
  }
  resize();
  let fresh = true;
  return {
    /* data: { n, flags?, checks?, raised?, groups } */
    show(next, { group = null, busy = false, focus = null } = {}) {
      const grew = !data || data.n !== next.n;
      data = next; by = group; lens = focus; hovered = -1; unpin();
      arrange();
      if (grew) for (let i = 0; i < count; i++) {
        now.x[i] = aim.x[i]; now.z[i] = aim.z[i]; now.vy[i] = 0;
        now.y[i] = reduced.matches ? REST : -0.05 - 0.09 * Math.hypot(aim.x[i], aim.z[i]);
        now.r[i] = paint.base.r; now.g[i] = paint.base.g; now.b[i] = paint.base.b;
      }
      if (fresh && !reduced.matches) { fresh = false; view.turn = -1.15; view.tilt = 1.05; view.zoom = 0.8; }
      Object.assign(want, HOME);
      if (busy) startSweep(true);
      else if (next.flags) startSweep(false);
      else { sweep = null; revealed.fill(0); retarget(); wake(); }
      return per;
    },
    scan() { if (data) startSweep(true); },
    group(i) { by = i; hovered = -1; const keep = pinned; unpin(); arrange(); pin(keep); wake(); },
    lens(name) { lens = name; tag(); retarget(); wake(); },
    /* rows: [{ row, name }] */
    point(rows) { unpin(); pin(rows); wake(); },
    inset(next) { inset = next; if (data) fit(); wake(); },
    zoom(by2) { want.zoom = by2 ? Math.min(5, Math.max(0.6, want.zoom * by2)) : 1; if (!by2) Object.assign(want, HOME); wake(); },
    turn(d) { want.turn += d; wake(); },
  };
}
