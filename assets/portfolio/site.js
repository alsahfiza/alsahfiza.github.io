const $ = (s) => document.querySelector(s),
  all = (s) => [...document.querySelectorAll(s)];
const paths = {
  pin: "M19 10Q19 15 12 22Q5 15 5 10A7 7 0 1 1 19 10M14.4 10a2.4 2.4 0 1 1-4.8 0a2.4 2.4 0 1 1 4.8 0",
  ne: "M5 19L19 5M6 5H19V18",
  right: "M3 12H21M14 5L21 12L14 19",
  down: "M12 3V21M5 14L12 21L19 14",
  download: "M12 3V15M7 10L12 15L17 10M4 15V20H20V15",
  menu: "M3 7H21M3 16H21",
};
const icon = (k) =>
  '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24"><path d="' +
  paths[k] +
  '"/></svg>';
all("[data-i]").forEach((i) => (i.outerHTML = icon(i.dataset.i)));
function drawGrid(g) {
  let fade = g.createLinearGradient(0, 0, 680, 0);
  for (let [p, a] of [
    [0, 0],
    [0.25, 0.1],
    [0.88, 0.1],
    [1, 0],
  ])
    fade.addColorStop(p, "rgba(0,100,85," + a + ")");
  g.strokeStyle = fade;
  g.lineWidth = 0.6;
  g.beginPath();
  for (let x = 40; x < 680; x += 60) {
    g.moveTo(x, 53);
    g.lineTo(x, 404);
  }
  for (let y = 48; y < 430; y += 60) {
    g.moveTo(12, y);
    g.lineTo(680, y);
  }
  g.stroke();
  g.fillStyle = "#659d93";
  for (let [x, y] of [
    [160, 108],
    [520, 48],
    [580, 348],
    [220, 408],
    [640, 168],
  ]) {
    g.fillRect(x - 4, y, 9, 1);
    g.fillRect(x, y - 4, 1, 9);
  }
}
function startWave(canvas) {
  const g = canvas.getContext("2d"),
    hero = canvas.closest(".hero");
  if (!g) return;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const toggle = $("#motion");
  let paused = motion.matches,
    visible = false,
    elapsed = 0,
    last = null,
    frame = 0;
  let points = [],
    mobile,
    mx = 0,
    my = 0,
    strength = 0,
    hover = false;
  const tau = 2 * Math.PI;
  const smooth = (x) => {
    x = Math.max(0, Math.min(1, x));
    return x * x * (3 - 2 * x);
  };
  const gaussian = (x) => Math.exp(-x * x);
  // Sample the same vector outline used by the header, preserving its proportions.
  function prepare() {
    const shape = new Path2D($(".logo path").getAttribute("d"));
    const logo = [];
    const scale = Math.min(
      5.1,
      (canvas.clientHeight / canvas.clientWidth) * 7.7,
    );
    const step = (mobile ? 4.9 : 3.75) / scale;
    for (let x = 0; x < 83; x += step)
      for (let y = 0; y < 40; y += step) {
        const dot = (x - 79) ** 2 + (y - 33) ** 2 <= 16;
        if (dot || g.isPointInPath(shape, x, y))
          logo.push({
            x: 316 + (x - 41) * scale,
            y: 222 + (y - 20) * scale,
            dot,
          });
      }
    const cols = mobile ? 104 : 142,
      rows = mobile ? 60 : 86;
    points = [];
    for (let j = 0; j <= rows; j++)
      for (let i = 0; i <= cols; i++) {
        const u = i / cols,
          v = j / rows;
        const x = 4 + u * 626 + v * 83 - 48;
        const y =
          203 +
          133 * v -
          161 *
            gaussian((u - 0.71 + 0.22 * v) / 0.153) *
            gaussian((v - 0.27) / 0.46) -
          82 *
            gaussian((u - 0.38 - 0.06 * v) / 0.13) *
            gaussian((v - 0.1) / 0.4) +
          56 * Math.sin(9 * u + v * 5 - 0.8) -
          70 * gaussian((u - 0.78) / 0.18) * v;
        const a = -7 * u + 2 * v,
          b = 8 * u + 4 * v;
        points.push({
          x,
          y,
          u,
          v,
          edge: Math.min(1, u * 5, (1 - u) * 6),
          sin: 17 * Math.cos(a) - 10 * Math.sin(b),
          cos: 17 * Math.sin(a) + 10 * Math.cos(b),
          pulse: u + 0.05 * Math.cos(5 * v),
          target: null,
        });
      }
    // Pair nearby columns, then order vertically to avoid crossing particle trails.
    const ordered = points.slice().sort((a, b) => a.x - b.x);
    for (let k = 0; k < logo.length;) {
      let end = k + 1;
      while (end < logo.length && logo[end].x === logo[k].x) end++;
      const column = [];
      for (let n = k; n < end; n++)
        column.push(
          ordered[Math.floor(((n + 0.5) * ordered.length) / logo.length)],
        );
      column
        .sort((a, b) => a.y - b.y)
        .forEach((p, n) => (p.target = logo[k + n]));
      k = end;
    }
  }
  function draw() {
    g.setTransform(canvas.width / 680, 0, 0, canvas.height / 460, 0, 0);
    g.clearRect(0, 0, 680, 460);
    drawGrid(g);
    const phase = (tau * elapsed) / 6,
      s = Math.sin(phase),
      c = Math.cos(phase);
    const time = elapsed % 18;
    const morph = smooth((time - 9) / 2) * (1 - smooth((time - 12.6) / 2));
    const scan = (1.4 * (elapsed % 6)) / 6 - 0.19;
    const bins = Array.from({ length: 36 }, () => new Path2D());
    const shift = 7 * Math.sin(phase);
    for (const p of points) {
      const dest = p.target;
      if (!dest && morph === 1) continue;
      let x = p.x + shift * (1 - p.v * 0.7),
        y = p.y + p.sin * s + p.cos * c;
      if (dest && morph) {
        x += (dest.x - x) * morph;
        y += (dest.y - y) * morph;
      }
      if (strength > 0.001) {
        const dx = x - mx,
          dy = y - my,
          d2 = dx * dx + dy * dy;
        if (d2 < 8100) {
          const force = strength * 0.98 * (1 - d2 / 8100) ** 3;
          x += dx * force;
          y += dy * force;
        }
      }
      const delta = p.pulse - scan;
      const pulse =
        Math.abs(delta) < 0.1 ? gaussian(delta / 0.046) * (1 - morph) : 0;
      const target = dest ? morph : 0;
      const alpha = p.edge * (0.39 + 0.61 * p.v) * (1 - morph) + target * 0.96;
      if (alpha < 0.04) continue;
      const color =
        dest?.dot && morph > 0.5
          ? 3
          : pulse > 0.64
            ? 3
            : pulse > 0.17
              ? 2
              : p.v < 0.46
                ? 1
                : 0;
      const radius =
        (mobile ? 1.23 : 1) *
          (0.96 + p.v * 0.63 + 0.52 * pulse) *
          (1 - target) +
        target * (mobile ? 1.94 : 1.5);
      const bin = bins[color * 9 + Math.round(alpha * 8)];
      bin.moveTo(x + radius, y);
      bin.arc(x, y, radius, 0, tau);
    }
    const colors = ["#066e60", "#168e80", "#12b39b", "#35e3bc"];
    bins.forEach((path, i) => {
      g.fillStyle = colors[Math.floor(i / 9)];
      g.globalAlpha = (i % 9) / 8;
      g.fill(path);
    });
    g.globalAlpha = 1;
  }
  function tick(now) {
    frame = requestAnimationFrame(tick);
    const dt = last === null ? 0 : now - last;
    if (last !== null && dt < (mobile ? 39 : 31)) return;
    elapsed += Math.min(dt, 80) / 1000;
    last = now;
    strength += ((hover ? 1 : 0) - strength) * 0.28;
    draw();
  }
  function sync() {
    cancelAnimationFrame(frame);
    last = null;
    toggle.hidden = false;
    toggle.setAttribute(
      "aria-label",
      paused ? "Play animation" : "Pause animation",
    );
    toggle.title = toggle.getAttribute("aria-label");
    toggle.innerHTML =
      '<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="' +
      (paused ? "M4 2L14 8L4 14Z" : "M4 2H7V14H4ZM9 2H12V14H9Z") +
      '"/></svg>';
    if (!paused && visible && !document.hidden)
      frame = requestAnimationFrame(tick);
  }
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    mobile = w < 520;
    const ratio = Math.min(2, devicePixelRatio * 1.25);
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    prepare();
    draw();
  }
  hero.addEventListener(
    "pointermove",
    (e) => {
      if (paused || !visible) return;
      const r = canvas.getBoundingClientRect();
      mx = ((e.clientX - r.left) * 680) / r.width;
      my = ((e.clientY - r.top) * 460) / r.height;
      hover = mx >= 0 && mx <= 680 && my >= 0 && my <= 460;
    },
    { passive: true },
  );
  for (const event of ["pointerleave", "pointercancel", "pointerup"])
    hero.addEventListener(event, () => (hover = false));
  toggle.onclick = () => {
    paused = !paused;
    hover = false;
    sync();
  };
  motion.addEventListener("change", () => {
    paused = motion.matches;
    hover = false;
    strength = 0;
    elapsed = 0;
    draw();
    sync();
  });
  document.addEventListener("visibilitychange", sync);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(canvas);
  new ResizeObserver(resize).observe(canvas);
}
if ($(".hero canvas")) startWave($(".hero canvas"));
$(".menu").onclick = () =>
  $(".menu").setAttribute("aria-expanded", $("nav").classList.toggle("show"));
$("header").onclick = (e) => {
  if (e.target.closest("a")) {
    $("nav").classList.remove("show");
    $(".menu").setAttribute("aria-expanded", "false");
  }
};

if ($("#home")) {
  const sections = all("main>[id]");
  function active() {
    let current = sections
      .filter((s) => s.getBoundingClientRect().top < 160)
      .pop();
    all("nav a").forEach((a) =>
      a.classList.toggle("active", a.hash === "#" + current?.id),
    );
  }
  window.addEventListener("scroll", active, { passive: true });
  active();
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("nav").classList.contains("show")) {
    $(".menu").click();
    $(".menu").focus();
  }
});
const field = $("#filters input");
if (field) {
  const cards = all(".card"),
    buttons = all("#filters button"),
    toggle = $("#toggle");
  let filter = $("#filters").dataset.category;
  let expanded = !toggle || location.hash === "#all";
  if (toggle && expanded)
    document.querySelector("#projects").scrollIntoView({ behavior: "instant" });
  function render() {
    $("#filters").hidden = !expanded;
    if (toggle) {
      toggle.setAttribute("aria-expanded", String(expanded));
      toggle.innerHTML =
        (expanded ? "Selected projects" : "View all projects") + icon("right");
    }
    const query = field.value.toLowerCase().trim();
    for (const button of buttons)
      button.setAttribute(
        "aria-pressed",
        String(button.textContent === filter),
      );
    let count = 0;
    for (const card of cards) {
      card.hidden = expanded
        ? (filter !== "All" && filter !== card.dataset.category) ||
          !card.dataset.search.toLowerCase().includes(query)
        : !card.dataset.rank;
      card.style.order = expanded ? "0" : card.dataset.rank;
      if (!card.hidden) count++;
    }
    $("#empty").hidden = count !== 0;
    $("#heading").textContent = expanded
      ? (filter === "All" ? "Projects" : filter) + " (" + count + ")"
      : "Selected projects";
  }
  buttons.forEach(
    (b) =>
      (b.onclick = () => {
        filter = b.textContent;
        render();
      }),
  );
  field.oninput = render;
  if (toggle)
    toggle.onclick = () => {
      expanded = !expanded;
      filter = "All";
      field.value = "";
      history.replaceState(null, "", expanded ? "#all" : "#projects");
      render();
      $("#projects").scrollIntoView();
    };
  window.addEventListener("hashchange", () => {
    if (toggle && location.hash === "#all") {
      expanded = true;
      render();
      $("#projects").scrollIntoView();
    }
  });
  window.addEventListener("pageshow", render);
  render();
}
