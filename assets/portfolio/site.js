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
function terrain() {
  const c = $("canvas"),
    g = c.getContext("2d"),
    w = c.clientWidth,
    h = c.clientHeight,
    r = Math.min(2, devicePixelRatio * 1.35);
  c.width = w * r;
  c.height = h * r;
  g.scale((r * w) / 680, (r * h) / 460);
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
  const G = (t) => Math.exp(-t * t);
  for (let j = 0; j <= 86; j++) {
    let v = j / 86;
    for (let i = 0; i <= 142; i++) {
      let u = i / 142,
        x = 4 + u * 626 + v * 83 - 48;
      let y =
        203 +
        133 * v -
        161 * G((u - 0.71 + 0.22 * v) / 0.153) * G((v - 0.27) / 0.46) -
        82 * G((u - 0.38 - 0.06 * v) / 0.13) * G((v - 0.1) / 0.4) +
        56 * Math.sin(9 * u + v * 5 - 0.8) -
        70 * G((u - 0.78) / 0.18) * v;
      let a = Math.min(1, u * 5, (1 - u) * 6) * (0.39 + 0.61 * v);
      g.fillStyle =
        "rgba(" +
        Math.floor(2 + 32 * (1 - v)) +
        "," +
        Math.floor(102 + 64 * (1 - v)) +
        "," +
        Math.floor(88 + 62 * (1 - v)) +
        "," +
        a +
        ")";
      g.beginPath();
      g.arc(x, y, 0.96 + v * 0.63, 0, Math.PI * 2);
      g.fill();
    }
  }
}
if ($("canvas")) new ResizeObserver(terrain).observe($("canvas"));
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
