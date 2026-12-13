const $ = (s) => document.querySelector(s),
  all = (s) => [...document.querySelectorAll(s)];
const paths = {
  pin: "M19 10Q19 15 12 22Q5 15 5 10A7 7 0 1 1 19 10M14.4 10a2.4 2.4 0 1 1-4.8 0a2.4 2.4 0 1 1 4.8 0",
  ne: "M5 19L19 5M6 5H19V18",
  right: "M3 12H21M14 5L21 12L14 19",
  down: "M12 3V21M5 14L12 21L19 14",
  download: "M12 3V15M7 10L12 15L17 10M4 15V20H20V15",
  menu: "M3 7H21M3 16H21",
  close: "M5 5L19 19M19 5L5 19",
};
const icon = (k) =>
  '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24"><path d="' +
  paths[k] +
  '"/></svg>';
all("[data-i]").forEach((i) => (i.outerHTML = icon(i.dataset.i)));
function startWave(canvas) {
  const url = "/assets/portfolio/wave.js?v=2";
  const hero = canvas.closest(".hero");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const toggle = $("#motion");
  const img = $(".profile");
  let paused = motion.matches, visible = false;
  let worker, transferred = false, pixels, size;
  let send = () => {};
  function sync() {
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
    send({type: "run", value: !paused && visible && !document.hidden});
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, devicePixelRatio * 1.25);
    const width = Math.round(w * ratio), height = Math.round(h * ratio);
    if (size && size.width === width && size.height === height && size.mobile === (w < 520)) return;
    size = {type: "size", width, height, mobile: w < 520};
    send(size);
  }
  function start(sendMessage) {
    send = sendMessage;
    size = null;
    resize();
    if (pixels) send({type: "photo", pixels});
    sync();
  }
  const observer = new ResizeObserver(resize);
  const visibility = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  });
  function observe() {
    observer.observe(canvas);
    visibility.observe(canvas);
  }
  function fallback() {
    send = () => {};
    if (worker) {
      worker.onerror = null;
      worker.terminate();
      worker = null;
    }
    // A transferred canvas cannot be reclaimed after worker startup fails.
    if (transferred) {
      observer.disconnect();
      visibility.disconnect();
      const replacement = canvas.cloneNode(false);
      canvas.replaceWith(replacement);
      canvas = replacement;
      observe();
    }
    const script = document.createElement("script");
    script.src = url;
    script.onload = () => start(createWave(canvas));
    script.onerror = () => { toggle.hidden = true; };
    document.head.appendChild(script);
  }
  observe();
  if (window.Worker && window.OffscreenCanvas && canvas.transferControlToOffscreen) {
    try {
      worker = new Worker(url);
      worker.onerror = fallback;
      const surface = canvas.transferControlToOffscreen();
      transferred = true;
      worker.postMessage({type: "init", canvas: surface}, [surface]);
      start(message => worker.postMessage(message));
    } catch {
      fallback();
    }
  } else fallback();

  // Sample the original photograph once. Only the small pixel grid crosses threads.
  if (img) img.decode().then(() => {
    const size = 132;
    const sample = document.createElement("canvas");
    sample.width = sample.height = size;
    const context = sample.getContext("2d");
    if (!context) return;
    context.imageSmoothingQuality = "high";
    // Center the face using the approved crop, relative to the source size.
    const side = (Math.min(img.naturalWidth, img.naturalHeight) * 1060) / 1168;
    context.drawImage(
      img,
      (img.naturalWidth * 50) / 1168,
      (img.naturalHeight * 90) / 1188,
      side,
      side,
      0,
      0,
      size,
      size,
    );
    pixels = context.getImageData(0, 0, size, size).data;
    send({type: "photo", pixels});
  }).catch(() => { /* Keep the wave if the photo cannot be decoded. */ });

  let pointerFrame = 0, px, py;
  function point() {
    pointerFrame = 0;
    if (paused || !visible) return;
    const r = canvas.getBoundingClientRect();
    const x = ((px - r.left) * 680) / r.width;
    const y = ((py - r.top) * 460) / r.height;
    send({type: "pointer", x, y, inside: x >= 0 && x <= 680 && y >= 0 && y <= 460});
  }
  hero.addEventListener("pointermove", e => {
    if (paused || !visible) return;
    px = e.clientX;
    py = e.clientY;
    if (!pointerFrame) pointerFrame = requestAnimationFrame(point);
  }, {passive: true});
  for (const event of ["pointerleave", "pointercancel", "pointerup"]) {
    hero.addEventListener(event, () => {
      cancelAnimationFrame(pointerFrame);
      pointerFrame = 0;
      send({type: "pointer", x: 0, y: 0, inside: false});
    });
  }
  toggle.onclick = () => {
    paused = !paused;
    sync();
  };
  motion.addEventListener("change", () => {
    paused = motion.matches;
    send({type: "reset"});
    sync();
  });
  document.addEventListener("visibilitychange", sync);
}
if ($(".hero canvas")) startWave($(".hero canvas"));
function setupNavigation() {
  const menu = $("header .menu");
  const nav = $("#primary-nav");
  const mobile = matchMedia("(max-width: 760px)");
  const contact = $("header .btn");
  function toggle(open) {
    nav.classList.toggle("show", open);
    menu.setAttribute("aria-expanded", String(open));
    menu.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    menu.innerHTML = icon(open ? "close" : "menu");
    if (open) nav.scrollTop = 0;
  }
  function layout() {
    const focused = document.activeElement;
    toggle(false);
    // Keep the tab sequence aligned with the visible header at both sizes.
    if (mobile.matches) {
      menu.after(nav);
      if (nav.contains(focused)) menu.focus({preventScroll: true});
    } else {
      contact.before(nav);
      if (focused === menu || nav.contains(focused)) {
        (focused === menu ? nav.querySelector("a") : focused).focus({preventScroll: true});
      }
    }
  }
  layout();
  const activeLink = nav.querySelector(".active");
  if (activeLink && !activeLink.hasAttribute("aria-current")) {
    activeLink.setAttribute("aria-current", activeLink.pathname === location.pathname && !activeLink.hash ? "page" : "location");
  }
  mobile.addEventListener("change", layout);
  menu.addEventListener("click", () => toggle(!nav.classList.contains("show")));
  nav.addEventListener("click", e => {
    if (e.target.closest("a") && mobile.matches) toggle(false);
  });
  function dismiss(e) {
    const path = e.composedPath();
    if (nav.classList.contains("show") && !path.includes(nav) && !path.includes(menu)) toggle(false);
  }
  document.addEventListener("click", dismiss);
  document.addEventListener("focusin", dismiss);
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && nav.classList.contains("show")) {
      toggle(false);
      menu.focus({preventScroll: true});
    }
  });
  window.addEventListener("pageshow", e => {
    if (e.persisted) toggle(false);
  });
}
setupNavigation();

if ($("#home")) {
  const header = $("header");
  const links = all("#primary-nav a");
  const sections = links.map(a => document.getElementById(a.hash.slice(1))).filter(Boolean);
  let pending, timer;
  for (const section of sections) section.tabIndex = -1;

  function active() {
    const top = header.getBoundingClientRect().bottom;
    const threshold = top + Math.min(210, (innerHeight - top) * 0.25);
    const atEnd = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    let current = sections[0];
    for (const section of sections) {
      if (section.getBoundingClientRect().top <= threshold) current = section;
    }
    // On tall screens the last section cannot scroll up to the header.
    if (atEnd) {
      const target = sections.find(s => "#" + s.id === location.hash);
      current = target && target.getBoundingClientRect().top >= top - 2
        ? target : sections[sections.length - 1];
    }
    links.forEach(a => {
      const selected = a.hash === "#" + (pending || current).id;
      if (selected === a.classList.contains("active")) return;
      a.classList.toggle("active", selected);
      if (selected) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }

  function settle() {
    clearTimeout(timer);
    pending = null;
    active();
  }
  // Keep the chosen tab stable while native smooth scrolling crosses other sections.
  document.addEventListener("click", e => {
    const link = e.target.closest('a[href^="#"]');
    if (!link || e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    pending = sections.find(s => "#" + s.id === link.hash);
    clearTimeout(timer);
    if (pending) timer = setTimeout(settle, 220);
    active();
  });
  window.addEventListener("scroll", () => {
    if (!pending) return active();
    clearTimeout(timer);
    timer = setTimeout(settle, 130);
  }, { passive: true });
  for (const event of ["wheel", "touchstart", "keydown"]) {
    window.addEventListener(event, () => { if (pending) settle(); }, { passive: true });
  }
  for (const event of ["resize", "pageshow", "hashchange"]) window.addEventListener(event, active);
  new ResizeObserver(active).observe($("main"));
  active();
}
// Keep bookmarks to the previous, expanded home gallery working.
if ($("#home")) {
  function openLegacyGallery() {
    if (location.hash === "#all") location.replace("/projects/");
  }
  window.addEventListener("hashchange", openLegacyGallery);
  openLegacyGallery();
}

// Scope project navigation to the list that opened this page.
function projectNavigation() {
  const collections = ["/projects/", "/powerbi/", "/tableau/", "/posts/"];
  const from = document.referrer && new URL(document.referrer);
  const local = from && from.origin === location.origin;
  const source = local && collections.includes(from.pathname) ? from.pathname + from.search : "";
  const key = "portfolio:results";
  const current = location.pathname;
  const state = history.state?.portfolioResults;
  let results = state;
  if (!results && local) {
    try {
      const pending = JSON.parse(sessionStorage.getItem(key));
      if (pending?.next === current && (source || from.pathname) === (pending.previous || pending.source)) {
        results = pending;
        sessionStorage.removeItem(key);
      }
    } catch {
      // Referrer-based return links remain available without session storage.
    }
  }
  const back = path => {
    for (const link of all('.casebar > a, .endcase > a:first-child')) {
      link.href = path + "#project=" + encodeURIComponent(current);
      link.lastChild.textContent = " Back to results";
    }
  };
  if (source) back(source);
  if (!Array.isArray(results?.items) || typeof results.source !== "string" ||
      !collections.includes(results.source.split("?")[0])) return;
  const items = results.items;
  if (!items.every(item => typeof item?.title === "string" &&
      typeof item.path === "string" && /^\/(?!\/)/.test(item.path) &&
      !item.path.includes("\\") && new URL(item.path, location.origin).pathname === item.path)) return;
  const position = items.findIndex(item => item.path === current);
  if (position < 0) return;
  back(results.source);
  try {
    history.replaceState({...history.state, portfolioResults:results}, "");
  } catch {
    // A restricted history API should not prevent navigation.
  }
  const previous = $('.casebar [aria-label="Previous project"]');
  const next = $('.casebar [aria-label="Next project"]');
  const footer = $(".endcase > a:last-child");
  const total = items.length;
  $(".casebar div > span").textContent = String(position + 1).padStart(2, "0") + " / " + total;
  if (total === 1) {
    previous.hidden = next.hidden = footer.hidden = true;
    return;
  }
  function connect(link, item) {
    link.href = item.path;
    link.title = item.title;
    link.addEventListener("click", e => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey) return;
      try {
        sessionStorage.setItem(key, JSON.stringify({...results, previous:current, next:item.path}));
      } catch {
        // Keep the link usable even when storage is unavailable.
      }
    });
  }
  const following = items[(position + 1) % total];
  connect(previous, items[(position + total - 1) % total]);
  connect(next, following);
  connect(footer, following);
  footer.querySelector("b").textContent = following.title;
}
if ($(".study")) projectNavigation();
