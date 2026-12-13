(() => {
  const one = (s) => document.querySelector(s),
    many = (s) => Array.from(document.querySelectorAll(s));
  const paths = {
    back: "M21 12H3m7-7-7 7 7 7",
    left: "M15 6l-6 6 6 6",
    right: "M9 6l6 6-6 6",
    zoom: "M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6",
    people:
      "M15 21v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M12 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0m4-4a4 4 0 0 1 0 8m1 3q5 1 5 7",
    book: "M12 6Q8 3 2 4v15q6-1 10 2 4-3 10-2V4q-6-1-10 2v15",
    cap: "M1 9l11-5 11 5-11 5L1 9m5 3v5q6 5 12 0v-5m4-2v7",
    calendar:
      "M4 5H20Q21 5 21 7V19Q21 21 19 21H5Q3 21 3 19V7Q3 5 4 5M7 3v4M17 3v4M3 10h18M8 14h2m4 0h2m-8 3h2",
    sales: "M3 3v18h18M7 16v-5m5 5V6m5 10V9",
    profit: "M3 18l7-8 4 4 7-9M14 5h7v7",
    ratio:
      "M4 20L20 4M10 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0M20 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    code: "M7 7l-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
    report: "M6 2h8l5 5v15H5V2h1m8 0v6h5M9 12h6M9 16h4",
    globe:
      "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2q-9 10 0 20 9-10 0-20",
    tableau:
      "M12 1v5M9.5 3.5h5M12 7v10M7 12h10M12 18v5M9.5 20.5h5M1 12h5M3.5 9.5v5M18 12h5m-2.5-2.5v5M5 4v4M3 6h4M19 4v4m-2-2h4M5 16v4m-2-2h4M19 16v4m-2-2h4",
    python: "M8 7l-5 5 5 5m8-10 5 5-5 5M14 3l-4 18",
  };
  many("[data-glyph]").forEach((el) => {
    const key = el.dataset.glyph;
    const shape =
      key === "power-bi"
        ? '<g stroke="none"><rect x="14" y="1" width="7" height="22" rx="1.5" fill="#e6ab09"/><rect x="8" y="6" width="7" height="17" rx="1.5" fill="#f4be10"/><rect x="2" y="11" width="7" height="12" rx="1.5" fill="#ffda49"/></g>'
        : '<path d="' + paths[key] + '"/>';
    el.innerHTML =
      '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="' +
      (key === "tableau"
        ? "#286399"
        : key === "python"
          ? "#21517a"
          : "currentColor") +
      '" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' +
      shape +
      "</svg>";
  });
  const dialog = one(".viewer"),
    photo = one(".pan img"),
    original = photo.src;
  function openPreview(img) {
    photo.src = img || original;
    photo.alt = img ? "Project figure" : one(".viewer b").textContent;
    photo.classList.remove("zoomed");
    dialog.showModal();
    photo.parentNode.scrollTo(0, 0);
  }
  many(".enlarge").forEach((el) => (el.onclick = () => openPreview()));
  many(".story article img").forEach((img) => {
    img.tabIndex = 0;
    img.setAttribute("role", "button");
    img.setAttribute("aria-label", "Enlarge figure");
    img.onclick = () => openPreview(img.src);
    img.onkeydown = (e) => {
      if (["Enter", " "].includes(e.key)) {
        e.preventDefault();
        img.click();
      }
    };
  });
  one(".viewer button").onclick = () => dialog.close();
  dialog.onclick = (e) => {
    if (e.target === dialog) dialog.close();
  };
  photo.onclick = () => {
    photo.classList.toggle("zoomed");
  };
  const full = one(".full");
  const heads = full
    ? many(".chapter")
    : many(".story article :is(h2,h3,h4):not(.report-detail,.report-step)");
  const links = heads.map((h, i) => {
    if (!h.id) h.id = "topic-" + i;
    const a = document.createElement("a");
    a.textContent = (
      full ? h.querySelector("h2,summary").textContent : h.textContent
    )
      .trim()
      .replace(/:$/, "");
    a.href = "#" + encodeURIComponent(h.id);
    one(".outline").append(a);
    if (full && h.contains(full))
      a.addEventListener("click", () => {
        full.open = true;
      });
    return a;
  });
  const rail = one(".rail");
  const outline = one(".outline");
  const compact = matchMedia("(max-width: 900px)");
  const toggle = document.createElement("button");
  toggle.className = "section-toggle";
  toggle.type = "button";
  toggle.setAttribute("aria-controls", outline.id);
  toggle.setAttribute("aria-expanded", "false");
  toggle.innerHTML = '<span class="section-count"></span><span class="section-name"></span>';
  outline.before(toggle);
  const topLink = one(".rail .return");
  topLink.setAttribute("aria-label", "Back to top");
  topLink.title = "Back to top";
  let active = -1;
  function revealCurrent() {
    const panel = compact.matches ? outline : rail;
    const link = links[active];
    if (!link || !panel.clientHeight) return;
    const box = panel.getBoundingClientRect();
    const item = link.getBoundingClientRect();
    if (item.top < box.top || item.bottom > box.bottom) {
      panel.scrollTop += item.top - box.top - (box.height - item.height) / 2;
    }
  }
  function followSection() {
    if (!compact.matches && !rail.matches(":hover, :focus-within")) revealCurrent();
  }
  rail.addEventListener("pointerleave", () => requestAnimationFrame(followSection));
  rail.addEventListener("focusout", () => requestAnimationFrame(followSection));
  function expand(open) {
    rail.classList.toggle("expanded", open);
    toggle.setAttribute("aria-expanded", String(open));
    if (open) {
      if (outline.getBoundingClientRect().bottom > window.innerHeight) {
        rail.parentElement.scrollIntoView({block: "start", behavior: "instant"});
      }
      revealCurrent();
    }
  }
  toggle.addEventListener("click", () => expand(!rail.classList.contains("expanded")));
  outline.addEventListener("click", e => {
    if (!compact.matches) return;
    const i = links.indexOf(e.target.closest("a"));
    if (i < 0) return;
    expand(false);
    const target = heads[i];
    if (!target.hasAttribute("tabindex")) target.tabIndex = -1;
    target.focus({preventScroll:true});
  });
  function closeOutside(e) {
    if (rail.classList.contains("expanded") && !rail.contains(e.target)) expand(false);
  }
  document.addEventListener("click", closeOutside);
  document.addEventListener("focusin", closeOutside);
  topLink.addEventListener("click", () => expand(false));
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && rail.classList.contains("expanded")) {
      expand(false);
      toggle.focus({preventScroll:true});
    }
  });
  function track() {
    const threshold = compact.matches ? one("header").offsetHeight + 108 : 162;
    let i = 0;
    heads.forEach((h, n) => {
      if (h.getBoundingClientRect().top <= threshold) i = n;
    });
    if (i === active || !links.length) return;
    if (active >= 0) links[active].removeAttribute("aria-current");
    active = i;
    const name = links[i].textContent;
    links[i].setAttribute("aria-current", "location");
    toggle.firstElementChild.textContent = (i + 1) + " / " + links.length;
    toggle.lastElementChild.textContent = name;
    toggle.setAttribute("aria-label", "Sections, " + (i + 1) + " of " + links.length + ", " + name);
    followSection();
  }
  compact.addEventListener("change", () => {
    expand(false);
    active = -1;
    links.forEach(link => link.removeAttribute("aria-current"));
    track();
  });
  window.addEventListener("scroll", track, {passive:true});
  window.addEventListener("resize", track);
  function fragmentTarget() {
    try {
      return document.getElementById(decodeURIComponent(location.hash.slice(1)));
    } catch {
      return null;
    }
  }
  function openReport() {
    if (!full || full.open) return;
    const target = fragmentTarget();
    if (target && (target.id === "report" || full.contains(target))) full.open = true;
  }
  window.addEventListener("hashchange", openReport);
  openReport();

  // Align a direct section link after fonts and notebook controls settle.
  // Leave manual scrolling and the browser's history restoration alone.
  const initial = fragmentTarget();
  const navigation = performance.getEntriesByType("navigation")[0];
  if (initial && one(".story").contains(initial) && navigation?.type === "navigate") {
    const pending = new AbortController();
    for (const event of ["pointerdown", "wheel", "touchstart", "keydown", "hashchange"]) {
      window.addEventListener(event, () => pending.abort(), {passive:true, signal:pending.signal});
    }
    window.addEventListener("load", async () => {
      await document.fonts.ready;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        if (!pending.signal.aborted && fragmentTarget() === initial) {
          initial.scrollIntoView({block:"start", behavior:"instant"});
        }
        pending.abort();
        track();
      }));
    }, {once:true});
  }
  window.addEventListener("load", track);
  track();
  const explorer = one("[data-chart]");
  if (explorer) {
    const edu = explorer.dataset.chart === "education";
    const data = edu
      ? [
          ["Universities", 11075935],
          ["Colleges", 1492793],
          ["Institutes", 60939],
        ]
      : [
          ["West", 725458, 108418, 14.9],
          ["East", 678781, 91523, 13.5],
          ["Central", 501240, 39706, 7.9],
          ["South", 391722, 46749, 11.9],
        ];
    const buttons = many(".plothead button");
    function draw(i) {
      buttons.forEach((b, j) =>
        b.setAttribute("aria-pressed", String(i === j)),
      );
      const values = data.map((d) => d[edu ? 1 : i + 1]),
        max = edu ? 12629667 : Math.max(...values);
      one(".plot").innerHTML = values
        .map((n, j) => {
          const formatted = edu
            ? i
              ? n.toLocaleString("en-US")
              : ((n * 100) / max).toFixed(1) + "%"
            : i === 2
              ? n.toFixed(1) + "%"
              : "$" + n.toLocaleString("en-US");
          return (
            "<div><span>" +
            data[j][0] +
            '</span><i style="--size:' +
            (n * 100) / max +
            '%"></i><b>' +
            formatted +
            "</b></div>"
          );
        })
        .join("");
    }
    buttons.forEach((b, i) => (b.onclick = () => draw(i)));
    draw(0);
  }
  const demo = one(".demo");
  if (demo) {
    const inputs = many(".demo input");
    function validate() {
      let failures = 0;
      inputs.forEach((input) => {
        const valid = /^[0-9]{10}$/.test(input.value);
        if (!valid) failures++;
        input.nextElementSibling.textContent = valid ? "Pass" : "Fail";
        input.nextElementSibling.classList.toggle("good", valid);
      });
      one(".demo .source").textContent =
        3 -
        failures +
        " passed · " +
        failures +
        " failed · Checked locally in this browser";
    }
    demo.oninput = validate;
    one(".reset").onclick = () => {
      inputs.forEach((i) => (i.value = i.defaultValue));
      validate();
    };
    validate();
  }
})();
