(() => {
  const root = document.querySelector(".explorer");
  const find = s => root.querySelector(s);
  const gallery = find(".gallery");
  const cards = Array.from(gallery.children);
  const types = [...root.querySelectorAll("[data-type]")];
  const modes = [...root.querySelectorAll(".modes button")];
  const input = find("input");
  const select = find(".resultbar select");
  const basis = find("#yearBasis");
  const reset = find("#resetArchive");
  const params = new URLSearchParams(location.search);
  const valid = types.some(b => b.dataset.type === params.get("type"));
  let type = valid ? params.get("type") : root.dataset.start;
  let list = params.get("view") === "list";
  input.value = params.get("q") || "";
  select.value = params.get("sort") || "newest";
  if (!select.value) select.value = "newest";
  // Links shared before the date switch grouped by gallery year.
  basis.value = params.get("basis") === "gallery" ||
    (params.has("year") && !params.has("basis")) ? "gallery" : "original";
  const values = cards.flatMap(c => [Number(c.dataset.original), Number(c.dataset.group)]);
  const first = Math.min(...values);
  const last = Math.max(...values);
  const years = [];
  let year = "";
  for (let y = first; y <= last; y++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.year = String(y);
    btn.innerHTML = '<b></b><i></i><span>' + y + '</span>';
    btn.onclick = () => {
      year = year === btn.dataset.year ? "" : btn.dataset.year;
      render();
    };
    find(".years").append(btn);
    years.push(btn);
  }
  if (years.some(b => b.dataset.year === params.get("year"))) year = params.get("year");
  function normalize(text) {
    return text.toLowerCase().normalize("NFKC")
      .replace(/[\u064b-\u065f\u0670\u0640\u200e\u200f]/g, "")
      .replace(/[أإآٱ]/g, "ا").replace(/ى/g, "ي").replace(/ة/g, "ه")
      .replace(/[٠-٩]/g, digit => "٠١٢٣٤٥٦٧٨٩".indexOf(digit))
      .replace(/[-_،,؛:/]+/g, " ")
      .replace(/(^|\s)ال(?=با?ور|تابلو|بايثون|اكسل)/g, "$1")
      .replace(/(?:با?ور|پاور)\s*بي\s*اي|\bpower\s*bi\b|\bpbi\b/g, "powerbi")
      .replace(/تابلوه?|تابليو/g, "tableau")
      .replace(/بايثون|بايتون/g, "python")
      .replace(/اكسل|اكسيل/g, "excel")
      .replace(/داتا\s*ساينس|داتا\s*سانس|عل(?:م|وم)\s+البيانات/g, "data science")
      .replace(/(^|\s)ال(?=[ء-ي]{3})/g, "$1")
      .replace(/جوده\s+بيانات/g, "جودهبيانات").trim();
  }
  const index = new Map(cards.map(card => {
    const keywords = card.dataset.category === "Data Science"
      ? "مشروع مشاريع تحليل بيانات"
      : "مشروع مشاريع تحليل بيانات تقرير تقارير لوحة لوحات معلومات داشبورد";
    return [card, normalize(card.dataset.search + " " + keywords)];
  }));
  function render(sync = true) {
    const original = basis.value === "original";
    for (const card of cards) card.dataset.year = original ? card.dataset.original : card.dataset.group;
    find(".years").setAttribute("aria-label", original ? "Filter by project year" : "Filter by gallery year");
    find("#yearNote").textContent = original
      ? "Filter by the original project date shown on each card."
      : "Gallery years are browsing groups. Cards retain the original project dates.";
    const dashboard = type === "Power BI" || type === "Tableau";
    if (dashboard && year && Number(year) < 2020) year = "";
    years.forEach(b => b.hidden = dashboard && Number(b.dataset.year) < 2020);
    const arabic = /[ء-ي]/.test(input.value);
    const words = normalize(input.value).split(/\s+/);
    const matches = cards.filter(c => words.every(w => index.get(c).includes(w)));
    const inYear = c => !year || c.dataset.year === year;
    types.forEach(b => {
      const t = b.dataset.type;
      b.setAttribute("aria-pressed", type === t);
      b.querySelector("span").textContent = matches.filter(c =>
        inYear(c) && (t === "All" || t === c.dataset.category)).length;
    });
    const group = matches.filter(c => type === "All" || c.dataset.category === type);
    const counts = years.map(b => group.filter(c => c.dataset.year === b.dataset.year).length);
    years.forEach((b,i) => {
      const n = counts[i];
      b.querySelector("b").textContent = n;
      b.querySelector("i").style.height = (n * 88 / Math.max(1,...counts)) + "px";
      b.setAttribute("aria-label", b.dataset.year + ", " + n + (n === 1 ? " project" : " projects"));
      b.setAttribute("aria-pressed", year === b.dataset.year);
    });
    find("#allYears").textContent = year ? "Clear year ×" : "All years";
    find("#allYears").disabled = !year;
    const shown = group.filter(inYear);
    shown.sort((a,b) => b.dataset.year - a.dataset.year);
    if (select.value === "oldest") shown.reverse();
    if (select.value === "title") shown.sort((a,b) =>
      a.querySelector("h3").textContent.localeCompare(b.querySelector("h3").textContent,"en"));
    for (const card of cards) card.hidden = !shown.includes(card);
    gallery.querySelectorAll(".year-label").forEach(el => el.remove());
    const fragment = document.createDocumentFragment();
    let previous;
    for (const card of shown) {
      if (previous !== card.dataset.year && select.value !== "title") {
        previous = card.dataset.year;
        const heading = document.createElement("h2");
        heading.className = "year-label";
        heading.textContent = original ? previous : "Gallery · " + previous;
        fragment.append(heading);
      }
      fragment.append(card);
    }
    gallery.append(fragment);
    // Grouped results already have an h2 for each year.
    find(".results-heading").hidden = !shown.length || select.value !== "title";
    gallery.classList.toggle("as-list", list);
    modes.forEach((b,i) => b.setAttribute("aria-pressed", list === Boolean(i)));
    find("#total").textContent = shown.length + (shown.length === 1 ? " project" : " projects") +
      (year ? " · " + year : "");
    const recovery = find(".search-recovery");
    recovery.hidden = Boolean(shown.length);
    if (!shown.length) offerAlternatives(arabic, matches, group, inYear);
    resetCopy(arabic);
    if (sync && location.protocol !== "file:") {
      const url = resultsURL();
      url.hash = location.hash;
      history.replaceState(null, "", url);
    }
  }

  // Only share the explorer's own filters, never tracking parameters or return anchors.
  function resultsURL() {
    const url = new URL(location.pathname, location.origin);
    const state = url.searchParams;
    if (type !== root.dataset.start) state.set("type", type);
    if (year) state.set("year", year);
    if (year || basis.value === "gallery") state.set("basis", basis.value);
    if (input.value) state.set("q", input.value);
    if (list) state.set("view", "list");
    if (select.value !== "newest") state.set("sort", select.value);
    return url;
  }

  const copy = find(".copy-results");
  const label = copy.querySelector("span");
  const manual = find(".manual-link");
  const notice = find(".copy-status");
  const field = manual.querySelector("input");
  let timer, revision = 0;
  function resetCopy(arabic) {
    revision++;
    clearTimeout(timer);
    copy.hidden = !/^https?:$/.test(location.protocol);
    copy.lang = manual.lang = notice.lang = arabic ? "ar" : "en";
    manual.dir = arabic ? "rtl" : "ltr";
    label.textContent = arabic ? "نسخ الرابط" : "Copy link";
    copy.title = arabic ? "نسخ رابط النتائج مع البحث والفلاتر" : "Copy link with search and filters";
    notice.textContent = "";
    manual.hidden = true;
    field.value = "";
  }
  field.addEventListener("click", () => field.select());
  copy.addEventListener("click", async () => {
    const arabic = copy.lang === "ar";
    resetCopy(arabic);
    const request = revision;
    const link = resultsURL().href;
    try {
      await navigator.clipboard.writeText(link);
    } catch {
      if (request !== revision) return;
      manual.querySelector("span").textContent = arabic ? "انسخ رابط النتائج يدويًا" : "Copy this results link manually";
      field.value = link;
      manual.hidden = false;
      field.focus();
      field.select();
      return;
    }
    if (request !== revision) return;
    label.textContent = arabic ? "تم النسخ" : "Copied";
    notice.textContent = arabic ? "تم نسخ رابط النتائج" : "Results link copied";
    timer = setTimeout(() => resetCopy(arabic), 2400);
  });

  function offerAlternatives(arabic, matches, group, inYear) {
    const panel = find(".search-recovery");
    const hint = find(".search-hint");
    const options = find(".search-options");
    const title = find(".empty");
    const text = (en, ar) => arabic ? ar : en;
    panel.lang = text("en", "ar");
    panel.dir = text("ltr", "rtl");
    title.hidden = false;
    title.textContent = text("No matching projects", "لا توجد مشاريع مطابقة");
    reset.textContent = text("Clear all filters", "مسح جميع الفلاتر");
    options.replaceChildren();

    function offer(label, count, apply) {
      if (!count) return;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn";
      const badge = document.createElement("span");
      badge.textContent = count;
      button.append(label, badge);
      button.onclick = () => {
        apply();
        render();
        const first = gallery.querySelector(".card:not([hidden])");
        first.focus({preventScroll:true});
        find(".resultbar").scrollIntoView({block:"start", behavior:"instant"});
      };
      options.append(button);
    }

    if (matches.length) {
      hint.textContent = text("Adjust the filters to see available projects.",
        "غيّر الفلاتر لعرض المشاريع المطابقة لبحثك.");
      const sameYear = matches.filter(inYear);
      if (year) {
        const label = type === "All" ? text("All years", "كل السنوات")
          : text("All years in " + type, "كل السنوات ضمن " + type);
        offer(label, group.length, () => { year = ""; });
      }
      if (type !== "All") {
        const label = year ? text("All categories in " + year, "كل الفئات في " + year)
          : text("All categories", "كل الفئات");
        offer(label, sameYear.length, () => { type = "All"; });
      }
      if (!options.childElementCount || Math.max(group.length, sameYear.length) < matches.length) {
        offer(text("All years and categories", "كل السنوات والفئات"), matches.length, () => {
          year = "";
          type = "All";
        });
      }
    } else {
      hint.textContent = text("Try another keyword or browse the available projects.",
        "جرّب كلمة أخرى أو تصفّح المشاريع المتاحة.");
      const scope = cards.filter(c => inYear(c) && (type === "All" || type === c.dataset.category));
      offer(text("Clear search", "مسح عبارة البحث"), scope.length, () => { input.value = ""; });
      const topics = arabic ? ["المبيعات", "الموارد البشرية", "الطلاب", "العقارات", "المطاعم", "القهوة", "الدراجات"]
        : ["Sales", "Human resources", "Student", "Rental", "Restaurants", "Coffee", "Bike"];
      for (const topic of topics) {
        if (options.childElementCount >= 4) break;
        const words = normalize(topic).split(/\s+/);
        const count = scope.filter(c => words.every(w => index.get(c).includes(w))).length;
        offer(topic, count, () => { input.value = topic; });
      }
    }
    if (!options.childElementCount) {
      offer(text("Browse all projects", "تصفّح جميع المشاريع"), cards.length, clearFilters);
      reset.hidden = true;
    } else {
      reset.hidden = type === "All" && !year;
    }
  }

  // Keep each tab's display order without adding search terms to project URLs.
  gallery.addEventListener("click", e => {
    const card = e.target.closest("a.card");
    if (!card || card.hidden || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey) return;
    const items = Array.from(gallery.querySelectorAll("a.card:not([hidden])"), a => ({
      path: a.pathname,
      title: a.querySelector("h3").textContent.trim()
    }));
    try {
      sessionStorage.setItem("portfolio:results", JSON.stringify({
        source: location.pathname + location.search, next: card.pathname, items
      }));
    } catch {
      // Browsers with storage disabled can still follow the regular links.
    }
  });
  types.forEach(b => b.onclick = () => { type = b.dataset.type; render(); });
  modes.forEach((b,i) => b.onclick = () => { list = Boolean(i); render(); });
  basis.onchange = () => { year = ""; render(); };
  input.oninput = select.onchange = () => render();
  find("#allYears").onclick = () => { year = ""; render(); };
  function clearFilters() {
    year = input.value = "";
    type = "All";
  }
  reset.onclick = () => { clearFilters(); render(); input.focus(); };
  render(false);
  for (const s of [".timeline",".tools",".resultbar"]) find(s).hidden = false;

  if (location.hash.startsWith("#project=")) {
    const path = new URLSearchParams(location.hash.slice(1)).get("project");
    const card = cards.find(c => !c.hidden && c.pathname === path);
    if (location.protocol !== "file:") {
      history.replaceState(history.state, "", location.pathname + location.search);
    }
    if (card) {
      card.focus({preventScroll: true});
      card.classList.add("returned");
      card.addEventListener("blur", () => card.classList.remove("returned"), {once: true});
      setTimeout(() => card.classList.remove("returned"), 3000);
      requestAnimationFrame(() => {
        if (document.activeElement === card) {
          card.scrollIntoView({block: "center", behavior: "instant"});
        }
      });
    }
  }
})();
