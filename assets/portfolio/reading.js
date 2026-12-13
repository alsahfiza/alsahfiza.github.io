(() => {
  const article = document.querySelector(".story article");
  if (!article || !window.ResizeObserver) return;

  function button(label, text) {
    const el = document.createElement("button");
    el.type = "button";
    el.setAttribute("aria-label", label);
    el.textContent = text;
    return el;
  }
  const updates = new Map();
  const sizes = new ResizeObserver(entries => {
    for (const {target} of entries) updates.get(target)();
  });
  function watch(element, update) {
    updates.set(element, update);
    sizes.observe(element);
  }

  article.querySelectorAll("table.dataframe").forEach((table, index) => {
    const row = table.tHead?.rows[0];
    if (!row || row.cells.length < 2) return;
    const columns = Array.from(row.cells);
    if (!columns[0].textContent.trim()) columns.shift();
    // Keep dates and short numeric values together without widening prose columns.
    table.querySelectorAll("td").forEach(cell => {
      if (/^[+−-]?\d[\d.,:+%eE−-]{0,17}$/.test(cell.textContent.trim())) cell.classList.add("data-value");
    });
    const box = document.createElement("div");
    box.className = "data-window";
    const viewport = document.createElement("div");
    viewport.className = "data-scroll";
    viewport.setAttribute("role", "group");
    viewport.setAttribute("aria-label", "Data table " + (index + 1));
    const bar = document.createElement("div");
    bar.className = "data-tools";
    bar.hidden = true;
    const count = document.createElement("span");
    const prev = button("Scroll to previous columns", "←");
    const next = button("Scroll to next columns", "→");
    bar.append(count, prev, next);
    table.before(box);
    box.append(bar, viewport);
    viewport.append(table);
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    function move(direction) {
      const edge = viewport.getBoundingClientRect().left;
      const step = direction * viewport.clientWidth * 0.8;
      const starts = Array.from(row.cells, cell => cell.getBoundingClientRect().left - edge);
      const candidates = starts.filter(x => x * direction > 1 && x * direction <= viewport.clientWidth);
      const left = candidates.reduce((best, x) =>
        Math.abs(x - step) < Math.abs(best - step) ? x : best, candidates[0] ?? step);
      viewport.scrollBy({left, behavior: reduced.matches ? "instant" : "smooth"});
    }
    prev.onclick = () => move(-1);
    next.onclick = () => move(1);
    function update() {
      const max = viewport.scrollWidth - viewport.clientWidth;
      if (max <= 1) {
        bar.hidden = true;
        viewport.removeAttribute("tabindex");
        return;
      }
      const {left, right} = viewport.getBoundingClientRect();
      const visible = [];
      columns.forEach((cell, i) => {
        const rect = cell.getBoundingClientRect();
        if (rect.left < right - 1 && rect.right > left + 1) visible.push(i + 1);
      });
      const first = visible[0], last = visible[visible.length - 1];
      count.textContent = !first ? columns.length + " columns" :
        (first === last ? "Column " + first : "Columns " + first + "–" + last) + " of " + columns.length;
      prev.disabled = viewport.scrollLeft <= 1;
      next.disabled = viewport.scrollLeft >= max - 1;
      bar.hidden = false;
      viewport.tabIndex = 0;
    }
    viewport.addEventListener("scroll", update, {passive: true});
    watch(viewport, update);
    watch(table, update);
  });

  article.querySelectorAll("pre").forEach(pre => {
    const wrap = button("Wrap lines", "Wrap lines");
    wrap.className = "wrap-lines";
    wrap.hidden = true;
    wrap.setAttribute("aria-pressed", "false");
    pre.before(wrap);
    wrap.onclick = () => {
      const enabled = pre.classList.toggle("wrapped");
      wrap.setAttribute("aria-pressed", String(enabled));
      wrap.textContent = enabled ? "✓ Wrap lines" : "Wrap lines";
    };
    watch(pre, () => {
      wrap.hidden = !pre.classList.contains("wrapped") && pre.scrollWidth <= pre.clientWidth + 1;
    });
  });
  document.fonts.ready.then(() => updates.forEach(update => update()));
})();
