(() => {
  const q = (s) => document.querySelector(s);
  const paper = JSON.parse(q("#paper-json").textContent);
  const ctx = q("#mesh").getContext("2d");
  if (ctx) {
    ctx.scale(2, 2);
    ctx.strokeStyle = "#005d7016";
    ctx.lineWidth = 0.7;
    for (let x = 55; x < 600; x += 55) {
      ctx.beginPath();
      ctx.moveTo(x, 28);
      ctx.lineTo(x, 357);
      ctx.stroke();
    }
    for (let y = 30; y < 380; y += 55) {
      ctx.beginPath();
      ctx.moveTo(30, y);
      ctx.lineTo(570, y);
      ctx.stroke();
    }
    const dots = [];
    for (let i = 0; i < 210; i++) {
      const a = (i * Math.PI) / 105;
      for (let j = 0; j < 44; j++) {
        const b = (j * Math.PI) / 22 + a * 1.5;
        const r = 151 + 54 * Math.cos(b) + 17 * Math.sin(3 * a);
        const x = r * Math.cos(a),
          y = r * Math.sin(a),
          z = 56 * Math.sin(b) + 51 * Math.cos(3 * a + 0.8);
        dots.push([
          306 + 1.08 * x + 0.14 * y,
          190 + 0.58 * y + 0.74 * z - 0.22 * x,
          y - 0.6 * z,
          j,
        ]);
      }
    }
    for (const [x, y, z, j] of dots.sort((a, b) => a[2] - b[2])) {
      const t = (z + 230) / 475;
      ctx.fillStyle =
        "rgba(0," +
        Math.floor(155 - 97 * t) +
        "," +
        Math.floor(165 - 65 * t) +
        "," +
        (0.23 + 0.73 * t) +
        ")";
      ctx.beginPath();
      ctx.arc(x, y, 0.78 + 0.89 * t, 0, 2 * Math.PI);
      ctx.fill();
    }
    for (const [x, y] of [
      [55, 140],
      [495, 30],
      [550, 250],
      [165, 360],
    ]) {
      ctx.fillStyle = "#368594";
      ctx.fillRect(x - 4, y, 9, 1);
      ctx.fillRect(x, y - 4, 1, 9);
    }
  }
  const rows = [...document.querySelectorAll("#groups button")];
  function select(i) {
    rows.forEach((b, n) => b.setAttribute("aria-pressed", String(n === i)));
    const [n, rate] = paper.clusters[i];
    q("#readout").innerHTML =
      "<strong>Cluster " +
      String(i).padStart(2, "0") +
      "</strong><span>" +
      n +
      (n === 1 ? " city" : " cities") +
      "</span><span>Average spread rate " +
      rate.toFixed(3) +
      "</span><span>" +
      (rows[i].classList.contains("focus")
        ? "Focus cluster"
        : "Other cluster") +
      "</span>";
  }
  rows.forEach((b, i) => {
    const [n, rate] = paper.clusters[i];
    b.classList.toggle("focus", n < 5 && rate > 2.8);
    b.onclick = () => select(i);
  });
  select(1);
  q("#focusOnly").onclick = (e) => {
    const state = q("#groups").classList.toggle("highlight");
    e.currentTarget.setAttribute("aria-pressed", String(state));
    e.currentTarget.textContent = state
      ? "Show all clusters"
      : "Highlight focus clusters";
    if (state) select(1);
  };
  const formatted = paper.authors.map((name) => {
    const [first, last] = name.split(" ");
    return last + ", " + first;
  });
  const formats = [
    formatted.slice(0, -1).join(", ") +
      ", & " +
      formatted.at(-1) +
      " (2023). Machine learning classifiers help to manage COVID-19 distribution in China. " +
      paper.journal +
      ", 10(4), 11–20. " +
      paper.pdf,
    "@article{wei2023covid,\n  author = {" +
      formatted.join(" and ") +
      "},\n  title = {Machine learning classifiers help to manage {COVID-19} distribution in {China}},\n  journal = {" +
      paper.journal +
      "},\n  year = {2023},\n  volume = {10},\n  number = {4},\n  pages = {11--20},\n  url = {" +
      paper.pdf +
      "}\n}",
  ];
  const buttons = [...document.querySelectorAll(".formats button")];
  buttons.forEach(
    (b, i) =>
      (b.onclick = () => {
        buttons.forEach((el, j) =>
          el.setAttribute("aria-pressed", String(j === i)),
        );
        q("#citation").textContent = formats[i];
        q("#message").textContent = "";
      }),
  );
  q("#cite").onclick = () => {
    buttons[0].click();
    q("#reference").showModal();
  };
  q("#closeCite").onclick = () => q("#reference").close();
  q("#copyCite").onclick = async () => {
    const el = q("#citation");
    try {
      await navigator.clipboard.writeText(el.textContent);
      q("#message").textContent = "Citation copied.";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(el);
      q("#message").textContent = document.execCommand("copy")
        ? "Citation copied."
        : "Citation selected. Use your device’s Copy command.";
    }
  };
})();
