(() => {
  const bio = document.querySelector(".bio");
  const rules = bio.querySelector(".rules");
  const buttons = [...rules.querySelectorAll("button")];
  const rows = [...bio.querySelectorAll(".records div")];
  const notes = [
    "Rows in the file. S03 appears twice and S05 has withdrawn.",
    "Distinct students. Counting S03 once removes the extra row.",
    "Active students. S03 counts once and S05 is excluded after withdrawal.",
  ];
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => {
      const seen = new Set();
      let count = 0;
      rows.forEach((row) => {
        const { id, status } = row.dataset;
        const skip = (index > 0 && seen.has(id)) ||
          (index === 2 && status === "withdrawn");
        seen.add(id);
        row.classList.toggle("excluded", skip);
        if (!skip) count++;
      });
      buttons.forEach((b) => b.setAttribute("aria-pressed", b === button));
      bio.querySelector(".count strong").textContent = count;
      bio.querySelector(".count span").textContent = notes[index];
    });
  });
  rules.hidden = false;

  const frame = bio.querySelector(".portrait-view");
  const image = frame.querySelector("img");
  function draw() {
    const canvas = frame.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const n = 120, pitch = canvas.width / n;
    const side = Math.min(image.naturalWidth, image.naturalHeight);
    if (!side) return;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image, (image.naturalWidth-side)/2, (image.naturalHeight-side)/2,
      side, side, 0, 0, n, n);
    const data = ctx.getImageData(0, 0, n, n).data;
    ctx.fillStyle = "#f7f9fc";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#103960";
    for (let i = 0; i < n*n; i++) {
      const j = i*4;
      const tone = 1 - (data[j]*0.22 + data[j+1]*0.68 + data[j+2]*0.1)/255;
      ctx.beginPath();
      ctx.arc((i%n+0.5)*pitch, (Math.floor(i/n)+0.5)*pitch,
        pitch*(0.065+0.54*Math.sqrt(Math.max(0,tone))), 0, Math.PI*2);
      ctx.fill();
    }
    const slider = frame.querySelector("input");
    const sync = () => {
      frame.style.setProperty("--reveal", slider.value + "%");
      slider.setAttribute("aria-valuetext", slider.value + "% photo");
    };
    slider.addEventListener("input", sync);
    sync();
    frame.classList.add("ready");
    bio.querySelectorAll(".portrait [hidden]").forEach(el => el.hidden = false);
  }
  if (image.complete) draw();
  else image.addEventListener("load", draw, { once: true });
})();
