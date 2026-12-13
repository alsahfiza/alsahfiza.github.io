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
// One renderer for both the worker and browsers without transferable canvas support.
function createWave(canvas) {
  const g = canvas.getContext("2d");
  if (!g) throw new Error("Canvas unavailable");
  let elapsed = 0, last = null, frame = 0, running = false;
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
  let portrait = [];
  let aspect = 1;
  function samplePortrait(pixels) {
    const targets = [];
    const size = 132;
    const pitch = 414 / size;
    for (let x = 0; x < size; x++)
      for (let y = 0; y < size; y++) {
        const i = (y * size + x) * 4;
        const bright =
          (0.22 * pixels[i] + 0.68 * pixels[i + 1] + 0.1 * pixels[i + 2]) / 255;
        const fade =
          1 - smooth((Math.hypot((x - 66) * 0.93, (y - 65) * 0.92) - 53) / 13);
        const tone = Math.max(0, Math.min(1, (0.967 - bright) * 1.18)) * fade;
        if (tone < 0.025) continue;
        targets.push({
          x: 338 + (x - 65.5) * pitch,
          y: 230 + (y - 65.5) * pitch,
          tone,
          radius: pitch * (0.095 + 0.5 * Math.sqrt(tone)),
        });
      }
    return targets;
  }
  function prepare() {

    const cols = 154,
      rows = 96;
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
          v,
          waveAlpha: Math.min(1, u * 5, (1 - u) * 6) * (0.39 + 0.61 * v),
          waveRadius: 0.96 + v * 0.63,
          sin: 17 * Math.cos(a) - 10 * Math.sin(b),
          cos: 17 * Math.sin(a) + 10 * Math.cos(b),
          pulse: u + 0.05 * Math.cos(5 * v),
          target: null,
        });
      }
  }
  function matchPortrait() {
    // Pair nearby columns, then order vertically to avoid crossing particle trails.
    const ordered = points.slice().sort((a, b) => a.x - b.x);
    for (let k = 0; k < portrait.length;) {
      let end = k + 1;
      while (end < portrait.length && portrait[end].x === portrait[k].x) end++;
      const column = [];
      for (let n = k; n < end; n++)
        column.push(
          ordered[Math.floor(((n + 0.5) * ordered.length) / portrait.length)],
        );
      column
        .sort((a, b) => a.y - b.y)
        .forEach((p, n) => (p.target = portrait[k + n]));
      k = end;
    }
  }
  const colors = ["#066e60", "#168e80", "#12b39b", "#35e3bc", "#003c36"];
  let stillPortrait = false;
  function draw() {
    // The portrait is identical throughout the hold unless the pointer moves.
    const time = elapsed % 18;
    const still = portrait.length > 0 && time >= 11 && time <= 14 && strength <= 0.001;
    if (still && stillPortrait) return;
    stillPortrait = still;
    g.setTransform(canvas.width / 680, 0, 0, canvas.height / 460, 0, 0);
    g.clearRect(0, 0, 680, 460);
    drawGrid(g);
    const phase = (tau * elapsed) / 6,
      s = Math.sin(phase),
      c = Math.cos(phase);
    // Gather for two seconds, hold for three, then return to the wave.
    const morph = portrait.length
      ? smooth((time - 9) / 2) * (1 - smooth((time - 14) / 2))
      : 0;
    const scan = (1.4 * (elapsed % 6)) / 6 - 0.19;
    const bins = Array.from({ length: 45 }, () => new Path2D());
    const shift = 7 * s;
    const radiusScale = Math.sqrt(aspect);
    for (const p of points) {
      const dest = p.target;
      if (!dest && morph === 1) continue;
      let x = p.x + shift * (1 - p.v * 0.7),
        y = p.y + p.sin * s + p.cos * c;
      if (dest && morph) {
        x += (338 + (dest.x - 338) * aspect - x) * morph;
        y += (dest.y - y) * morph;
      }
      if (strength > 0.001) {
        const dx = x - mx,
          dy = y - my,
          d2 = dx * dx + dy * dy;
        if (d2 < 8100) {
          const force =
            strength * (1 - 0.85 * morph) * 0.98 * (1 - d2 / 8100) ** 3;
          x += dx * force;
          y += dy * force;
        }
      }
      const delta = p.pulse - scan;
      const pulse =
        Math.abs(delta) < 0.1 ? gaussian(delta / 0.046) * (1 - morph) : 0;
      const target = dest ? morph : 0;
      const alpha =
        p.waveAlpha * (1 - morph) +
        target * (0.36 + 0.64 * Math.min(1, dest?.tone * 2.5 || 0));
      if (alpha < 0.04) continue;
      const color =
        dest && morph > 0.45
          ? dest.tone > 0.5
            ? 4
            : 0
          : pulse > 0.64
            ? 3
            : pulse > 0.17
              ? 2
              : p.v < 0.46
                ? 1
                : 0;
      const radius =
        (p.waveRadius + 0.52 * pulse) * (1 - target) +
        target * (dest?.radius || 0) * radiusScale;
      const bin = bins[color * 9 + Math.round(alpha * 8)];
      bin.moveTo(x + radius, y);
      bin.arc(x, y, radius, 0, tau);
    }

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
  prepare();
  return (msg) => {
    switch (msg.type) {
      case "size":
        mobile = msg.mobile;
        canvas.width = msg.width;
        canvas.height = msg.height;
        aspect = (canvas.height * 680) / (canvas.width * 460);
        stillPortrait = false;
        draw();
        break;
      case "photo":
        portrait = samplePortrait(msg.pixels);
        matchPortrait();
        break;
      case "pointer":
        mx = msg.x;
        my = msg.y;
        hover = msg.inside;
        break;
      case "reset":
        hover = false;
        strength = elapsed = 0;
        draw();
        break;
      case "run":
        if (running === msg.value) break;
        running = msg.value;
        last = null;
        if (running) frame = requestAnimationFrame(tick);
        else {
          hover = false;
          cancelAnimationFrame(frame);
        }
        break;
    }
  };
}
if (typeof document === "undefined") {
  let render;
  self.onmessage = ({ data }) => {
    if (data.type === "init") {
      render = createWave(data.canvas);
    } else {
      render(data);
    }
  };
}
