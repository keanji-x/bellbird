// Keep the grille's original profile. Only the wave amplitude changes during playback.
function speaker(canvas, audio) {
  const pen = canvas.getContext("2d");
  if (!pen) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const columns = [];
  for (let x = -31; x <= 31; x++) {
    const u = x / 31;
    const dots = [];
    for (let y = -31; y <= 31; y++) {
      const t = Math.max(0, Math.min(1, (Math.hypot(u, y / 31) - 0.78) / 0.25));
      if (t < 1) dots.push([y, 0.39 * (1 - t * t * (3 - 2 * t))]);
    }
    columns.push({
      x,
      dots,
      offset: 0.28 * Math.sin(4.9 * u + 0.2) + 0.09 * Math.sin(9 * u),
      width: 0.22 + 0.27 * Math.cos(4 * u + 0.45) ** 2,
    });
  }
  function draw(power = 0) {
    const pitch = canvas.width / 64;
    pen.setTransform(pitch, 0, 0, pitch, canvas.width / 2, canvas.height / 2);
    pen.clearRect(-32, -32, 64, 64);
    pen.beginPath();
    for (const { x, dots, offset, width } of columns) {
      const center =
        offset +
        0.168 * power * Math.sin((x * 6) / 31 + audio.currentTime * 1.58);
      for (const [y, edge] of dots) {
        const wave = Math.exp(
          -1.75 * Math.abs((y / 31 - center) / width) ** 2.1,
        );
        const r = edge * (0.36 + 0.56 * wave + 0.075 * power * wave);
        if (r < 0.04) continue;
        pen.moveTo(x + r, y);
        pen.arc(x, y, r, 0, Math.PI * 2);
      }
    }
    pen.fillStyle = "#403e39";
    pen.fill();
  }
  function resize() {
    const size = Math.min(
      1200,
      Math.round(canvas.clientWidth * Math.min(2, devicePixelRatio)),
    );
    if (size > 0) {
      canvas.width = canvas.height = size;
      draw();
    }
  }
  resize();
  new ResizeObserver(resize).observe(canvas);
  let ctx,
    analyser,
    levels,
    loop,
    activity = 0,
    last = 0;
  function animate(now) {
    if (now - last >= 50) {
      last = now;
      analyser.getByteFrequencyData(levels);
      let energy = 0;
      for (let i = 2; i < 42; i++) energy += levels[i];
      activity += (Math.min(1, energy / 5800) - activity) * 0.24;
      draw(activity);
    }
    loop = requestAnimationFrame(animate);
  }
  function refresh() {
    cancelAnimationFrame(loop);
    if (
      analyser &&
      !audio.paused &&
      !audio.ended &&
      !document.hidden &&
      !reduced.matches
    )
      loop = requestAnimationFrame(animate);
  }
  function listen() {
    if (!window.AudioContext || reduced.matches) return;
    if (!ctx) {
      try {
        ctx = new AudioContext();
        analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        levels = new Uint8Array(analyser.frequencyBinCount);
        const input = ctx.createMediaElementSource(audio);
        input.connect(ctx.destination);
        input.connect(analyser);
      } catch {
        analyser = null;
      }
    }
    if (ctx?.state === "suspended") ctx.resume().catch(() => {});
  }
  for (const id of ["key", "sample"])
    document.getElementById(id).addEventListener("click", listen, true);
  for (const event of ["playing", "pause", "ended"])
    audio.addEventListener(event, refresh);
  document.addEventListener("visibilitychange", refresh);
  reduced.addEventListener("change", refresh);
}

export function setupDial(selectStation) {
  const dial = document.getElementById("dial");
  let grip;
  const angle = (e) =>
    Math.max(
      -35,
      Math.min(
        35,
        grip.start + (e.clientX - grip.x + grip.y - e.clientY) * 1.8,
      ),
    );
  dial.addEventListener("pointerdown", (e) => {
    if (grip || e.button !== 0) return;
    dial.setPointerCapture(e.pointerId);
    grip = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      start: dial.dataset.station === "0" ? -35 : 35,
    };
    dial.classList.add("dragging");
  });
  dial.addEventListener("pointermove", (e) => {
    if (e.pointerId === grip?.id)
      dial.style.setProperty("--angle", angle(e) + "deg");
  });
  function reset() {
    grip = null;
    dial.classList.remove("dragging");
    dial.style.removeProperty("--angle");
  }
  dial.addEventListener("pointerup", (e) => {
    if (e.pointerId !== grip?.id) return;
    const next = angle(e) > 0 ? 1 : 0;
    const dragged = Math.hypot(e.clientX - grip.x, e.clientY - grip.y) > 6;
    reset();
    selectStation(dragged ? next : 1 - Number(dial.dataset.station));
  });
  dial.addEventListener("pointercancel", reset);
  dial.addEventListener("click", (e) => {
    if (e.detail === 0) selectStation(1 - Number(dial.dataset.station));
  });
  dial.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      selectStation(e.deltaY > 0 ? 1 : 0);
    },
    { passive: false },
  );
  speaker(document.querySelector("canvas"), document.querySelector("audio"));
}
