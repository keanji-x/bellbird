import * as T from "./three.min.js";
export async function setup(state, selectStation) {
  const $ = (selector) => document.querySelector(selector),
    body = document.body,
    audio = $("audio");
  let canvas = document.querySelector("canvas"),
    renderer = new T.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
    });
  renderer.setPixelRatio(Math.min(Math.max(devicePixelRatio, 1.35), 2));
  renderer.toneMapping = T.LinearToneMapping;
  renderer.toneMappingExposure = 0.74;
  let scene = new T.Scene(),
    cam = new T.OrthographicCamera(-4, 4, 4, -4, 0.1, 80);
  cam.position.set(0, 20, 0.001);
  cam.lookAt(0, 0, 0);
  scene.environment = new T.PMREMGenerator(renderer).fromScene(
    new T.RoomEnvironment(),
  ).texture;
  scene.environmentIntensity = 0.59;
  let sun = new T.DirectionalLight(0xfffbf6, 2.12);
  sun.position.set(-6, 8, -6);
  scene.add(sun);
  const model = (
    await new T.GLTFLoader().loadAsync(
      new URL("./controls.glb", import.meta.url).href,
    )
  ).scene;
  model.position.y = -0.39;
  const edge = new T.DirectionalLight(0xeaf1ff, 0.48);
  edge.position.set(4, 1, -4);
  scene.add(edge);
  const porcelain = new T.MeshStandardMaterial({
    color: 0xe2ded4,
    roughness: 0.62,
    metalness: 0,
  });
  for (const name of ["Dial_face", "Volume", "Knurl"])
    model.getObjectByName(name).material = porcelain;
  scene.add(model);
  const surface = new T.ShaderMaterial({
    uniforms: {
      power: { value: 0 },
      phase: { value: 0 },
      size: { value: new T.Vector2() },
      speaker: { value: new T.Vector3() },
      unit: { value: 1 },
      pad: { value: new T.Vector2() },
    },
    vertexShader: "void main(){gl_Position=vec4(position.xy,0.,1.);}",
    fragmentShader: `
 uniform vec2 size,pad;
 uniform float unit,power,phase;
 uniform vec3 speaker;
 float shadow(vec2 p,float r){
   float d=length(p-vec2(.024,.045))-r;
   return .063*exp(-max(0.,d)*14.)+.04*exp(-max(0.,length(p-vec2(.032,.066))-r)*6.);
 }
 void main(){
   vec2 pos=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y), uv=pos/size;
   vec2 p=(pos-speaker.xy)/speaker.z;
   float paper=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00583))))-.5;
   vec3 col=vec3(.948,.942,.916)+.047*(.86-uv.x-uv.y)+paper*.021;
   col-=.017*smoothstep(.12,.56,uv.x-uv.y*.42);
   vec2 ctrl=(pos-pad)/unit;
   col*=1.-shadow(ctrl,.249)-shadow(ctrl-vec2(.864,0.),.27)-shadow(ctrl-vec2(1.89,0.),.403);
   float pitch=1./31.;
   vec2 g=p/pitch;
   vec2 grid=floor(g+.5),cell=g-grid;
   vec2 v=grid*pitch;
   float edge=1.-smoothstep(.78,1.03,length(v));
   float a=.28*sin(4.9*v.x+.2)+.09*sin(9.*v.x);
   a+=.168*power*sin(v.x*6.+phase);
   float amp=.22+.27*pow(cos(4.*v.x+.45),2.);
   float wave=exp(-pow(abs(v.y-a)/amp,2.1)*1.75);
   float strength=edge*(.36+.56*wave+.075*power*wave);
   float r=.39*strength;
   float d=length(cell),aa=.55/(pitch*speaker.z);
   float rim=1.-smoothstep(r+.02-aa,r+.02+aa,length(cell-vec2(.03,.065)));
   float hole=1.-smoothstep(r-aa,r+aa,d);
   col+=rim*.115*edge;
   col=mix(col,vec3(.225,.215,.20)+.105*cell.y+.025*paper,hole*smoothstep(.0,.15,r));
   gl_FragColor=vec4(col,1.);
 }`,
  });
  const face = new T.Mesh(new T.PlaneGeometry(2, 2), surface);
  face.frustumCulled = false;
  face.renderOrder = -99;
  surface.depthTest = false;
  surface.depthWrite = false;
  scene.add(face);
  const porcelainKey = new T.MeshStandardMaterial({
    color: 0xeeeae2,
    roughness: 0.55,
  });
  model.getObjectByName("Download").material = porcelainKey;
  for (const mesh of model.children) {
    if (mesh.name.startsWith("Ring"))
      mesh.material = new T.MeshStandardMaterial({
        color: 0xb9b6ad,
        roughness: 0.7,
      });
    if (mesh.name.startsWith("Socket"))
      mesh.material = new T.MeshStandardMaterial({
        color: 0x655f57,
        roughness: 0.55,
      });
  }

  let position = () => {},
    ratio = 150;
  function draw() {
    renderer.render(scene, cam);
    position();
  }
  // Layout uses model units. Project the same centers for DOM hit targets and shadows.
  function pose() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      mob = w / h <= 1.06;
    ratio = mob ? Math.min(w / 3.23, h / 5.55) : Math.min(w / 8.2, h / 5.55);
    const W = w / ratio,
      H = h / ratio;
    cam.left = -W / 2;
    cam.right = W / 2;
    cam.top = H / 2;
    cam.bottom = -H / 2;

    cam.position.set(0, 20, 0);
    cam.rotation.set(-Math.PI / 2, 0, 0);
    cam.updateProjectionMatrix();
    const gutter = (mob ? 0.078 : 0.084) * w;
    const left =
      (mob ? Math.max(gutter, (w - 2.73 * ratio) / 2) : gutter) + 0.257 * ratio;
    model.position.x = (left - w / 2) / ratio;
    body.style.setProperty("--controlWidth", 2.59 * ratio + "px");
    model.position.z =
      (mob ? Math.min(0.33, 0.5 - (ratio * 0.42 + 55) / h) : 0.247) * H - 1.76;
    const dp = renderer.getPixelRatio();
    const u = surface.uniforms;
    u.size.value.set(w * dp, h * dp);
    u.unit.value = ratio * dp;
    u.pad.value.set(
      (w / 2 + model.position.x * ratio) * dp,
      (h / 2 + (model.position.z + 1.76) * ratio) * dp,
    );
    const radius = Math.min(
      w * (mob ? 0.422 : 0.217),
      h * (mob ? 0.182 : 0.37),
    );
    const sample = document.querySelector("#sample");
    sample.style.left = (mob ? w - gutter : w - gutter - radius * 0.06) + "px";
    sample.style.top =
      (mob
        ? h * 0.49 + radius * 0.895
        : Math.min(h - 22, h * 0.5 + radius * 0.9)) + "px";
    u.speaker.value.set(
      (mob ? w / 2 : w - gutter - radius) * dp,
      h * (mob ? 0.49 : 0.5) * dp,
      radius * dp,
    );
    draw();
  }
  function fit() {
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    pose();
  }
  window.addEventListener("resize", fit);
  const mount = model.getObjectByName("Download"),
    ink = model.children.filter((c) => c.name.startsWith("DownloadPrint"));
  const link = $("#download");
  for (const m of [
    mount,
    ...ink,
    ...model.children.filter((x) => ["Ring", "Socket"].includes(x.name)),
  ])
    m.position.x += 0.385;
  for (const m of model.children.filter((x) => x.name.endsWith("002")))
    if (!m.name.startsWith("Download")) m.position.x += 0.73;

  function press(depth) {
    mount.position.y = 0.852 - depth;
    for (const bar of ink) bar.position.y = 0.912 - depth;
    draw();
  }
  link.onpointerdown = () => press(0.024);
  link.onpointerleave =
    link.onpointerup =
    link.onpointercancel =
      () => press(0);
  const pivot = new T.Group();
  pivot.position.set(1.16, 1.046, 1.76);
  model.add(pivot);
  model.updateMatrixWorld(true);
  for (const part of ["Pointer", "Volume", "Dial_face", "Knurl"])
    pivot.attach(model.getObjectByName(part));
  const mark = model.getObjectByName("Pointer");
  mark.material = new T.MeshBasicMaterial({ color: 0x4f6b84 });
  mark.scale.x = 1.26;
  mark.geometry.center();
  mark.position.set(0, 0.009, -0.275);
  pivot.position.x = 1.89;
  const label = pivot;
  // Tick marks, labels and pointer all use these two stop angles.
  const stop = T.MathUtils.degToRad(35),
    angles = [-stop, stop];
  const ticks = angles.map((a) => {
    const tick = new T.Mesh(
      new T.BoxGeometry(0.018, 0.003, 0.082),
      new T.MeshBasicMaterial({ color: 0x625f58 }),
    );
    tick.position.set(
      pivot.position.x + 0.498 * Math.sin(a),
      0.8,
      pivot.position.z - 0.498 * Math.cos(a),
    );
    tick.rotation.y = -a;
    model.add(tick);
    return tick;
  });
  const key = model.getObjectByName("Play"),
    icon = model.getObjectByName("Play_icon");
  const accent = new T.Color("#4F6B84");
  key.material = new T.MeshStandardMaterial({ color: accent, roughness: 0.48 });
  icon.material = new T.MeshBasicMaterial({ color: 0xf4f6f8 });
  const pause = new T.Group();
  for (const x of [0.222, 0.298]) {
    const bar = new T.Mesh(
      new T.BoxGeometry(0.041, 0.003, 0.141),
      new T.MeshBasicMaterial({ color: 0xf4f6f8 }),
    );
    bar.position.set(x, 0.928, 1.76);
    pause.add(bar);
  }
  model.add(pause);
  for (const part of [
    key,
    icon,
    pause,
    ...model.children.filter((m) => /^(Ring|Socket)[._]?001$/.test(m.name)),
  ])
    part.position.x += 0.604;
  let last;
  const syncKey = () => {
    if (last === audio.paused) return;
    last = audio.paused;
    icon.visible = last;
    pause.visible = !last;
    const offset = last ? 0 : -0.024;
    key.position.y = 0.86 + offset;
    pause.position.y = offset;
    draw();
  };
  function project(x, y, z) {
    const v = model.localToWorld(new T.Vector3(x, y, z)).project(cam);
    return [
      ((v.x + 1) * canvas.clientWidth) / 2,
      ((1 - v.y) * canvas.clientHeight) / 2,
    ];
  }
  let dialLayout = "";
  const renderLabels = () => {
    const signature = [
      ratio,
      state.en,
      canvas.clientWidth,
      canvas.clientHeight,
    ].join(":");
    if (dialLayout === signature) return;
    dialLayout = signature;
    const [x, y] = project(pivot.position.x, 0.8, 1.76);
    const font = Math.max(11, Math.min(16, ratio * 0.116));
    const r = Math.max(56, 0.595 * ratio),
      offset = r + font * 0.36;
    for (const [id, angle, text] of [
      ["music", angles[0], state.en ? "Music" : "音乐生成"],
      ["tts", angles[1], state.en ? "TTS" : "TTS 朗读"],
    ]) {
      const button = $("#" + id);
      const width = Math.max(46, font * 5.1),
        h = 40;
      const half = r * 0.65,
        dy = r - Math.sqrt(r * r - half * half);
      const base = h / 2 + font * 0.36 + dy;
      Object.assign(button.style, {
        left: x + offset * Math.sin(angle) + "px",
        top: y - offset * Math.cos(angle) + "px",
        width: width + "px",
        height: h + "px",
        transform: "translate(-50%,-50%) rotate(" + angle + "rad)",
        fontSize: font + "px",
      });
      const arc = `M ${width / 2 - half} ${base} A ${r} ${r} 0 0 1 ${width / 2 + half} ${base}`;
      button.innerHTML = `<svg aria-hidden="true" width="${width}" height="${h}" style="overflow:visible;display:block">
      <path id="${id}-arc" fill="none" d="${arc}"/>
      <text text-anchor="middle" fill="currentColor" letter-spacing=".045em">
      <textPath href="#${id}-arc" startOffset="50%">${text}</textPath></text></svg>`;
    }
  };
  position = () => {
    renderLabels();
    for (const [el, x, y, z] of [
      [$("#key"), 0.864, 0.926, 1.76],
      [link, 0, 0.915, 1.76],
    ]) {
      const [u, v] = project(x, y, z);
      if (el.id === "key" || el === link) {
        const text = $("#pc");
        const captionY = v + ratio * 0.42;
        const caption = el === link ? $("#systems") : text;
        caption.style.left = u + "px";
        caption.style.top = captionY + "px";
        if (el === link)
          caption.style.setProperty(
            "--space",
            Math.min(33, Math.max(25, ratio * 0.24)) + "px",
          );
      }
      el.style.left = u + "px";
      el.style.top = v + "px";
      el.style.transform = "translate(-50%,-50%)";
      el.style.fontSize = Math.max(12, Math.min(15, ratio * 0.108)) + "px";
      if (el === link || el.id === "key")
        el.style.width = el.style.height = Math.max(44, ratio * 0.49) + "px";
    }
  };
  document.body.classList.add("ready");
  fit();
  syncKey();
  let spin;
  const indicate = (instant = false) => {
    $("#music").setAttribute("aria-pressed", state.index === 0);
    $("#tts").setAttribute("aria-pressed", state.index === 1);
    ticks.forEach((tick, i) =>
      tick.material.color.setHex(state.index === i ? 0x4f6b84 : 0x625f58),
    );
    const start = pivot.rotation.y,
      goal = -angles[state.index],
      at = performance.now();
    cancelAnimationFrame(spin);
    function step(now) {
      const u =
        instant || matchMedia("(prefers-reduced-motion: reduce)").matches
          ? 1
          : Math.min(1, Math.max(0, (now - at) / 340));
      pivot.rotation.y = start + (goal - start) * u * u * (3 - 2 * u);
      draw();
      if (u < 1) spin = requestAnimationFrame(step);
    }
    step(at);
  };
  indicate(true);
  const center = () => {
    const v = label.getWorldPosition(new T.Vector3()).project(cam),
      r = canvas.getBoundingClientRect();
    return [
      r.left + ((v.x + 1) * r.width) / 2,
      r.top + ((1 - v.y) * r.height) / 2,
    ];
  };
  function onDial(e) {
    const [x, y] = center(),
      r = canvas.getBoundingClientRect();
    return (
      cam.position.y > 1 &&
      Math.hypot(x - e.clientX, y - e.clientY) < Math.max(26, ratio * 0.45)
    );
  }
  let grip;
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      if (!onDial(e)) return;
      e.stopImmediatePropagation();
      canvas.setPointerCapture(e.pointerId);
      cancelAnimationFrame(spin);
      grip = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        start: pivot.rotation.y,
      };
    },
    true,
  );
  canvas.addEventListener(
    "pointermove",
    (e) => {
      canvas.style.cursor = grip
        ? "grabbing"
        : onDial(e)
          ? "pointer"
          : "default";
      if (!grip || grip.id !== e.pointerId) return;
      e.stopImmediatePropagation();
      pivot.rotation.y = T.MathUtils.clamp(
        grip.start - (e.clientX - grip.x + grip.y - e.clientY) / 32,
        -stop,
        stop,
      );
      draw();
    },
    true,
  );
  canvas.addEventListener(
    "pointerup",
    (e) => {
      if (!grip || grip.id !== e.pointerId) return;
      e.stopImmediatePropagation();
      const dx = e.clientX - grip.x + grip.y - e.clientY;
      pivot.rotation.y = T.MathUtils.clamp(grip.start - dx / 32, -stop, stop);
      grip = null;
      selectStation(
        Math.abs(dx) < 6
          ? (state.index + 1) % angles.length
          : pivot.rotation.y < 0
            ? 1
            : 0,
      );
    },
    true,
  );
  canvas.addEventListener("pointercancel", () => {
    grip = null;
    indicate();
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!onDial(e)) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      selectStation(e.deltaY > 0 ? 1 : 0);
    },
    { capture: true, passive: false },
  );
  let ctx,
    analyser,
    levels,
    lastAt = 0,
    activity = 0,
    loop = 0;
  function listen() {
    if (
      !window.AudioContext ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      return;
    if (!ctx) {
      try {
        ctx = new AudioContext();
        analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        analyser.smoothingTimeConstant = 0.7;
        levels = new Uint8Array(analyser.frequencyBinCount);
        const input = ctx.createMediaElementSource(audio);
        input.connect(ctx.destination);
        input.connect(analyser);
      } catch {
        analyser = null;
        return;
      }
    }
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
  }
  function animate(now) {
    if (!analyser) return;
    if (now - lastAt > 45) {
      lastAt = now;
      analyser.getByteFrequencyData(levels);
      let energy = 0;
      for (let j = 2; j < 42; j++) energy += levels[j];
      activity +=
        ((audio.paused ? 0 : Math.min(1, energy / 5800)) - activity) * 0.24;
      surface.uniforms.power.value = activity;
      surface.uniforms.phase.value = audio.currentTime * 1.58;
      draw();
    }
    if (!audio.paused || activity > 0.004)
      loop = requestAnimationFrame(animate);
    else {
      surface.uniforms.power.value = 0;
      draw();
    }
  }
  audio.addEventListener("playing", () => {
    cancelAnimationFrame(loop);
    loop = requestAnimationFrame(animate);
  });
  $("#key").addEventListener("click", listen, true);
  $("#sample").addEventListener("click", listen, true);

  pose();

  return { syncKey, indicate, renderLabels };
}
