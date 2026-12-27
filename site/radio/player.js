import { stations } from "./samples.js";
import { setupWaitlist } from "./waitlist.js";
const $ = (s) => document.querySelector(s),
  audio = $("audio"),
  slider = $("input[type=range]"),
  body = document.body;
let progress = 0,
  target = 0,
  frame;
const fmt = (t) =>
  Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
let language = new URLSearchParams(location.search).get("lang");
try {
  language = language || localStorage.getItem("bellbird.locale");
} catch {}
let en = language === "en";
let syncKey = () => {};
function update() {
  $("#key").setAttribute(
    "aria-label",
    en ? (audio.paused ? "Play" : "Pause") : audio.paused ? "播放" : "暂停",
  );
  syncKey();
  $("#key").textContent = audio.paused ? "▶" : "Ⅱ";
  body.classList.toggle("on", !audio.paused);
  $("#pc").textContent = en
    ? audio.paused
      ? "PLAY"
      : "PAUSE"
    : audio.paused
      ? "播放"
      : "暂停";
  if (audio.duration) {
    $("#end").textContent = fmt(audio.duration);
    $("#elapsed").textContent = fmt(audio.currentTime);
    slider.value = (1000 * audio.currentTime) / audio.duration;
  }
}
for (const e of ["play", "pause", "ended", "loadedmetadata", "timeupdate"])
  audio.addEventListener(e, update);
slider.oninput = () => {
  if (audio.duration)
    audio.currentTime = (audio.duration * slider.value) / 1000;
};
function layout(t) {
  const intro = $("article"),
    panel = $("section"),
    home = $("#home");
  const fade = Math.min(1, t * 2),
    show = Math.max(0, t * 2 - 1);
  intro.style.opacity = 1 - fade;
  intro.style.visibility = fade >= 1 ? "hidden" : "visible";
  intro.style.transform = "translateY(" + -8 * fade + "px)";
  panel.style.opacity = show;
  panel.style.visibility = show > 0 ? "visible" : "hidden";
  panel.style.transform = "translateY(" + (1 - show) * 8 + "px)";
  home.style.opacity = show;
  home.style.visibility = show > 0 ? "visible" : "hidden";
}
function travel(to) {
  if (to === target) return;
  target = to;
  cancelAnimationFrame(frame);
  let start = performance.now(),
    initial = progress;
  body.classList.toggle("explore", !!to);
  function tick(now) {
    const x = matchMedia("(prefers-reduced-motion: reduce)").matches
      ? 1
      : Math.min(
          1,
          Math.max(
            0,
            (now - start) / Math.max(1, 480 * Math.abs(to - initial)),
          ),
        );
    progress = initial + (to - initial) * x * x * x * (10 - 15 * x + 6 * x * x);
    layout(progress);
    if (x < 1) frame = requestAnimationFrame(tick);
  }
  frame = requestAnimationFrame(tick);
}
function toggle() {
  if (!target || audio.paused) {
    $("#msg").textContent = "";
    audio.play().catch((err) => {
      if (err.name === "AbortError") return;
      $("#msg").textContent = retry();
    });
    travel(1);
  } else audio.pause();
}
$("#key").onclick = $("#sample").onclick = toggle;
$("#home").onclick = () => {
  audio.pause();
  travel(0);
};
window.addEventListener("resize", () => layout(progress));
update();
let index = 0,
  indicate = () => {
    for (const [id, i] of [
      ["music", 0],
      ["tts", 1],
    ])
      $("#" + id).setAttribute("aria-pressed", i === index);
  };
const sample = () => stations[index][en ? "en" : "zh"];
let lastCue = "",
  cueTimer;
function follow() {
  clearTimeout(cueTimer);
  const rows = sample().lines,
    time = audio.currentTime;
  let n = 0;
  while (n + 1 < rows.length && time >= rows[n + 1][0]) n++;
  const id = [index, n, en].join("/");
  if (id !== lastCue) {
    lastCue = id;
    const isMusic = !index;
    const text =
      rows[n][1] || (n === 0 ? (en ? "Intro" : "前奏") : en ? "Outro" : "尾奏");
    const lines = [rows[n - 1]?.[1] || "", text, rows[n + 1]?.[1] || ""];
    const box = $("#cues");
    box.classList.toggle("instrumental", isMusic && !rows[n][1]);
    [...box.children].forEach((line, i) => {
      line.textContent = lines[i];
      line.style.fontSize = "";
      if (line.scrollWidth > box.clientWidth && box.clientWidth)
        line.style.fontSize =
          ((parseFloat(getComputedStyle(line).fontSize) * box.clientWidth) /
            line.scrollWidth) *
            0.99 +
          "px";
    });
  }
  if (!audio.paused && rows[n + 1])
    cueTimer = setTimeout(
      follow,
      Math.max(35, ((rows[n + 1][0] - time) * 1000) / audio.playbackRate),
    );
}
for (const event of [
  "timeupdate",
  "play",
  "pause",
  "seeking",
  "seeked",
  "loadedmetadata",
  "ended",
])
  audio.addEventListener(event, follow);
window.addEventListener("resize", () => {
  lastCue = "";
  follow();
});

function selectStation(next, force = false) {
  if (!force && index === next) {
    indicate();
    return;
  }
  index = next;
  const playing = !audio.paused;
  audio.src = sample().src;
  slider.value = 0;
  $("#elapsed").textContent = "0:00";
  $("#end").textContent = "--:--";
  trackInfo();
  follow();
  $("#msg").textContent = "";
  indicate();
  if (playing)
    audio.play().catch((e) => {
      if (e.name !== "AbortError") $("#msg").textContent = retry();
    });
  update();
}
$("#music").onclick = () => selectStation(0);
$("#tts").onclick = () => selectStation(1);
const retry = () => (en ? "Press the play button to retry" : "请按播放键重试");
function sampleInfo() {
  const duration = Math.round(audio.duration);
  $("#sample").textContent =
    $("h2").textContent +
    (duration ? "  ·  " + fmt(duration).padStart(5, "0") : "");
}
audio.addEventListener("loadedmetadata", sampleInfo);
audio.addEventListener("durationchange", sampleInfo);
function trackInfo() {
  const st = stations[index];
  $("#engine").textContent = st.model;
  $("h2").textContent = sample().title;
  sampleInfo();
  $("section p").textContent =
    st.model + (en ? " · Offline on Xiaomi 15" : "　·　小米 15 离线生成");
  $("#tracktype").textContent = en
    ? index
      ? "Text to speech"
      : "Music generation"
    : index
      ? "TTS 朗读"
      : "音乐生成";
}
let renderLabels;
function localize() {
  $("#cues").lang = en ? "en" : "zh-CN";
  document.documentElement.lang = en ? "en" : "zh-CN";
  $("#guide").textContent = en ? "Install guide" : "安装指南";
  $("#guide").href = "download.html?lang=" + (en ? "en" : "zh");
  $("#lang").textContent = en ? "中文" : "English";
  $("#lang").lang = en ? "zh-CN" : "en";
  $("#home").textContent = en ? "← Home" : "← 返回首页";
  $("h1").innerHTML = en
    ? "The best sound,<br>within reach."
    : "最好的声音，<br>就在手边。";
  $("article p").textContent = en
    ? "Fast, low-power AI audio engine"
    : "高速、低功耗的 AI 音频引擎";
  if (renderLabels) renderLabels();
  else {
    $("#music").innerHTML = en ? "Music" : "音乐<br>生成";
    $("#tts").innerHTML = en ? "TTS" : "TTS<br>朗读";
  }
  $("#download").title = en
    ? "Download the latest Bellbird release"
    : "下载 Bellbird 最新版";
  for (const [el, value] of [
    [$("#download"), $("#download").title],
    [$("#music"), en ? "Music generation" : "音乐生成"],
    [$("#tts"), en ? "Text to speech" : "TTS 朗读"],
    [slider, en ? "Playback position" : "进度"],
  ])
    el.setAttribute("aria-label", value);
  if ($("#msg").textContent) $("#msg").textContent = retry();
  lastCue = "";
  trackInfo();
  follow();
  update();
}
$("#lang").onclick = () => {
  en = !en;
  selectStation(index, true);
  localize();
  try {
    localStorage.setItem("bellbird.locale", en ? "en" : "zh");
  } catch {}
  try {
    const url = new URL(location.href);
    url.searchParams.set("lang", en ? "en" : "zh");
    history.replaceState(null, "", url);
  } catch {}
};
selectStation(0, true);
localize();
layout(0);
const state = {
  get index() {
    return index;
  },
  get en() {
    return en;
  },
};
if (
  $("canvas").getContext("webgl2", {
    alpha: true,
    antialias: true,
    powerPreference: "low-power",
  })
) {
  import("./panel.js")
    .then((m) => m.setup(state, selectStation))
    .then((panel) => {
      ({ syncKey, indicate, renderLabels } = panel);
      lastCue = "";
      follow();
    })
    .catch((err) => {
      body.classList.remove("ready");
      console.warn("Using basic player", err);
    });
}
setupWaitlist(() => en);
