const CHIP_ALIASES = new Map([
  ["sd8eliteg6", "v85"],
  ["8elitegen6", "v85"],
  ["sm8950", "v85"],
  ["sm8975", "v85"],
  ["sd8eliteg5", "v81"],
  ["8elitegen5", "v81"],
  ["sm8850", "v81"],
  ["sd8elite", "v79"],
  ["8elite", "v79"],
  ["sm8750", "v79"],
  ["sd8gen3", "v75"],
  ["8gen3", "v75"],
  ["sm8650", "v75"],
  ["sm8650q", "v75"],
  ["sd8gen2", "v73"],
  ["8gen2", "v73"],
  ["sm8550", "v73"],
  ["sd8g1", "v69"],
  ["sd8plusgen1", "v69"],
  ["8plusgen1", "v69"],
  ["8gen1", "v69"],
  ["sm8475", "v69"],
  ["sm8450", "v69"],
  ["dimensity9400", "mt6991"],
  ["dimensity9400+", "mt6991"],
  ["9400+", "mt6991"],
  ["dimensity", "mt6991"],
  ["mtk", "mt6991"],
  ["天玑9400+", "mt6991"],
  ["天玑9400", "mt6991"],
  ["天玑", "mt6991"],
]);

const DETECT_ONLY_CHIPS = new Map([
  ["sm8635", { code: "SM8635", arch: "v73", zh: "骁龙 8s Gen 3", en: "Snapdragon 8s Gen 3" }],
  ["8sgen3", { code: "SM8635", arch: "v73", zh: "骁龙 8s Gen 3", en: "Snapdragon 8s Gen 3" }],
  ["sd8sgen3", { code: "SM8635", arch: "v73", zh: "骁龙 8s Gen 3", en: "Snapdragon 8s Gen 3" }],
  ["sm8735", { code: "SM8735", arch: "v73", zh: "骁龙 8s Gen 4", en: "Snapdragon 8s Gen 4" }],
  ["8sgen4", { code: "SM8735", arch: "v73", zh: "骁龙 8s Gen 4", en: "Snapdragon 8s Gen 4" }],
  ["sd8sgen4", { code: "SM8735", arch: "v73", zh: "骁龙 8s Gen 4", en: "Snapdragon 8s Gen 4" }],
  ["sm7675", { code: "SM7675", arch: "v73", zh: "骁龙 7+ Gen 3", en: "Snapdragon 7+ Gen 3" }],
  ["7+gen3", { code: "SM7675", arch: "v73", zh: "骁龙 7+ Gen 3", en: "Snapdragon 7+ Gen 3" }],
  ["sd7+gen3", { code: "SM7675", arch: "v73", zh: "骁龙 7+ Gen 3", en: "Snapdragon 7+ Gen 3" }],
]);

for (const [id, chip] of Object.entries(RELEASES.chips)) {
  CHIP_ALIASES.set(id.toLowerCase(), id);
  if (/^v[0-9]+$/.test(id)) CHIP_ALIASES.set("qnn:" + id, id);
  for (const model of chip.models) CHIP_ALIASES.set(model.toLowerCase(), id);
}

const ISSUE_URL =
  "https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml";
const RELEASES_URL = "https://github.com/keanji-x/bellbird/releases";

function resolveLang(searchParams) {
  const param = (searchParams.get("lang") || "").trim().toLowerCase();
  if (param === "en") return "en";
  if (param === "zh" || param === "zh-cn" || param === "zh-hans") return "zh";
  const langs =
    Array.isArray(navigator.languages) && navigator.languages.length
      ? navigator.languages
      : [navigator.language || "zh"];
  return langs.some((l) => String(l).toLowerCase().startsWith("zh"))
    ? "zh"
    : "en";
}

function resolveChipAlias(raw) {
  const lower = String(raw || "").trim().toLowerCase();
  if (!lower) return undefined;
  return (
    CHIP_ALIASES.get(lower) ||
    CHIP_ALIASES.get(lower.replace(/[\s·/-]/g, ""))
  );
}

function resolveDetectOnlyChip(raw) {
  const lower = String(raw || "").trim().toLowerCase();
  if (!lower) return undefined;
  return (
    DETECT_ONLY_CHIPS.get(lower) ||
    DETECT_ONLY_CHIPS.get(lower.replace(/[\s·/-]/g, ""))
  );
}

const { assets, chips, mirrors = {} } = RELEASES;
const coreReady = Boolean(RELEASES.coreReady);
const minCoreVersion =
  typeof RELEASES.minCoreVersion === "string" ? RELEASES.minCoreVersion.trim() : "";
const coreFile = assets.core_qcom;
const detectUrl = assets.detect?.downloadUrl || RELEASES_URL;
const mirrorCn = mirrors.cn || "https://modelscope.cn/models/KeanjiX/bellbird";
const mirrorIntl = mirrors.intl || "https://huggingface.co/xiejiann/bellbird";

const params = new URLSearchParams(location.search);
const get = (id) => document.getElementById(id);
const en = resolveLang(params) === "en";
const tr = (zh, english) => (en ? english : zh);

const toggle = get("lang-toggle");
toggle.onclick = () => {
  const url = new URL(location.href);
  url.searchParams.set("lang", en ? "zh" : "en");
  location.href = url.href;
};

get("mirror-cn").href = mirrorCn;
get("mirror-intl").href = mirrorIntl;
get("detect-link").href = detectUrl;
get("issue-link").href = ISSUE_URL;

function chipLabel(arch) {
  const info = chips[arch];
  if (!info) return arch || "";
  return [en ? info.name : info.nameZh, info.models.join(" / ")]
    .filter(Boolean)
    .join(" · ");
}

function makeActionLink(href, text, className) {
  const a = document.createElement("a");
  a.href = href;
  a.textContent = text;
  a.className = className;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function supportedSummary() {
  return tr(
    "当前支持范围：骁龙 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)",
    "Supported range: Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)",
  );
}

function showGuidance(reason, chipInfo = null) {
  const box = get("guidance");
  const titleEl = get("guidance-title");
  const bodyEl = get("guidance-body");
  const scopeEl = get("guidance-scope");
  const actionsEl = get("guidance-actions");

  actionsEl.replaceChildren();

  if (reason === "v69_no_w4a16") {
    titleEl.textContent = tr(
      "暂不支持此芯片（Hexagon v69）",
      "Chipset unsupported (Hexagon v69)",
    );
    bodyEl.textContent = tr(
      "骁龙 8+ / 8 Gen 1 及更早芯片缺少原生 W4A16 NPU 指令，暂不支持运行端侧语音模型，请勿下载模型包以免白耗流量与空间。",
      "Snapdragon 8+/8 Gen 1 and earlier (Hexagon v69) lack native W4A16 NPU instructions and are unsupported. Avoid downloading model packs to save bandwidth and storage.",
    );
    scopeEl.textContent = supportedSummary();
    actionsEl.append(
      makeActionLink(
        ISSUE_URL,
        tr("反馈机型需求 ↗", "Request device support ↗"),
        "guidance-link",
      ),
    );
  } else if (reason === "mediatek_npu_closed") {
    const label =
      chipInfo && chips[chipInfo]
        ? chipLabel(chipInfo)
        : tr("联发科天玑", "MediaTek Dimensity");
    titleEl.textContent = tr(
      "暂不支持联发科天玑 NPU",
      "MediaTek Dimensity NPU not yet supported",
    );
    bodyEl.textContent = tr(
      `${label} 的 NeuroPilot NPU 暂未向第三方应用开放，目前无法启用 NPU 加速。我们计划后续独立通过 Vulkan Compute GPU 后端支持天玑芯片。`,
      `MediaTek NeuroPilot NPU on ${label} is closed and NDA-gated for third-party apps. Future Dimensity support is planned separately via Vulkan Compute GPU.`,
    );
    scopeEl.textContent = supportedSummary();
    actionsEl.append(
      makeActionLink(
        ISSUE_URL,
        tr("反馈机型需求 ↗", "Request device support ↗"),
        "guidance-link",
      ),
    );
  } else if (reason === "detect_only") {
    const label =
      chipInfo && typeof chipInfo === "object"
        ? `${en ? chipInfo.en : chipInfo.zh} · ${chipInfo.code}`
        : tr("待验证高通芯片", "Qualcomm chipset");
    titleEl.textContent = tr(
      "暂不支持当前 FP16/混合精度 v73 模型包（detect_only）",
      "Incompatible with current FP16/mixed-FP16 v73 packs (detect_only)",
    );
    bodyEl.textContent = tr(
      `已识别到 ${label}，但 QAIRT 2.53.0 实证其 v73 HTP 缺少原生 FP16 运算能力（报 error 3110），无法加载当前 v73 模型包。请勿下载以免白耗流量，后续如需支持需独立纯整数 QDQ 导出。`,
      `Recognized ${label}, but QAIRT 2.53.0 confirms its v73 HTP lacks native FP16 support (error 3110) and cannot load current v73 packs. Avoid downloading for now; future support requires integer-only QDQ graphs.`,
    );
    scopeEl.textContent = supportedSummary();
    actionsEl.append(
      makeActionLink(
        detectUrl,
        tr("下载 Bellbird-Detect.apk", "Download Bellbird-Detect.apk"),
        "btn btn--ghost",
      ),
      makeActionLink(
        ISSUE_URL,
        tr("提交设备硬件报告 ↗", "File device report ↗"),
        "guidance-link",
      ),
    );
  } else {
    titleEl.textContent = tr(
      "暂未匹配到已支持芯片",
      "No matching supported chipset",
    );
    bodyEl.textContent = tr(
      "Bellbird 目前仅支持具备原生 W4A16 的高通骁龙 NPU，暂不提供 v69 或纯 CPU 通用包。可运行零权限检测工具导出硬件报告，帮助我们评估适配。",
      "Bellbird currently supports Qualcomm Snapdragon NPUs with native W4A16 only (no v69 or pure-CPU build). Run the zero-permission detector to share a hardware report.",
    );
    scopeEl.textContent = supportedSummary();
    actionsEl.append(
      makeActionLink(
        detectUrl,
        tr("下载 Bellbird-Detect.apk", "Download Bellbird-Detect.apk"),
        "btn btn--ghost",
      ),
      makeActionLink(
        ISSUE_URL,
        tr("提交设备硬件报告 ↗", "File device report ↗"),
        "guidance-link",
      ),
    );
  }

  box.hidden = false;
}

if (en) {
  document.documentElement.lang = "en";
  document.title = "Bellbird · Installation guide";
  toggle.lang = "zh-CN";
  toggle.setAttribute("aria-label", "切换到中文");
  toggle.querySelector(".nav-label").textContent = "简体中文";
  toggle.querySelector(".lang-short").textContent = "中";
  get("nav-listen").href = "./index.html?lang=en&track=0#listen";
  get("nav-listen").setAttribute("aria-label", "Listen");
  get("nav-listen").querySelector("span").textContent = "Listen";
  get("brand-link").href = "./index.html?lang=en";
  document.querySelector("h1").textContent = "Install Bellbird";
  document.querySelector("meta[name=description]").content =
    "Download the single Qualcomm multi-arch Bellbird Core APK, check supported chipsets, and download .bbpack models in-app.";
  get("step1-title").textContent = "Download Core APK";
  get("step2-title").textContent = "Open Bellbird & download a model";
  get("step3-title").textContent = "Start listening";
  get("coreLabel").textContent = "Bellbird Qualcomm Core (1 APK)";
  get("upgrade").querySelector("summary").textContent = "Before upgrading";
  get("warning").textContent =
    "In-place downgrade may be unavailable. Open Bellbird after installing to download a matching model. ";
  get("notes").textContent = "Release notes ↗";
  get("boundary-note").textContent =
    "Supports Qualcomm Snapdragon flagships with native W4A16 (Snapdragon 8 Elite Gen 6 / 8 Elite Gen 5 / 8 Elite / 8 Gen 3 / 8 Gen 2). v69 (8+/8 Gen 1 and earlier) and pure-CPU builds are unsupported; Dimensity is planned via Vulkan GPU.";
  get("help-prefix").textContent = "Unsure about your chipset?";
  get("detect-link").textContent = "Download Bellbird-Detect.apk";
  get("issue-link").textContent = "File device report ↗";
  const bbpackDesc = get("bbpackDesc");
  bbpackDesc.replaceChildren(
    document.createTextNode(
      "Bellbird detects your chipset automatically. On the full-screen model page, choose ",
    ),
    Object.assign(document.createElement("strong"), {
      textContent: "ModelScope (CN)",
    }),
    document.createTextNode(", "),
    Object.assign(document.createElement("strong"), {
      textContent: "Hugging Face (Global)",
    }),
    document.createTextNode(", or "),
    Object.assign(document.createElement("strong"), {
      textContent: "Local Folder",
    }),
    document.createTextNode(" to download and verify your matching "),
    Object.assign(document.createElement("code"), { textContent: ".bbpack" }),
    document.createTextNode("."),
  );
  get("mirrorLabel").textContent = "Offline manual download:";
  const steps = document.querySelectorAll(".steps");
  steps[0].replaceChildren(
    Object.assign(document.createElement("strong"), {
      textContent: "In Bellbird",
    }),
    document.createTextNode(
      ", finish downloading a model and set Bellbird as your preferred Android TTS engine.",
    ),
  );
  steps[1].replaceChildren(
    Object.assign(document.createElement("strong"), {
      textContent: "In your reader",
    }),
    document.createTextNode(", open a book and choose system TTS."),
  );
}

if (RELEASES.unverified) {
  get("warning").prepend(
    tr("当前版本尚待真机验证。", "This build awaits device testing. "),
  );
}

// Core APK download row
const coreBtn = get("core");
const statusNote = get("modelStatusNote");
if (coreReady && coreFile?.downloadUrl) {
  coreBtn.classList.remove("btn--disabled");
  coreBtn.classList.add("btn--primary");
  coreBtn.removeAttribute("aria-disabled");
  coreBtn.href = coreFile.downloadUrl;
  coreBtn.textContent = "↓ " + coreFile.size;
  get("coreMeta").textContent = tr(
    `Android · ARM64 · 自动识别高通 NPU · ${coreFile.version}`,
    `Android · ARM64 · Auto-detects Snapdragon NPU · ${coreFile.version}`,
  );
  get("notes").href = coreFile.releaseUrl;
} else {
  coreBtn.classList.remove("btn--primary");
  coreBtn.classList.add("btn--disabled");
  coreBtn.setAttribute("aria-disabled", "true");
  coreBtn.removeAttribute("href");
  coreBtn.textContent = minCoreVersion
    ? tr(`${minCoreVersion} 即将发布`, `${minCoreVersion} coming soon`)
    : tr("即将发布", "Coming soon");
  get("coreMeta").textContent = minCoreVersion
    ? tr(
        `Android · ARM64 · 自动识别高通 NPU（${minCoreVersion} 起支持应用内直下 .bbpack）`,
        `Android · ARM64 · Auto-detects Snapdragon NPU (in-app .bbpack starts in ${minCoreVersion})`,
      )
    : tr(
        "Android · ARM64 · 自动识别高通 NPU（支持应用内直下 .bbpack）",
        "Android · ARM64 · Auto-detects Snapdragon NPU (in-app .bbpack downloads)",
      );
  get("notes").href = RELEASES_URL;
  statusNote.hidden = false;
  statusNote.textContent = minCoreVersion
    ? tr(
        `新版主程序（${minCoreVersion}）与 .bbpack 模型正在打包上架，发布后可在此一键下载。`,
        `Core ${minCoreVersion} and signed .bbpack models are being packaged for release.`,
      )
    : tr(
        "新版主程序与 .bbpack 模型正在打包上架，发布后可在此一键下载。",
        "New Core APK and signed .bbpack models are being packaged for release.",
      );
}

// Resolve optional ?chip= deep link from the App or homepage
if (params.has("chip")) {
  const rawChip = (params.get("chip") || "").trim().toLowerCase();
  const detectChip = resolveDetectOnlyChip(rawChip);
  const aliasArch = resolveChipAlias(rawChip);
  if (detectChip) {
    showGuidance("detect_only", detectChip);
  } else if (aliasArch && chips[aliasArch]?.unsupported) {
    showGuidance(chips[aliasArch].unsupportedReason || "unsupported", aliasArch);
  } else if (!(aliasArch && chips[aliasArch]?.supported)) {
    showGuidance("other");
  }
}
