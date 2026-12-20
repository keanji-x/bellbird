const CHIP_ALIASES = new Map([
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

const { assets, chips, phones, mirrors = {} } = RELEASES;
const coreReady = Boolean(RELEASES.coreReady);
const releasesUrl = "https://github.com/keanji-x/bellbird/releases";
const detectUrl =
  assets.detect?.downloadUrl ||
  "https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0";
const mirrorCn = mirrors.cn || "https://modelscope.cn/models/KeanjiX/bellbird";
const mirrorIntl = mirrors.intl || "https://huggingface.co/xiejiann/bellbird";

const params = new URLSearchParams(location.search);
const get = (id) => document.getElementById(id);
const chip = get("chip");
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
  get("reset").setAttribute("aria-label", "Clear");
  get("results").setAttribute("aria-label", "Matches");
  get("brands").setAttribute("aria-label", "Brands");
  document.querySelector("h1").textContent = "Install Bellbird";
  document.querySelector("meta[name=description]").content =
    "Download the Bellbird Core APK for your phone and download .bbpack models in-app.";
  get("install-title").textContent = "Install app & download model";
  get("listen-title").textContent = "Start listening";
  get("none").textContent =
    "No match. Check the full model name or choose by chipset.";
  get("upgrade").querySelector("summary").textContent = "Before upgrading";
  get("warning").textContent =
    "In-place downgrade may be unavailable. Open Bellbird after installing to download a matching model. ";
  get("notes").textContent = "Release notes ↗";
  get("coreLabel").textContent = "Download Bellbird Core (1 APK)";
  get("bbpackTitle").textContent = "Open Bellbird to download a model";
  const bbpackDesc = get("bbpackDesc");
  bbpackDesc.replaceChildren(
    document.createTextNode(
      "On the full-screen model page, choose ",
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
  get("mirrorLabel").textContent = "Offline manual download: ";
  const steps = document.querySelectorAll(".steps");
  steps[0].replaceChildren(
    Object.assign(document.createElement("strong"), {
      textContent: "In Bellbird",
    }),
    document.createTextNode(
      ", download a model and set it as your preferred Android TTS engine.",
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

const norm = (s) =>
  s
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[ .·/-]/g, "");

function brandName(brand) {
  return en && !/^[a-z0-9 ]+$/i.test(brand)
    ? phones[brand].aliases?.[0] || brand
    : brand;
}

function brandIcon(img, brand) {
  const group = phones[brand];
  img.alt = "";
  img.src = "icons/" + group.icon;
  img.style.backgroundColor = group.background || "transparent";
}

function chipLabel(arch, full = false) {
  const info = chips[arch];
  if (!info) return arch || "";
  const models = full ? info.models : info.models.slice(0, 1);
  return [en ? info.name : info.nameZh, models.join(" / ")]
    .filter(Boolean)
    .join(" · ");
}

function chipTerms(arch) {
  const info = chips[arch];
  return [arch, info.name, info.nameZh, ...info.models].map(norm);
}

function available(arch) {
  const info = chips[arch];
  return Boolean(
    info &&
      !info.unsupported &&
      info.core &&
      assets[info.core]?.downloadUrl,
  );
}

function chipSortValue(arch) {
  const m = /^v(\d+)$/.exec(arch);
  return m ? Number(m[1]) : 0;
}

const archRows = Object.keys(chips)
  .filter(available)
  .sort((a, b) => chipSortValue(b) - chipSortValue(a))
  .map((arch) => ({
    arch,
    label: chipLabel(arch, true),
    terms: chipTerms(arch),
  }));

const series = Object.entries(phones).flatMap(([brand, group]) =>
  group.devices
    .filter((device) => available(device.arch))
    .map((device) => {
      const { arch, model, variants = [], aliases = [], note } = device;
      const enModel = model.replace(" 系列", " series");
      const label = brandName(brand) + " " + (en ? enModel : model);
      const modelForms = Array.from(new Set([model, enModel, ...variants]));
      const names = [brand, ...(group.aliases || [])].flatMap((prefix) =>
        modelForms.map((value) => prefix + " " + value),
      );
      const identifiers = Array.from(
        new Set([label, ...names, ...aliases].map(norm)),
      );
      return {
        brand,
        arch,
        label,
        name: brand + " " + model,
        models: variants,
        note,
        identifiers,
        terms: [...identifiers, ...chipTerms(arch)],
      };
    }),
);

function setLink(id, file) {
  const link = get(id);
  link.href = file.downloadUrl;
  link.textContent = "↓ " + file.size;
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
    "当前支持范围：骁龙 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)",
    "Supported range: Snapdragon 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)",
  );
}

function hideGuidance() {
  const box = get("guidance");
  box.hidden = true;
  get("guidance-title").textContent = "";
  get("guidance-body").textContent = "";
  get("guidance-scope").textContent = "";
  get("guidance-actions").replaceChildren();
}

function showGuidance(reason, arch = null) {
  const box = get("guidance");
  const titleEl = get("guidance-title");
  const bodyEl = get("guidance-body");
  const scopeEl = get("guidance-scope");
  const actionsEl = get("guidance-actions");

  get("matched").hidden = true;
  get("waiting").hidden = true;
  actionsEl.replaceChildren();

  if (reason === "v69_no_w4a16") {
    titleEl.textContent = tr(
      "暂不支持此芯片（Hexagon v69）",
      "Chipset unsupported (Hexagon v69)",
    );
    bodyEl.textContent = tr(
      "骁龙 8+ / 8 Gen 1 及更早芯片缺少原生 W4A16 NPU 指令，暂不支持运行端侧语音模型。已禁用下载，避免白耗流量与存储空间。",
      "Snapdragon 8+/8 Gen 1 and earlier (Hexagon v69) lack native W4A16 NPU instructions and are unsupported. Downloads are disabled to save bandwidth and storage.",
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
    const label = arch && chips[arch] ? chipLabel(arch) : tr("联发科天玑", "MediaTek Dimensity");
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
      arch && typeof arch === "object"
        ? `${en ? arch.en : arch.zh} · ${arch.code}`
        : tr("待验证高通芯片", "Qualcomm chipset");
    titleEl.textContent = tr(
      "芯片待实机验证（暂未开放下载）",
      "Chipset awaiting device verification",
    );
    bodyEl.textContent = tr(
      `已识别到 ${label}，但尚未收集实机 soc_id 与 NPU 验收记录，运行时仍按安全策略回退。请运行零权限 Bellbird-Detect.apk 提交设备报告，协助我们尽快开放适配。`,
      `Recognized ${label}, pending real-device soc_id and NPU verification. Run zero-permission Bellbird-Detect.apk and file a device report to help enable support.`,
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
      "暂未找到匹配的已支持芯片",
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

let byChip = false,
  selected = null,
  options = [],
  active = -1;
const list = get("results");

function closeList() {
  list.hidden = true;
  active = -1;
  chip.setAttribute("aria-expanded", "false");
  chip.removeAttribute("aria-activedescendant");
}

function update(row, syncUrl = true) {
  selected = row;
  const id = row?.arch,
    info = chips[id];
  const coreFile = available(id) ? assets[info.core] : null;
  get("phone").hidden = !row?.brand;
  if (row?.brand) brandIcon(get("phone"), row.brand);
  get("silicon").toggleAttribute("hidden", !row || !!row.brand);
  get("glass").toggleAttribute("hidden", !!row);
  get("reset").hidden = !chip.value;
  get("brands").hidden = byChip || !!chip.value;
  get("matched").hidden = !coreFile;
  get("match").hidden = !coreFile && !info?.unsupported;
  get("waiting").hidden = !!coreFile;
  get("waiting").textContent = byChip
    ? tr("选择芯片后即可下载。", "Choose a chipset to see the download.")
    : tr("选择型号后即可下载。", "Choose your phone to see the download.");
  get("upgrade").open = false;
  get("variants").hidden = !row?.models?.length;
  get("variants").textContent = row?.models?.length
    ? tr("适用机型：", "Models · ") +
      row.models.join(en ? ", " : "、") +
      (row.note
        ? en
          ? " (" + row.note.replace("不含", "except") + ")"
          : "（" + row.note + "）"
        : "")
    : "";
  get("chipName").textContent = coreFile
    ? byChip
      ? tr("已匹配芯片", "Chipset selected")
      : chipLabel(id)
    : info?.unsupported
      ? chipLabel(id)
      : "";

  get("none").hidden = true;
  if (coreFile) {
    hideGuidance();
    const coreBtn = get("core");
    const statusNote = get("modelStatusNote");
    if (coreReady) {
      coreBtn.classList.remove("btn--disabled");
      coreBtn.removeAttribute("aria-disabled");
      setLink("core", coreFile);
      get("coreMeta").textContent = `${row.label} · ${coreFile.version}`;
      get("notes").href = coreFile.releaseUrl;
      if (info.modelPublished) {
        statusNote.hidden = true;
        statusNote.textContent = "";
      } else {
        statusNote.hidden = false;
        statusNote.textContent = tr(
          `该芯片（${id}）已纳入主程序支持范围，对应 .bbpack 模型即将上架，上架后可在应用内直下。`,
          `This chipset (${id}) is supported by Core; its .bbpack model is being published to mirrors shortly.`,
        );
      }
    } else {
      coreBtn.classList.add("btn--disabled");
      coreBtn.setAttribute("aria-disabled", "true");
      coreBtn.removeAttribute("href");
      coreBtn.textContent = tr("v0.4.0 即将发布", "v0.4.0 coming soon");
      get("coreMeta").textContent = tr(
        `${row.label} · 兼容高通通用主程序（v0.4.0 起支持应用内直下 .bbpack）`,
        `${row.label} · Compatible with Qualcomm Core (in-app .bbpack starts in v0.4.0)`,
      );
      get("notes").href = releasesUrl;
      statusNote.hidden = false;
      statusNote.textContent = tr(
        "新版主程序（v0.4.0）与 .bbpack 模型正在打包上架，发布后可在此一键下载。",
        "Core v0.4.0 and signed .bbpack models are being packaged for release.",
      );
    }
  } else {
    const coreBtn = get("core");
    coreBtn.classList.remove("btn--disabled");
    coreBtn.removeAttribute("aria-disabled");
    coreBtn.removeAttribute("href");
    get("coreMeta").textContent = "";
    get("notes").removeAttribute("href");
    get("modelStatusNote").hidden = true;
    get("modelStatusNote").textContent = "";
    if (info?.unsupported) {
      showGuidance(info.unsupportedReason || "unsupported", id);
    } else {
      hideGuidance();
    }
  }
  if (!syncUrl) return;
  const url = new URL(location.href);
  url.searchParams.delete("phone");
  url.searchParams.delete("chip");
  if (coreFile || info?.unsupported) {
    if (row?.brand && row?.name) url.searchParams.set("phone", row.name);
    else if (id) url.searchParams.set("chip", id);
  }
  if (url.href !== location.href) history.replaceState(null, "", url);
}

function choose(r) {
  chip.value = r.label;
  update(r);
  closeList();
  chip.blur();
}

for (const brand of Object.keys(phones)) {
  const button = document.createElement("button"),
    icon = new Image(30, 30);
  brandIcon(icon, brand);
  button.append(icon, brandName(brand));
  button.onclick = (e) => {
    e.stopPropagation();
    chip.focus();
    chip.value = brandName(brand);
    update(null);
    search(brand);
  };
  get("brands").append(button);
}

function search(brand) {
  const q = selected ? "" : norm(chip.value);
  if (!q && !byChip && !selected) {
    options = [];
    closeList();
    return;
  }
  options = (byChip ? archRows : series).filter((r) =>
    brand ? r.brand === brand : r.terms.some((t) => t.includes(q)),
  );
  list.replaceChildren();
  closeList();
  if (!options.length && !brand) {
    const detectChip = resolveDetectOnlyChip(chip.value);
    if (detectChip) {
      get("none").hidden = true;
      showGuidance("detect_only", detectChip);
      return;
    }
    const aliasArch = resolveChipAlias(chip.value);
    if (aliasArch && available(aliasArch)) {
      const chipRow = archRows.find((r) => r.arch === aliasArch);
      if (chipRow) options = [chipRow];
    } else if (aliasArch && chips[aliasArch]?.unsupported) {
      get("none").hidden = true;
      showGuidance(chips[aliasArch].unsupportedReason || "unsupported", aliasArch);
      return;
    }
  }
  if (!options.length) {
    get("none").hidden = false;
    showGuidance("other");
    return;
  }
  get("none").hidden = true;
  if (!selected) hideGuidance();
  options.forEach((r, i) => {
    const item = document.createElement("div");
    item.setAttribute("role", "option");
    item.id = "result-" + i;
    if (r.brand) {
      const icon = new Image(30, 30);
      brandIcon(icon, r.brand);
      item.append(icon);
    }
    const text = document.createElement("span");
    const label = document.createElement("b");
    label.textContent = r.label;
    text.append(label);
    if (!byChip) {
      const sub = document.createElement("small");
      sub.textContent = r.brand
        ? chipLabel(r.arch)
        : tr("按芯片匹配", "Match by chipset");
      text.append(sub);
    }
    const arrow = document.createElement("i");
    arrow.textContent = "›";
    item.append(text, arrow);
    item.onmousedown = (e) => e.preventDefault();
    item.onclick = () => choose(r);
    list.append(item);
  });
  chip.setAttribute("aria-expanded", "true");
  list.hidden = false;
  list.scrollTop = 0;
}

chip.oninput = () => {
  update(null);
  search();
};
chip.onfocus = () => {
  chip.select();
  search();
};
chip.onclick = () => {
  if (list.hidden) search();
};
chip.onkeydown = (e) => {
  if (e.isComposing) return;
  if (e.key === "Escape" || e.key === "Tab") {
    closeList();
    return;
  }
  if (e.key === "Enter" && !list.hidden && active >= 0) {
    e.preventDefault();
    choose(options[active]);
    return;
  }
  if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
  e.preventDefault();
  if (list.hidden) search();
  if (!options.length) return;
  active =
    e.key === "ArrowDown"
      ? (active + 1) % options.length
      : active <= 0
        ? options.length - 1
        : active - 1;
  Array.from(list.children).forEach((el, i) =>
    el.setAttribute("aria-selected", String(i === active)),
  );
  const item = list.children[active];
  chip.setAttribute("aria-activedescendant", item.id);
  item.scrollIntoView({ block: "nearest" });
};

document.addEventListener("click", (e) => {
  if (
    !list.contains(e.target) &&
    e.target !== chip &&
    e.target !== get("reset")
  )
    closeList();
});

function reset() {
  chip.value = "";
  update(null);
  chip.focus();
  search();
}
get("reset").onclick = reset;

function setMode(value) {
  byChip = value;
  get("prompt").textContent = value
    ? tr("选择手机芯片", "Choose a chipset")
    : tr("选择手机型号", "Choose a phone");
  get("switch").textContent = value
    ? tr("按型号选", "By phone")
    : tr("按芯片选", "By chip");
  chip.placeholder = value
    ? tr("搜索芯片名或编号", "Search chipset or ID")
    : tr("搜索品牌、型号或芯片", "Brand, model or chip");
}

get("switch").onclick = (e) => {
  e.stopPropagation();
  setMode(!byChip);
  reset();
};

// Deep links require one exact match. Partial matches are suggestions only.
const ambiguous = params.getAll("chip").length + params.getAll("phone").length > 1;
setMode(!ambiguous && params.has("chip"));
if (ambiguous) {
  update(null);
  get("waiting").textContent = tr(
    "链接中有多个型号或芯片，请重新选择。",
    "The link contains multiple devices or chipsets. Please select one.",
  );
} else if (byChip) {
  const rawChip = (params.get("chip") || "").trim().toLowerCase();
  const detectChip = resolveDetectOnlyChip(rawChip);
  const arch = resolveChipAlias(rawChip);
  const row = archRows.find((r) => r.arch === arch);
  if (detectChip) {
    chip.value = `${en ? detectChip.en : detectChip.zh} · ${detectChip.code}`;
    update(null, false);
    showGuidance("detect_only", detectChip);
  } else if (row) choose(row);
  else if (chips[arch]?.unsupported) {
    chip.value = chipLabel(arch, true);
    update({ arch, label: chipLabel(arch, true) }, false);
  } else {
    update(null, false);
    if (rawChip !== "other") get("none").hidden = false;
    showGuidance("other");
  }
} else {
  const initial = norm(params.get("phone") || "");
  const matches = series.filter((row) => row.identifiers.includes(initial));
  if (matches.length === 1) choose(matches[0]);
  else {
    update(null, false);
    if (initial) {
      get("none").hidden = false;
      showGuidance("other");
    }
  }
}
