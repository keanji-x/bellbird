const CHIP_ORDER = [...Object.keys(RELEASES.chips), "other"];
const CHIP_ALIASES = new Map([
  ["sd8elite", "v79"],
  ["8elite", "v79"],
  ["sd8gen3", "v75"],
  ["8gen3", "v75"],
  ["sd8gen2", "v73"],
  ["8gen2", "v73"],
  ["sd8g1", "v69"],
  ["sd8plusgen1", "v69"],
  ["8plusgen1", "v69"],
  ["8gen1", "v69"],
]);
for (const [id, chip] of Object.entries(RELEASES.chips)) {
  CHIP_ALIASES.set(id, id);
  if (/^v[0-9]+$/.test(id)) CHIP_ALIASES.set("qnn:" + id, id);
  for (const model of chip.models) CHIP_ALIASES.set(model.toLowerCase(), id);
}

const COPY = {
  zh: {
    pageTitle: "Bellbird · 选芯片下载引导",
    metaDescription: "按安卓手机芯片查看 Bellbird 离线朗读安装包和检测方法。",
    navListen: "试听样片",
    navHome: "返回首页",
    langSwitch: "English",
    langSwitchAria: "Switch to English",
    eyebrow: "Android · ARM64 · 离线朗读",
    heroTitle: "选好芯片，查看离线朗读安装指南。",
    heroSubtitle:
      "首次安装需要主程序和对应芯片的模型包。不确定型号时，可以先检测芯片。",
    deepLinkPrefix: "链接已选择",
    deepLinkSuffix: "（可在下方切换）",
    step1Title: "选择你的手机芯片",
    step1Sub: "请核对芯片名称和型号。同一系列的手机可能使用不同芯片。",
    step2Title: "下载与支持状态",
    step2Sub: "只显示与所选芯片匹配的公开安装包，或可选的检测工具。",
    step3Title: "安装并开始朗读",
    detectTitle: "确认芯片型号",
    step3SubReady: "安装完成后，在阅读软件中选择系统朗读。",
    step3SubOther: "可以直接查看手机设置，也可以用 Bellbird-Detect。",
    faqTitle: "常见问题",
    faqSub: "模型包、系统朗读与离线使用",
    other: "其他芯片 / 不确定",
    unknown: "查看检测方法",
    available: "已发布",
    unavailable: "模型包未发布",
    tool: "检测工具",
    ready:
      "首次安装请先装主程序，再装模型包。升级前查看主程序发布说明，已有模型包仍兼容时只需更新主程序。",
    missing: "该芯片暂无匹配的公开安装组合。请勿安装其他芯片的模型包。",
    detect: "不确定芯片型号？可用 Bellbird-Detect 在本机查看。",
    kindLabels: { core: "主程序", model: "模型包", detect: "检测工具" },
    pkgCopy: {
      core: { title: "Bellbird 主程序", desc: "提供朗读引擎和音色设置。" },
      model: {
        title: "模型包",
        desc: "包含离线朗读所需的数据，安装后没有桌面图标。",
      },
      detect: {
        title: "Bellbird-Detect",
        desc: "仅用于查看设备信息，无法用于朗读。",
      },
    },
    metaFile: "文件",
    metaSize: "大小",
    metaSha: "SHA-256",
    btnDownloadGithub: "从 GitHub 下载",
    btnReleasePage: "发布说明",
    btnShaFile: "校验文件",
    split: [
      {
        title: "依次安装两个 APK",
        body: "先安装主程序，再安装对应芯片的模型包。打开 Bellbird，确认已识别模型。",
      },
      {
        title: "设置系统朗读引擎",
        body: "在安卓文字转语音设置中将首选引擎切换为 Bellbird。",
      },
      { title: "打开阅读软件", body: "选择系统 TTS，打开一本书并开始朗读。" },
    ],
    check: [
      {
        title: "查看手机信息",
        body: "打开设置中的「关于手机」，查找处理器名称或型号。",
      },
      {
        title: "需要时使用检测工具",
        body: "若设置中未显示型号，可安装并打开 Bellbird-Detect，查看芯片信息。",
      },
      {
        title: "核对支持状态",
        body: "按型号回到上方选择芯片。暂无对应模型包时，请等待发布。",
      },
    ],
    faqs: [
      {
        q: "更新时需要重新下载模型吗？",
        a: "请查看主程序发布说明。若已安装的模型包仍兼容，更新主程序即可。",
      },
      {
        q: "模型包安装后为什么在手机桌面上找不到图标？",
        a: "这是刻意设计的。ModelPack 是零代码纯数据包 APK，刻意不注册桌面启动器入口，避免在桌面多出一个无用图标。装好后直接打开 Bellbird 主程序，主程序会自动识别并加载模型；如需卸载释放空间，在安卓「设置 → 应用管理」中找到对应模型包卸载即可。",
      },
      {
        q: "如何设为安卓系统 TTS，接入阅读（Legado）等软件？",
        a: "安装并打开 Bellbird，点击底部的「设为手机朗读引擎」（或手动前往：系统设置 → 无障碍 / 更多设置 → 文字转语音输出 → 将首选引擎切换为 Bellbird）。接着打开阅读（Legado）、静读天下、微信读书等支持系统朗读的软件，在朗读设置里选用「系统默认 / 系统 TTS」即可离线听书。",
      },

      {
        q: "朗读需要联网吗？",
        a: "安装好主程序和模型包后，Bellbird 可在本机离线合成语音。",
      },
    ],
    footerBack: "返回试听首页",
    footerReleases: "历史版本",
    footerSupport: "设备支持与安装",
    footerLicense: "Apache-2.0 开源 · 离线端侧语音",
  },
  en: {
    pageTitle: "Bellbird · Chipset Download Guide",
    metaDescription:
      "Find offline Bellbird TTS downloads and chipset detection instructions for Android.",
    navListen: "Listen",
    navHome: "Home",
    langSwitch: "简体中文",
    langSwitchAria: "切换到简体中文",
    eyebrow: "Android · ARM64 · 100% Offline · Zero Network Permission",

    heroTitle: "Choose your chipset for installation instructions.",
    heroSubtitle:
      "First-time setup requires the Core app and a matching ModelPack. Unsure of your chipset? Check it first.",
    deepLinkPrefix: "Selected by link",
    deepLinkSuffix: "(change below)",
    step1Title: "Choose your chipset",
    step1Sub:
      "Check the chipset name and model. Phones in the same series can use different chips.",
    step2Title: "Downloads and availability",
    step2Sub: "See matching public packages or the optional detection tool.",
    step3Title: "Install and start listening",
    detectTitle: "Check your chipset",
    step3SubReady: "After installation, select system TTS in your reader.",
    step3SubOther: "Use Android settings or Bellbird-Detect.",
    faqTitle: "Frequently asked questions",
    faqSub: "ModelPacks, system TTS and offline use",
    other: "Other / unsure",
    unknown: "Check chipset",
    available: "Available",
    unavailable: "ModelPack unavailable",
    tool: "Detection tool",
    ready:
      "Install Core first, then the ModelPack. For upgrades, check the Core release notes. Update only Core if your installed model is still compatible.",
    missing:
      "No matching public package pair is available. Avoid installing a ModelPack for another chipset.",
    detect: "Unsure of your chipset? Check it locally with Bellbird-Detect.",
    kindLabels: { core: "Core", model: "ModelPack", detect: "Detection tool" },
    pkgCopy: {
      core: {
        title: "Bellbird Core",
        desc: "The TTS engine and voice settings.",
      },
      model: {
        title: "ModelPack",
        desc: "Offline model data. This package has no launcher icon.",
      },
      detect: {
        title: "Bellbird-Detect",
        desc: "Checks device information only. It does not provide TTS.",
      },
    },
    metaFile: "File",
    metaSize: "Size",
    metaSha: "SHA-256",
    btnDownloadGithub: "Download from GitHub",
    btnReleasePage: "Release notes",
    btnShaFile: "Checksums",
    split: [
      {
        title: "Install both APKs",
        body: "Install Core first, then the matching ModelPack. Open Bellbird to check that it recognizes the model.",
      },
      {
        title: "Set the default engine",
        body: "Choose Bellbird as the preferred engine in Android text-to-speech settings.",
      },
      {
        title: "Open your reader",
        body: "Select system TTS and start reading a book aloud.",
      },
    ],
    check: [
      {
        title: "Check device settings",
        body: "Look for the processor name or model under About phone.",
      },
      {
        title: "Use the optional tool",
        body: "If the model is missing, install and open Bellbird-Detect to check your chipset.",
      },
      {
        title: "Check availability",
        body: "Select the matching chipset above. If no ModelPack is available, wait for a release.",
      },
    ],
    faqs: [
      {
        q: "Do I need to download the model again?",
        a: "Check the Core release notes. If your installed model is compatible, update only Core.",
      },
      {
        q: "Why does the ModelPack have no launcher icon?",
        a: "By design. The ModelPack is a zero-code pure-data APK with no LAUNCHER activity so it doesn’t clutter your home screen. Open the main Bellbird app and it will automatically locate and load the installed model. To free storage later, uninstall the ModelPack from Android Settings → Apps.",
      },
      {
        q: "How do I set Bellbird as system TTS for Legado or other readers?",
        a: "Open Bellbird and tap “Set as system TTS engine” (or navigate to Android Settings → Accessibility / System → Text-to-speech output → Preferred engine → Bellbird). Then open Legado, Moon+ Reader, or any reader that supports Android system TTS and select System TTS.",
      },

      {
        q: "Does speech synthesis require internet access?",
        a: "Once Core and the ModelPack are installed, Bellbird synthesizes speech offline on your device.",
      },
    ],
    footerBack: "Audio samples",
    footerReleases: "Release history",
    footerSupport: "Device support and installation",
    footerLicense: "Apache-2.0 · On-device speech",
  },
};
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

function resolveChip(searchParams) {
  const raw = (searchParams.get("chip") || "").trim().toLowerCase();

  const chip = CHIP_ALIASES.get(raw);
  if (chip && RELEASES.chips[chip]) return { chip, fromParam: true };
  return { chip: "other", fromParam: raw === "other" };
}
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "className") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(
      typeof child === "string" ? document.createTextNode(child) : child,
    );
  }
  return node;
}

function makeDownloadIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.9");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function makeChevronIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("class", "faq-chevron");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M5 7.5 10 12.5 15 7.5");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.8");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function shortSha(hash) {
  if (!hash) return "";
  return hash.length > 16 ? hash.slice(0, 8) + "…" + hash.slice(-6) : hash;
}

function availableAsset(id, kind) {
  const asset = RELEASES.assets[id];
  return asset?.kind === kind &&
    asset.status === "available" &&
    asset.downloadUrl
    ? asset
    : null;
}
function packagePair(id) {
  const chip = RELEASES.chips[id];
  if (!chip?.core || !chip.model) return null;
  const core = availableAsset(chip.core, "core");
  const model = availableAsset(chip.model, "model");
  return core && model ? [core, model] : null;
}
function getChipInfo(id, t) {
  const chip = RELEASES.chips[id];
  return chip
    ? { title: chip.name, code: chip.models.join(" / ") }
    : { title: t.other, code: t.unknown };
}
const initialParams = new URLSearchParams(location.search);
const initialChipState = resolveChip(initialParams);

const state = {
  lang: resolveLang(initialParams),
  chip: initialChipState.chip,
  deepLinked: initialChipState.fromParam,
};

function syncUrl() {
  const next = new URLSearchParams(location.search);
  next.set("lang", state.lang);
  next.set("chip", state.chip);
  const url = `${location.pathname}?${next.toString()}${location.hash}`;
  history.replaceState(null, "", url);
}

function getChipBadge(id, t) {
  if (id === "other") return { text: t.tool, tone: "tool" };
  return packagePair(id)
    ? { text: t.available, tone: "ready" }
    : { text: t.unavailable, tone: "upcoming" };
}
function renderPackageCard(pkg, t) {
  const text = t.pkgCopy[pkg.kind];
  const tool = pkg.kind === "detect";
  const statusText = tool ? t.tool : t.available;
  const statusTone = tool ? "tool" : "ready";
  const cardClass = "pkg-card pkg-card--primary";
  const metaItems = [
    el(
      "span",
      { className: "pkg-meta-item" },
      `${t.metaFile}: `,
      el("code", { text: pkg.fileName }),
    ),
    el(
      "span",
      { className: "pkg-meta-item" },
      `${t.metaSize}: `,
      el("strong", { text: pkg.size }),
    ),
  ];
  if (pkg.sha256) {
    metaItems.push(
      el(
        "span",
        { className: "pkg-meta-item" },
        `${t.metaSha}: `,
        el("code", { text: shortSha(pkg.sha256), title: pkg.sha256 }),
      ),
    );
  }

  const actions = [];

  actions.push(
    el(
      "a",
      {
        className: "btn btn--primary",
        href: pkg.downloadUrl,
        target: "_blank",
        rel: "noopener",
      },
      makeDownloadIcon(),
      `${t.btnDownloadGithub} (${pkg.size})`,
    ),
  );

  if (pkg.releaseUrl) {
    actions.push(
      el(
        "a",
        {
          className: "btn btn--ghost",
          href: pkg.releaseUrl,
          target: "_blank",
          rel: "noopener",
        },
        t.btnReleasePage,
      ),
    );
  }
  if (pkg.sha256Url) {
    actions.push(
      el(
        "a",
        {
          className: "btn btn--ghost",
          href: pkg.sha256Url,
          target: "_blank",
          rel: "noopener",
        },
        t.btnShaFile,
      ),
    );
  }
  return el(
    "article",
    { className: cardClass },
    el(
      "div",
      { className: "pkg-head" },
      el("span", { className: `badge badge--${statusTone}`, text: statusText }),
      el("span", {
        className: "tag-pill",
        text: `${pkg.version} · ${t.kindLabels[pkg.kind]}`,
      }),
    ),
    el("h3", {
      className: "pkg-title",
      text:
        pkg.kind === "model"
          ? RELEASES.chips[state.chip].name + " · " + text.title
          : text.title,
    }),
    el("p", { className: "pkg-desc", text: text.desc }),
    el("div", { className: "pkg-meta" }, ...metaItems),
    el("div", { className: "pkg-actions" }, ...actions),
  );
}

function renderPackages(t) {
  const container = document.getElementById("pkg-stage");
  const pair = packagePair(state.chip);
  const packages = pair || [availableAsset("detect", "detect")].filter(Boolean);
  container.replaceChildren(
    el("div", {
      className: "dl-notice",
      text: pair ? t.ready : state.chip === "other" ? t.detect : t.missing,
    }),
    el(
      "div",
      { className: "pkg-grid" },
      ...packages.map((pkg) => renderPackageCard(pkg, t)),
    ),
  );
}
function renderGuideSteps(t) {
  const list = document.getElementById("guide-steps");
  const sub = document.getElementById("step3-sub");
  list.replaceChildren();

  const ready = Boolean(packagePair(state.chip));
  const items = ready ? t.split : t.check;
  sub.textContent = ready ? t.step3SubReady : t.step3SubOther;
  document.getElementById("step3-title").textContent = ready
    ? t.step3Title
    : t.detectTitle;

  items.forEach((item, idx) => {
    list.append(
      el(
        "li",
        { className: "guide-step-card" },
        el("span", { className: "guide-step-idx", text: `STEP 0${idx + 1}` }),
        el("h3", { text: item.title }),
        el("p", { text: item.body }),
      ),
    );
  });
}

function renderFaq(t) {
  const container = document.getElementById("faq-list");
  container.replaceChildren();
  t.faqs.forEach((item, idx) => {
    const details = el(
      "details",
      { className: "faq-item", open: idx === 0 },
      el("summary", null, el("span", { text: item.q }), makeChevronIcon()),
      el("p", { className: "faq-body", text: item.a }),
    );
    container.append(details);
  });
}

function renderChipSelector(t) {
  const grid = document.getElementById("chip-grid");
  grid.replaceChildren();

  CHIP_ORDER.forEach((chipId, index) => {
    const info = getChipInfo(chipId, t);
    const badge = getChipBadge(chipId, t);
    const active = state.chip === chipId;

    const btn = el(
      "button",
      {
        type: "button",
        role: "radio",
        className: "chip-card",
        "aria-checked": active ? "true" : "false",
        "data-chip": chipId,
        onClick: () => selectChip(chipId),
      },
      el(
        "div",
        { className: "chip-top" },
        el("span", {
          className: "chip-index",
          text: String(index + 1).padStart(2, "0"),
        }),
        el("span", {
          className: `badge badge--${badge.tone}`,
          text: badge.text,
        }),
      ),
      el("h3", { className: "chip-title", text: info.title }),
      el("code", { className: "chip-code", text: info.code }),
      el("p", {
        className: "chip-devices",
        text: RELEASES.chips[chipId]?.record?.[state.lang] ?? "",
      }),
    );

    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        e.preventDefault();
        const nextId =
          CHIP_ORDER[(CHIP_ORDER.indexOf(chipId) + 1) % CHIP_ORDER.length];
        selectChip(nextId);
        grid.querySelector(`[data-chip="${nextId}"]`)?.focus();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        e.preventDefault();
        const prevId =
          CHIP_ORDER[
            (CHIP_ORDER.indexOf(chipId) + CHIP_ORDER.length - 1) %
              CHIP_ORDER.length
          ];
        selectChip(prevId);
        grid.querySelector(`[data-chip="${prevId}"]`)?.focus();
      }
    });

    grid.append(btn);
  });
}

function renderAll() {
  const t = COPY[state.lang];
  const isEn = state.lang === "en";
  const homeHref = isEn ? "./index.html?lang=en" : "./index.html";
  const listenHref = isEn
    ? "./index.html?lang=en&track=0#listen"
    : "./index.html?track=0#listen";

  document.documentElement.lang = isEn ? "en" : "zh-CN";
  document.title = t.pageTitle;
  const metaDesc = document.querySelector('meta[name="description"]');
  if (metaDesc) metaDesc.setAttribute("content", t.metaDescription);

  const brandLink = document.getElementById("brand-link");
  brandLink.setAttribute("href", homeHref);
  brandLink.setAttribute("aria-label", `Bellbird · ${t.navHome}`);

  const listenLink = document.getElementById("nav-listen");
  listenLink.setAttribute("href", listenHref);
  listenLink.querySelector(".nav-label").textContent = t.navListen;

  const langBtn = document.getElementById("lang-toggle");
  langBtn.textContent = t.langSwitch;
  langBtn.setAttribute("aria-label", t.langSwitchAria);
  langBtn.setAttribute("lang", isEn ? "zh-CN" : "en");

  document.getElementById("hero-eyebrow").textContent = t.eyebrow;
  document.getElementById("hero-title").textContent = t.heroTitle;
  document.getElementById("hero-subtitle").textContent = t.heroSubtitle;

  const deepBanner = document.getElementById("deeplink-banner");
  if (state.deepLinked) {
    const chipInfo = getChipInfo(state.chip, t);
    deepBanner.hidden = false;
    deepBanner.replaceChildren(
      document.createTextNode(t.deepLinkPrefix + " "),
      el("strong", { text: `${chipInfo.title} (${chipInfo.code})` }),
      document.createTextNode(" " + t.deepLinkSuffix),
    );
  } else {
    deepBanner.hidden = true;
  }

  document.getElementById("step1-title").textContent = t.step1Title;
  document.getElementById("step1-sub").textContent = t.step1Sub;
  document.getElementById("step2-title").textContent = t.step2Title;
  document.getElementById("step2-sub").textContent = t.step2Sub;

  document.getElementById("faq-title").textContent = t.faqTitle;
  document.getElementById("faq-sub").textContent = t.faqSub;

  const footerBack = document.getElementById("footer-back");
  footerBack.setAttribute("href", homeHref);
  footerBack.textContent = t.footerBack;

  const footerReleases = document.getElementById("footer-releases");

  footerReleases.textContent = t.footerReleases;

  const footerSupport = document.getElementById("footer-support");
  footerSupport.setAttribute(
    "href",
    isEn
      ? "https://github.com/keanji-x/bellbird/blob/main/README.md#device-support-and-installation"
      : "https://github.com/keanji-x/bellbird/blob/main/README.zh-CN.md#设备支持与安装",
  );
  footerSupport.textContent = t.footerSupport;

  document.getElementById("footer-license").textContent = t.footerLicense;

  renderChipSelector(t);
  renderPackages(t);
  renderGuideSteps(t);
  renderFaq(t);
}

function selectChip(chipId) {
  if (!CHIP_ORDER.includes(chipId)) return;
  state.chip = chipId;
  state.deepLinked = false;
  syncUrl();
  renderAll();
}

document.getElementById("lang-toggle").addEventListener("click", () => {
  state.lang = state.lang === "en" ? "zh" : "en";
  syncUrl();
  renderAll();
});

renderAll();
