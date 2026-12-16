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

const { assets, chips, phones } = RELEASES;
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
    "Download Bellbird Core and the model pack for your phone or chipset.";
  get("install-title").textContent = "Install both APKs";
  get("listen-title").textContent = "Start listening";
  get("none").textContent =
    "No match. Check the full model name or choose by chipset.";
  get("upgrade").querySelector("summary").textContent = "Before upgrading";
  get("warning").textContent =
    "Use both packages below. You may not be able to downgrade in place. ";
  get("notes").textContent = "Release notes ↗";
  const labels = document.querySelectorAll(".row b");
  labels[0].textContent = "Core first";
  labels[1].textContent = "Then the model pack";
  document.querySelector(".tip").textContent =
    "The pack has no launcher icon. Open Bellbird after installation.";
  const steps = document.querySelectorAll(".steps");
  steps[0].textContent =
    "Open Bellbird and set it as your preferred Android text-to-speech engine.";
  steps[1].textContent = "Open a book in your reader and choose system TTS.";
}

if (RELEASES.unverified) {
  get("warning").prepend(tr("当前版本尚待真机验证。", "This build awaits device testing. "));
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
  return (
    info &&
    !info.unsupported &&
    assets[info.core]?.downloadUrl &&
    assets[info.model]?.downloadUrl
  );
}
const archRows = Object.keys(chips)
  .filter(available)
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
      const label =
        brandName(brand) +
        " " +
        (en ? model.replace(" 系列", " series") : model);
      const names = [brand, ...(group.aliases || [])].flatMap((prefix) =>
        [model, ...variants].map((value) => prefix + " " + value),
      );
      const identifiers = [label, ...names, ...aliases].map(norm);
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
  const file = available(id) ? assets[info.model] : null;
  get("phone").hidden = !row?.brand;
  if (row?.brand) brandIcon(get("phone"), row.brand);
  get("silicon").toggleAttribute("hidden", !row || !!row.brand);
  get("glass").toggleAttribute("hidden", !!row);
  get("reset").hidden = !chip.value;
  get("brands").hidden = byChip || !!chip.value;
  get("matched").hidden = !file;
  get("match").hidden = !file;
  get("waiting").hidden = !!file;
  get("waiting").textContent = byChip
    ? tr("选择芯片后即可下载。", "Choose a chipset to see the downloads.")
    : tr("选择型号后即可下载。", "Choose your phone to see the downloads.");
  get("upgrade").open = false;
  get("variants").hidden = !row?.models?.length;
  get("variants").textContent = row?.models?.length
    ? tr("适用机型：", "Models · ") +
      row.models.join(en ? ", " : "、") +
      (row.note
        ? "（" + (en ? row.note.replace("不含", "except") : row.note) + "）"
        : "")
    : "";
  get("chipName").textContent = file
    ? byChip
      ? tr("已匹配芯片", "Chipset selected")
      : chipLabel(id)
    : "";

  get("none").hidden = true;
  if (file) {
    setLink("core", assets[info.core]);
    setLink("pack", file);
    get("notes").href = file.releaseUrl;
    get("modelName").textContent = row.label;
  } else {
    get("core").removeAttribute("href");
    get("pack").removeAttribute("href");
    get("notes").removeAttribute("href");
    get("modelName").textContent = "";
  }
  if (!syncUrl) return;
  const url = new URL(location.href);
  url.searchParams.delete("phone");
  url.searchParams.delete("chip");
  if (file || info?.unsupported)
    url.searchParams.set(byChip ? "chip" : "phone", byChip ? id : row.name);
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
  get("none").hidden = !!options.length;
  if (!options.length) return;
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
      sub.textContent = chipLabel(r.arch);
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
  const arch = CHIP_ALIASES.get(params.get("chip").trim().toLowerCase());
  const row = archRows.find((r) => r.arch === arch);
  if (row) choose(row);
  else if (chips[arch]?.unsupported) {
    choose({ arch, label: chipLabel(arch, true) });
    get("waiting").textContent = tr(
      "不支持此芯片。请勿安装其他芯片的模型包。",
      "This chipset is unsupported. Do not install a model pack for another chipset.",
    );
  } else {
    update(null, false);
    get("none").hidden = false;
  }
} else {
  const initial = norm(params.get("phone") || "");
  const matches = series.filter((row) => row.identifiers.includes(initial));
  if (matches.length === 1) choose(matches[0]);
  else {
    update(null, false);
    get("none").hidden = !initial;
  }
}
