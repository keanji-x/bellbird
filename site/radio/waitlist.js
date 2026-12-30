import { submitEmail } from "./signup.js";
export function setupWaitlist(isEnglish) {
  const $ = (s) => document.querySelector(s);
  const join = $("#join"),
    mail = $("#mail");
  let platform = "ios";
  function platforms() {
    for (const id of ["ios", "mac", "android"]) {
      const name = { ios: "iOS", mac: "Mac", android: "Android" }[id];
      const title =
        id === "android"
          ? isEnglish()
            ? "Download for Android"
            : "下载 Android 版"
          : isEnglish()
            ? "Join the " + name + " waitlist"
            : "预约 " + name + " 版";
      $("#" + id).dataset.name = name;
      $("#" + id).title = title;
      $("#" + id).setAttribute("aria-label", title);
    }
    $("#systems").setAttribute(
      "aria-label",
      isEnglish() ? "Downloads and waitlists" : "下载与预约",
    );
    $("#dismiss").setAttribute("aria-label", isEnglish() ? "Close" : "关闭");
  }
  function openJoin(id) {
    if (join.open) return;
    platform = id;
    const name = id === "ios" ? "iOS" : "Mac";
    mail.reset();
    mail.hidden = false;
    mail.querySelector("button").disabled = false;
    $("#platformName").textContent = "bellbird for " + name;
    $("#desc").textContent = isEnglish()
      ? "Leave your email for updates on the " + name + " release."
      : "留下邮箱，" + name + " 版开放时通知你。";
    mail.email.placeholder = isEnglish() ? "Email address" : "电子邮箱";
    mail.email.setAttribute("aria-label", mail.email.placeholder);
    mail.querySelector("button").textContent = isEnglish()
      ? "Join waitlist"
      : "加入预约";
    $("#notice").textContent = isEnglish()
      ? "Only for release updates."
      : "仅用于版本开放通知。";
    join.showModal();
  }
  $("#ios").onclick = () => openJoin("ios");
  $("#mac").onclick = () => openJoin("mac");
  $("#dismiss").onclick = () => join.close();

  let request = 0;
  join.onclose = () => {
    request++;
    if (location.hash.endsWith("-waitlist"))
      history.replaceState(null, "", location.pathname + location.search);
  };
  mail.onsubmit = async (e) => {
    e.preventDefault();
    if (mail.company.value) return;
    const n = ++request,
      submit = mail.querySelector("button");
    submit.disabled = true;
    $("#notice").textContent = isEnglish() ? "Joining…" : "提交中…";
    try {
      const result = await submitEmail(
        mail.email.value.trim(),
        "bellbird-radio-" + platform + "-" + (isEnglish() ? "en" : "zh"),
        platform + "-waitlist",
      );
      if (!result.ok) throw Error();
      if (n !== request) return;
      mail.hidden = true;
      $("#notice").textContent = isEnglish()
        ? "You’re on the list."
        : "已加入预约。";
    } catch {
      if (n === request) {
        submit.disabled = false;
        $("#notice").textContent = isEnglish()
          ? "Please try again later."
          : "提交失败，请稍后重试。";
      }
    }
  };
  platforms();
  $("#lang").addEventListener("click", platforms);
  function openLinkedDialog() {
    if (["#ios-waitlist", "#mac-waitlist"].includes(location.hash))
      openJoin(location.hash.slice(1, 4));
  }
  window.addEventListener("hashchange", openLinkedDialog);
  openLinkedDialog();
}
