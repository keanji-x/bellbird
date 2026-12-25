(() => {
  const LOOPS_ENDPOINT =
    "https://app.loops.so/api/newsletter-form/cmy35i7h115150kuvhbsowv72";

  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

  function isEnglish() {
    if (document.documentElement.lang.toLowerCase().startsWith("en")) return true;
    const param = (new URLSearchParams(location.search).get("lang") || "").toLowerCase();
    return param === "en";
  }

  function isAppleMobile() {
    const ua = navigator.userAgent || "";
    if (/iPhone|iPad|iPod/i.test(ua)) return true;
    // iPadOS 13+ reports Macintosh with multi-touch support.
    return /Macintosh/i.test(ua) && navigator.maxTouchPoints > 1;
  }

  const en = isEnglish();
  const tr = (zh, english) => (en ? english : zh);

  const COPY = {
    trigger: tr("iOS 版预约", "iOS Waitlist"),
    dialogTitle: "Bellbird for iOS",
    dialogSub: tr("TestFlight 预约", "TestFlight & early access"),
    dialogDesc: tr(
      "iPhone / Apple Silicon 版本即将开放 TestFlight，留下邮箱第一时间获取体验资格。",
      "Bellbird for iPhone & Apple Silicon is coming next. Leave your email for TestFlight & early-bird access.",
    ),
    dialogSubmit: tr("加入预约", "Join Waitlist"),
    dialogDone: tr("已加入预约 ✓", "You're on the list ✓"),
    downloadTitle: tr(
      "正在用 iPhone？加入 iOS 版预约",
      "Using an iPhone? Join the iOS waitlist",
    ),
    downloadDesc: tr(
      "Bellbird iOS 版即将开放 TestFlight，留下邮箱第一时间通知你。",
      "Bellbird for iOS (iPhone / Apple Silicon) is coming next — get TestFlight & early-bird access.",
    ),
    inlineSubmit: tr("通知我 →", "Notify me →"),
    inlineDone: tr("已预约 ✓", "Joined ✓"),
    submitting: tr("提交中…", "Joining…"),
    placeholder: tr("输入邮箱地址", "you@example.com"),
    emailAria: tr("电子邮箱", "Email address"),
    note: tr(
      "仅用于 iOS TestFlight 与上架通知，绝无其他邮件。",
      "Only for iOS TestFlight & launch notice. Zero spam.",
    ),
    invalid: tr("请输入有效的邮箱地址。", "Please enter a valid email address."),
    success: tr(
      "✓ 已加入预约，开放 TestFlight 时第一时间通知你。",
      "✓ You're on the list — we'll email you when TestFlight opens.",
    ),
    rateLimited: tr(
      "提交过于频繁，请稍候一分钟后再试。",
      "Too many requests. Please try again in a minute.",
    ),
    failed: tr(
      "提交失败，请检查网络后重试。",
      "Something went wrong. Please check your connection and try again.",
    ),
  };

  async function submitEmail(email, source) {
    const body = new URLSearchParams({
      email,
      userGroup: "ios-waitlist",
      source,
    });
    const res = await fetch(LOOPS_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });
    if (res.status === 429) return { ok: false, reason: "rate_limited" };
    if (!res.ok) return { ok: false, reason: "error" };
    try {
      const data = await res.json();
      if (data && data.success === false) return { ok: false, reason: "error" };
    } catch {
      // Non-JSON 2xx response is still considered accepted.
    }
    return { ok: true };
  }

  function initForm(root, isDialog) {
    const form = root.querySelector("form.waitlist-form");
    if (!form) return;

    const dialogTitle = root.querySelector("[data-waitlist-dialog-title]");
    const dialogSub = root.querySelector("[data-waitlist-dialog-sub]");
    const title = root.querySelector("[data-waitlist-title]");
    const desc = root.querySelector("[data-waitlist-desc]");
    const note = root.querySelector("[data-waitlist-note]");
    const input = form.querySelector('input[type="email"]');
    const honeypot = form.querySelector('input[name="company"]');
    const button = form.querySelector('button[type="submit"]');

    const submitText = isDialog ? COPY.dialogSubmit : COPY.inlineSubmit;
    const doneText = isDialog ? COPY.dialogDone : COPY.inlineDone;

    if (dialogTitle) dialogTitle.textContent = COPY.dialogTitle;
    if (dialogSub) dialogSub.textContent = COPY.dialogSub;
    if (title) title.textContent = COPY.downloadTitle;
    if (desc) desc.textContent = isDialog ? COPY.dialogDesc : COPY.downloadDesc;
    if (note) note.textContent = COPY.note;
    if (input) {
      input.placeholder = COPY.placeholder;
      input.setAttribute("aria-label", COPY.emailAria);
    }
    if (button) button.textContent = submitText;

    const source = `bellbird-${form.dataset.waitlistSource || "site"}-${en ? "en" : "zh"}`;
    let submitting = false;
    let submitted = false;

    const setStatus = (text, state) => {
      if (!note) return;
      note.textContent = text;
      note.dataset.state = state || "";
    };

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (submitting || submitted || !input || !button) return;

      // Honeypot check: silently pretend success for automated bots.
      if (honeypot && honeypot.value.trim()) {
        submitted = true;
        form.classList.add("is-done");
        button.textContent = doneText;
        button.disabled = true;
        input.disabled = true;
        setStatus(COPY.success, "ok");
        return;
      }

      const email = input.value.trim();
      if (!EMAIL_RE.test(email)) {
        setStatus(COPY.invalid, "error");
        input.focus();
        return;
      }

      submitting = true;
      button.disabled = true;
      button.textContent = COPY.submitting;
      setStatus(COPY.note, "");

      try {
        const result = await submitEmail(email, source);
        if (result.ok) {
          submitted = true;
          form.classList.add("is-done");
          input.disabled = true;
          button.textContent = doneText;
          setStatus(COPY.success, "ok");
        } else if (result.reason === "rate_limited") {
          button.disabled = false;
          button.textContent = submitText;
          setStatus(COPY.rateLimited, "error");
        } else {
          button.disabled = false;
          button.textContent = submitText;
          setStatus(COPY.failed, "error");
        }
      } catch {
        button.disabled = false;
        button.textContent = submitText;
        setStatus(COPY.failed, "error");
      } finally {
        submitting = false;
      }
    });
  }

  const root = document.getElementById("ios-waitlist");
  if (!root) return;

  const isDialog = root.tagName === "DIALOG";
  initForm(root, isDialog);

  if (isDialog) {
    const trigger = document.getElementById("ios-trigger");
    if (trigger) {
      const labelSpan = trigger.querySelector("span");
      if (labelSpan) labelSpan.textContent = COPY.trigger;
    }

    const openDialog = () => {
      if (root.open) return;
      document.querySelectorAll("dialog[open]").forEach((d) => d.close());
      root.showModal();
      const input = root.querySelector('input[type="email"]');
      if (input && !input.disabled) {
        requestAnimationFrame(() => input.focus({ preventScroll: true }));
      }
    };

    if (trigger) trigger.addEventListener("click", openDialog);

    // Close when clicking the blurred backdrop.
    root.addEventListener("click", (e) => {
      if (e.target === root) root.close();
    });

    // Clear #ios-waitlist hash on close so refreshing doesn't re-open unexpectedly.
    root.addEventListener("close", () => {
      if (location.hash === "#ios-waitlist") {
        history.replaceState(null, "", location.pathname + location.search);
      }
    });

    window.addEventListener("hashchange", () => {
      if (location.hash === "#ios-waitlist") openDialog();
    });
    if (location.hash === "#ios-waitlist") {
      requestAnimationFrame(openDialog);
    }
    return;
  }

  // On download.html, promote the iOS waitlist banner to the top for iPhone/iPad visitors.
  if (document.body.classList.contains("download-page") && isAppleMobile()) {
    const main = document.querySelector(".dl-main");
    const firstSection = main?.querySelector("section");
    if (main && firstSection) {
      root.classList.add("is-ios-visitor");
      main.insertBefore(root, firstSection);
    }
  }

  function focusFromHash() {
    if (location.hash !== "#ios-waitlist") return;
    const input = root.querySelector('input[type="email"]');
    root.classList.add("is-highlighted");
    root.scrollIntoView({ behavior: "smooth", block: "center" });
    if (input && !input.disabled) {
      setTimeout(() => input.focus({ preventScroll: true }), 180);
    }
    setTimeout(() => root.classList.remove("is-highlighted"), 1800);
  }

  window.addEventListener("hashchange", focusFromHash);
  if (location.hash === "#ios-waitlist") {
    requestAnimationFrame(focusFromHash);
  }
})();
