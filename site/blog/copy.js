(function () {
  function setStatus(block, btn, message, state) {
    var status = block.querySelector(".copy-status");
    if (status) {
      status.textContent = message;
      status.dataset.state = state;
    }
    if (state === "ok") {
      btn.textContent = "Copied";
      btn.dataset.copied = "true";
    } else if (state === "error") {
      btn.textContent = "Failed";
      btn.dataset.copied = "false";
    }
    clearTimeout(btn._resetTimer);
    btn._resetTimer = setTimeout(function () {
      btn.textContent = "Copy";
      delete btn.dataset.copied;
      if (status) {
        status.textContent = "";
        delete status.dataset.state;
      }
    }, 2400);
  }

  function fallbackCopy(text) {
    var textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.top = "-9999px";
    textarea.style.left = "-9999px";
    document.body.appendChild(textarea);
    textarea.select();
    var ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(textarea);
    return ok;
  }

  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      return navigator.clipboard.writeText(text).then(
        function () {
          return true;
        },
        function () {
          return fallbackCopy(text);
        }
      );
    }
    return Promise.resolve(fallbackCopy(text));
  }

  var buttons = document.querySelectorAll(".code-block .copy-code");
  for (var i = 0; i < buttons.length; i++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        var block = btn.closest(".code-block");
        var code = block && block.querySelector("pre code");
        if (!code) {
          setStatus(block || document, btn, "Copy failed", "error");
          return;
        }
        var text = code.textContent;
        copyText(text).then(function (ok) {
          if (ok) {
            setStatus(block, btn, "Copied to clipboard", "ok");
          } else {
            setStatus(block, btn, "Copy failed — select manually", "error");
          }
        });
      });
    })(buttons[i]);
  }
})();
