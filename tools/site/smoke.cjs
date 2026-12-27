// Run against a local static server. Never send real waitlist requests.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const base = new URL(process.argv[2] || "http://127.0.0.1:8000/");
const url = (x) => new URL(x, base).href;
const latest = "https://github.com/keanji-x/bellbird/releases/latest";
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const errors = [],
      groups = [];
    for (const mobile of [true, false]) {
      const page = await browser.newPage({
        viewport: mobile
          ? { width: 390, height: 844 }
          : { width: 1360, height: 844 },
        hasTouch: mobile,
      });
      page.setDefaultTimeout(10000);
      page.on("pageerror", (err) => errors.push(err.message));
      page.on("response", (r) => {
        if (r.status() >= 400) errors.push(r.status() + " " + r.url());
      });
      await page.route("https://app.loops.so/**", (route) => {
        const data = new URLSearchParams(route.request().postData());
        groups.push(data.get("userGroup"));
        return route.fulfill({
          json: { success: true },
          headers: { "Access-Control-Allow-Origin": "*" },
        });
      });
      const click = (sel) => (mobile ? page.tap(sel) : page.click(sel));
      const initialRequests = [];
      page.on("request", (req) => initialRequests.push(req.url()));
      await page.goto(url("?lang=zh"));
      await page.waitForSelector("#dial");
      assert.deepEqual(
        initialRequests.filter((u) => /\.mp3|\.glb|three\.min\.js/.test(u)),
        [],
      );
      assert.equal(
        await page.evaluate(() => document.querySelector("audio").preload),
        "none",
      );
      for (const sel of ["#android", "#download"])
        assert.equal(await page.getAttribute(sel, "href"), latest);
      assert.equal(
        await page.getAttribute("#github", "href"),
        "https://github.com/keanji-x/bellbird",
      );
      // Dial center is horizontally midway between the two curved labels.
      const dial = await page.evaluate(() => {
        const centers = ["#tts", "#music"].map((s) =>
          document.querySelector(s).getBoundingClientRect(),
        );
        return {
          x: centers.reduce((sum, r) => sum + r.x + r.width / 2, 0) / 2,
          y:
            document.querySelector("#key").getBoundingClientRect().y +
            document.querySelector("#key").getBoundingClientRect().height / 2,
        };
      });
      for (const expected of ["tts", "music"]) {
        if (mobile) await page.touchscreen.tap(dial.x, dial.y);
        else await page.mouse.click(dial.x, dial.y);
        assert.equal(
          await page.getAttribute("#" + expected, "aria-pressed"),
          "true",
        );
      }
      await page.focus("#dial");
      await page.keyboard.press("Enter");
      assert.equal(await page.getAttribute("#tts", "aria-pressed"), "true");
      await page.mouse.move(dial.x, dial.y);
      await page.mouse.down();
      await page.mouse.move(dial.x - 52, dial.y, { steps: 5 });
      await page.mouse.up();
      assert.equal(await page.getAttribute("#music", "aria-pressed"), "true");
      await click("#key");
      const playing = (file) =>
        page.waitForFunction((file) => {
          const a = document.querySelector("audio");
          return (
            a.currentSrc.endsWith(file) && !a.paused && a.currentTime > 0.05
          );
        }, file);
      await playing("last-train-zh.mp3");
      await click("#tts");
      await playing("autumn_letter.mp3");
      await click("#lang");
      await playing("en-harbor.mp3");
      await click("#music");
      await playing("last-train-en.mp3");
      await page.evaluate(
        () => (document.querySelector("audio").currentTime = 14),
      );
      await page.waitForFunction(() =>
        document
          .querySelector("#cues div:nth-child(2)")
          .innerText.includes("midnight"),
      );
      await click("#key");
      await click("#home");
      await page.waitForTimeout(550);
      for (const platform of ["mac", "ios"]) {
        await click("#" + platform);
        await page.fill("#mail input[type=email]", "preview@example.com");
        await click("#mail button");
        await page.waitForSelector("#mail", { state: "hidden" });
        await click("#dismiss");
      }
      await page.goto(url("en.html#ios-waitlist"));
      await page.waitForSelector("#join[open]");
      assert.equal(await page.getAttribute("html", "lang"), "en");
      if (!mobile) {
        for (const [lang, files] of Object.entries({
          zh: ["autumn_letter", "rainy_alley", "cloud_sword"],
          en: ["en-harbor", "en-autumn", "en-midnight"],
        })) {
          for (const [track, file] of files.entries()) {
            await page.goto(
              url("?lang=" + lang + "&track=" + track + "#listen"),
            );
            await page.waitForURL("**/listen.html*");
            await page.waitForFunction(
              (file) =>
                document.querySelector("audio")?.src.endsWith(file + ".mp3"),
              file,
            );
          }
        }
        await page.goto(url("download.html?lang=en&chip=mt6991"));
        assert.equal(await page.getAttribute("#core", "href"), latest);
        assert.match(await page.innerText("#guidance"), /LiteRT/);
        assert.match(
          await page.getAttribute("#detect-link", "href"),
          /Bellbird-Detect.apk$/,
        );
      }
      await page.addInitScript(
        () => (HTMLCanvasElement.prototype.getContext = () => null),
      );
      await page.goto(url("?lang=zh"));
      await click("#key");
      await playing("last-train-zh.mp3");
      await page.close();
    }
    assert.deepEqual(groups, [
      "mac-waitlist",
      "ios-waitlist",
      "mac-waitlist",
      "ios-waitlist",
    ]);
    assert.deepEqual(errors, []);
    console.log("Pages smoke tests passed");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
