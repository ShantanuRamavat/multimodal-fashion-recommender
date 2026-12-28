"""Record and edit the demo video from the running system. Numbers come from results/, and the shoppers are made up.

Needs ffmpeg, Microsoft Edge, `pip install playwright pillow`, and the stack from docker-compose.yml with the demo bundle.

Usage: python docs/video/make.py cards | live | load | join
"""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data" / "video"
FPS, FADE = 30, 0.4
CARDS = {"title": 4.5, "how": 8.5, "helped": 9.0, "llm": 7.5, "review": 7.5, "end": 5.5}
ORDER = ["title", "live", "how", "load", "helped", "llm", "review", "end"]


def result(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def numbers() -> dict:
    base, full, r = result("ranking_baseline_test"), result("ranking_full_test"), result("reranker_comparison")["versions"]
    new = {k: result(f"retrieval_{k}_test")["metrics"]["new_item_recall500"]["mean"] * 100 for k in ("full", "no_image")}
    m = {"base": base["metrics"]["map12"]["mean"], "full": full["metrics"]["map12"]["mean"]}
    return {"map12": [["Best sellers", base["popular"]["map12"]["mean"]], ["Buy it again", base["repurchase"]["map12"]["mean"]],
                      ["LightGBM baseline", m["base"]], ["This system", m["full"]]],
            "customers": full["metrics"]["map12"]["n"], "lift": f"{(m['full'] / m['base'] - 1) * 100:.1f}",
            "img": f"{new['full']:.1f}", "noimg": f"{new['no_image']:.1f}", "llm_s": f"{r['lora_hidden']['latency_ms']['p95'] / 1e3:.1f}",
            "llm_map": f"{r['lora_hidden']['map12']['mean']:.4f}", "none_map": f"{r['none']['map12']['mean']:.4f}",
            "llm_n": r["none"]["customers"], "review": result("attribute_review")["overall"]}


class Clip:
    """Sends screenshots straight to ffmpeg, one per video frame."""

    def __init__(self, name: str):
        OUT.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-vf", "scale=1920:1080",
                                   str(OUT / f"{name}.mp4")], stdin=subprocess.PIPE)

    async def frame(self, page, repeat: int = 1) -> None:
        jpg = await page.screenshot(type="jpeg", quality=95)
        for _ in range(repeat):
            self.p.stdin.write(jpg)
        self.n += repeat

    def close(self) -> None:
        self.p.stdin.close()
        assert self.p.wait() == 0
        print(f"{self.n / FPS:.1f} s", flush=True)


async def card(browser, name: str) -> None:
    page = await browser.new_page(viewport={"width": 1920, "height": 1080})
    await page.goto((HERE / "cards.html").as_uri())
    await page.evaluate("d => setup(d)", numbers())
    clip, moving = Clip(name), 4.6
    for i in range(int(CARDS[name] * FPS)):
        if i / FPS > moving:  # everything has settled: hold the last picture
            await clip.frame(page, int(CARDS[name] * FPS) - i)
            break
        await page.evaluate("([n, t]) => draw(n, t)", [name, i / FPS])
        await clip.frame(page)
    clip.close()
    await page.close()


# A caption and a pointer drawn over the real page
OVERLAY = """() => {
  if (document.querySelector("#cap")) return;
  const s = document.createElement("style");
  s.textContent = `#strip{position:fixed;left:0;right:0;bottom:0;height:76px;background:#141518;color:#fff;font:600 23px/76px "Segoe UI",sans-serif;z-index:99999;text-align:center;white-space:nowrap}
  body{padding-bottom:76px}
  #ptr{position:fixed;z-index:99998;left:0;top:0;width:30px;height:30px;pointer-events:none;filter:drop-shadow(0 2px 3px #0006)}
  #rip{position:fixed;z-index:99997;border-radius:50%;border:3px solid #3b6fd4;transform:translate(-50%,-50%);opacity:0;pointer-events:none}`;
  document.head.append(s);
  document.body.insertAdjacentHTML("beforeend", `<div id="strip"><span id="cap"></span></div><div id="rip"></div><svg id="ptr" viewBox="0 0 24 24" style="display:none"><path d="M4 2l15 11-7 1 4 7-3 1.500-4-7-5 5z" fill="#111" stroke="#fff" stroke-width="1.500"/></svg>`);
}"""


class Live:
    def __init__(self, page, clip):
        self.page, self.clip, self.at = page, clip, (900, 560)

    async def hold(self, seconds: float) -> None:
        await self.clip.frame(self.page, int(seconds * FPS))

    async def caption(self, text: str) -> None:
        await self.page.evaluate("t => { cap.style.opacity = 0; cap.textContent = t }", text)
        for i in range(1, 8):
            await self.page.evaluate("o => { cap.style.opacity = o }", i / 7)
            await self.clip.frame(self.page)

    async def click(self, selector: str) -> None:
        b = await self.page.locator(selector).bounding_box()
        x, y = b["x"] + b["width"] * 0.6, b["y"] + b["height"] * 0.6
        for i in range(1, 22):
            k = 1 - (1 - i / 21) ** 3
            await self.page.evaluate("([x, y]) => { ptr.style.display = 'block'; ptr.style.transform = `translate(${x}px,${y}px)` }",
                                     [self.at[0] + (x - self.at[0]) * k, self.at[1] + (y - self.at[1]) * k])
            await self.clip.frame(self.page)
        self.at = (x, y)
        await self.page.locator(selector).click()
        for i in range(10):
            await self.page.evaluate("([x, y, k]) => { rip.style.cssText = `left:${x}px;top:${y}px;width:${k * 70}px;height:${k * 70}px;opacity:${1 - k}` }", [x, y, i / 9])
            await self.clip.frame(self.page)

    async def scroll(self, to: float, seconds: float = 0.9) -> None:
        start, n = await self.page.evaluate("scrollY"), int(seconds * FPS)
        for i in range(1, n + 1):
            k = i / n
            await self.page.evaluate("y => scrollTo(0, y)", start + (to - start) * k * k * (3 - 2 * k))
            await self.clip.frame(self.page)


async def live(browser, shoppers: list[int]) -> None:
    page = await browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5, color_scheme="light")
    await page.goto("http://127.0.0.1:8000/")
    await page.wait_for_selector("#picks li")
    # The first answer after a start is not typical, so a few are asked for before recording
    for _ in range(20):
        await page.request.get("http://127.0.0.1:8000/recommend/1")
    await page.evaluate("cols.hidden = true")
    await page.evaluate(OVERLAY)
    clip = Clip("live")
    v = Live(page, clip)
    say = ["This is the live service. The shopper is made up, the models are real.", "Someone else, with a different wardrobe.", "And a third shopper."]
    for n, s in enumerate(shoppers):
        await page.fill("#c", str(s))
        await v.caption(say[n])
        await v.hold(1.8 if n == 0 else 0.3)
        await v.click("button.main")
        await page.wait_for_function(f"document.querySelector('#about').textContent.startsWith('Shopper {s}:')")
        await v.hold(0.6)
        await v.scroll(await page.evaluate("cols.getBoundingClientRect().top + scrollY - 14"))
        if n == 0:
            await v.hold(0.8)
            await v.caption("Left: what they bought. Right: the 12 picks.")
            await v.hold(3.2)
            await v.caption("Some picks repeat a purchase or a design in a new colour. Others are new to them.")
            await v.hold(3.6)
        else:
            await v.hold(3.0)
        if n == len(shoppers) - 1:
            await v.scroll(await page.evaluate("document.documentElement.scrollHeight"))
            await v.caption("The whole catalogue is searched and ranked in milliseconds, on a laptop CPU.")
            await v.hold(4.0)
        else:
            await v.scroll(0, 0.6)
    clip.close()


async def load(browser) -> None:
    page = await browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
    await page.goto("http://127.0.0.1:13000/d/mfr/fashion-recommender?kiosk&theme=light&refresh=5s&from=now-3m&to=now")
    await page.wait_for_timeout(4000)
    await page.evaluate(OVERLAY)
    best = result("load_test")["best_within_target"]
    clip = Clip("load")
    v = Live(page, clip)
    test = await asyncio.create_subprocess_exec(sys.executable, str(HERE / "traffic.py"))
    await v.caption("Live monitoring in Grafana while 4 requests run at a time (sped up)")
    t0 = time.time()
    while time.time() - t0 < 50:  # about 50 seconds of real time in 6 seconds of video
        t1 = time.time()
        await clip.frame(page)
        await asyncio.sleep(max(0, 50 / (6 * FPS) - (time.time() - t1)))
    await v.caption(f"In the full load test: {best['requests_per_s']:.0f} requests per second, 95% within {best['p95_ms']:.0f} ms (target: 20 and 100 ms)")
    await v.hold(4.2)
    await test.wait()
    clip.close()


def join() -> None:
    def seconds(name: str) -> float:
        err = subprocess.run(["ffmpeg", "-i", str(OUT / f"{name}.mp4"), "-f", "null", "-"], capture_output=True, text=True).stderr
        h, m, s = err.split("time=")[-1].split()[0].split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    args, graph, last, at = [], [], "0:v", 0.0
    for i, name in enumerate(ORDER):
        args += ["-i", str(OUT / f"{name}.mp4")]
        if i:
            graph.append(f"[{last}][{i}:v]xfade=transition=fade:duration={FADE}:offset={at - FADE:.3f}[v{i}]")
            last, at = f"v{i}", at - FADE
        at += seconds(name)
    graph.append(f"[{last}]fade=in:0:12,fade=out:st={at - 0.6:.3f}:d=0.6,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, "-filter_complex", ";".join(graph), "-map", "[v]", "-c:v", "libx264", "-crf", "21",
                    "-preset", "medium", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(ROOT / "docs" / "demo.mp4")], check=True)
    print(f"docs/demo.mp4: {at:.0f} s, {(ROOT / 'docs' / 'demo.mp4').stat().st_size / 1e6:.1f} MB")


async def main(what: str, args: list[str]) -> None:
    if what == "join":
        return join()
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge")
        if what == "cards":
            await asyncio.gather(*(card(browser, n) for n in args or CARDS))
        elif what == "live":
            await live(browser, [int(x) for x in args])
        else:
            await load(browser)
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2:]))
