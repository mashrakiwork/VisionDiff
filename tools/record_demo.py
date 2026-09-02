"""Record the walkthroughs the README shows.

Drives a headless Chrome over the DevTools Protocol, screenshots it while a
scripted tour uses the real app, and encodes the frames as short H.264 MP4 clips
- one per act.

MP4 rather than GIF: sharper at 1080p and a fraction of the size. The clips are
uploaded to GitHub and embedded by URL, not committed, so the repo never carries
their weight. (Pass `--format gif` for the old GIFs, or `both`.)

Acts rather than one film, because the whole tour is minutes long: split up, each
piece lands beside the README section it illustrates and is small enough that
someone reading on a phone actually sees it. They are filmed in one continuous
session, so state carries from one act to the next - the model downloaded in
`models` is the one `run` measures, and the run `run` produces is the baseline
`compare` reuses.

**Nothing here is staged.** The tour clicks the shipping UI against the real
backend, LM Studio and GPU: the download is a real download, the run is real
inference over the real dataset, and the numbers in `compare` are whatever the
two models actually scored. What the tour does do is *cut* - a 3 GB download and
two 120-sample runs are far longer than anyone will watch, so the long middles
are either skipped outright or time-lapsed, and every cut is captioned on screen
with how long was taken out. A cut is honest; a fake progress bar would not be.

Why the DevTools Protocol and not Playwright or Selenium: neither is installed,
both want a browser engine downloaded on top of themselves, and this needs
exactly five things from the protocol - navigate, evaluate, set the viewport,
take a picture, print a PDF. `websockets` and Pillow are already in the backend
virtualenv and Chrome is already on the machine.

Why a script and not a screen recorder: a hand-recorded clip is stale the moment
the interface changes, and re-recording one by hand is enough work that nobody
does it. This is a build step. Change the app, run it again, re-upload the clip.

Usage, with the app already running (`start.bat`) and LM Studio up:

    backend\\.venv\\Scripts\\python.exe tools\\record_demo.py

    --url         where the frontend is          (default http://localhost:5173)
    --api         where the backend is           (default http://127.0.0.1:8000)
    --out-dir     where to write the clips       (default docs/media)
    --format      mp4 | gif | both              (default mp4)
    --only        comma-separated act names      (default all of them)
    --fps         frames captured per second     (default 7)
    --mp4-fps     frame rate of the encoded MP4  (default 30)
    --crf         H.264 quality, lower is better (default 23)
    --width       GIF width in pixels            (default 900)
    --colors      GIF palette size, 32-256       (default 64)
    --baseline    model key for the baseline     (default qwen/qwen3-vl-2b)
    --candidate   model key for the candidate    (default qwen/qwen3-vl-8b)
    --dataset     dataset slug to measure over   (default chart-read-mini)
    --ffmpeg      path to ffmpeg                  (default: found on PATH)
    --keep-frames DIR  also write the raw PNGs, for debugging a bad take

Writes docs/media/demo-models, demo-datasets, demo-run, demo-compare and
demo-report (.mp4 by default), plus docs/media/sample-report.pdf - the same
print path the report's own *Save as PDF* button uses.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

try:
    import websockets
except ImportError:  # pragma: no cover - a clear message beats a traceback
    sys.exit("websockets is missing. Run setup.bat, or pip install websockets.")

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("Pillow is missing. Run setup.bat, or pip install pillow.")

ROOT = Path(__file__).resolve().parent.parent

#: CSS layout size; 1440 wide keeps the comparison table from reflowing.
CAPTURE_SIZE = (1440, 810)

#: Device scale factor; 4/3 makes an exact 1920x1080 frame from the layout above.
CAPTURE_SCALE = 4 / 3

#: Where Chrome usually is. The first one that exists wins; --chrome overrides.
CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)

DEBUG_PORT = 9334


def find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    found = shutil.which("chrome") or shutil.which("chromium") or shutil.which("msedge")
    if found:
        return found
    sys.exit("No Chrome or Edge found. Pass one with --chrome.")


@contextmanager
def chrome(binary: str) -> Iterator[str]:
    """Run a throwaway Chrome and yield its page WebSocket endpoint."""
    profile = mkdtemp(prefix="visiondiff-demo-")
    process = subprocess.Popen(
        [
            binary,
            "--headless=new",
            f"--remote-debugging-port={DEBUG_PORT}",
            f"--user-data-dir={profile}",
            f"--window-size={CAPTURE_SIZE[0]},{CAPTURE_SIZE[1]}",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield wait_for_page_target()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        shutil.rmtree(profile, ignore_errors=True)


def wait_for_page_target(timeout: float = 25.0) -> str:
    """Poll the debugging port until Chrome offers a page to drive."""
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json", timeout=2) as reply:
                targets = json.load(reply)
            for target in targets:
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                    return str(target["webSocketDebuggerUrl"])
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(0.25)
    sys.exit(f"Chrome never opened a debuggable page ({last_error}).")


# --------------------------------------------------------------------------- #
# The camera.
# --------------------------------------------------------------------------- #


class Session:
    """A DevTools connection, plus the handful of verbs the tour needs."""

    def __init__(self, socket: Any, frames_dir: Path) -> None:
        self._socket = socket
        self._next_id = 0
        #: Frames stream to disk (only paths held); a full tour is 1000+ frames.
        self._frames_dir = frames_dir
        self.frames: list[Path] = []
        self.stamps: list[float] = []
        #: Per-frame playback delay in ms, or None to use the real elapsed time.
        #: Set only by `lapse`, which films minutes of GPU work at one frame every
        #: few seconds and plays them back fast.
        self.forced: list[int | None] = []
        #: (act name, index of its first frame), in order.
        self.acts: list[tuple[str, int]] = []

    def mark(self, name: str) -> None:
        """Start a new act here. Everything filmed from now on belongs to it."""
        self.acts.append((name, len(self.frames)))

    async def call(self, method: str, timeout: float = 25.0, **params: object) -> dict[str, Any]:
        """One command, awaited by id.

        Bounded by a timeout because one reply genuinely can go missing: an
        evaluation that navigates the page destroys the execution context it was
        running in, and the pending answer can die with it. Unbounded, that is a
        recorder that hangs forever holding a headless Chrome open.
        """
        self._next_id += 1
        message_id = self._next_id
        await self._socket.send(json.dumps({"id": message_id, "method": method, "params": params}))

        async def wait() -> dict[str, Any]:
            while True:
                message = json.loads(await self._socket.recv())
                if message.get("id") != message_id:
                    continue
                if "error" in message:
                    raise RuntimeError(f"{method} failed: {message['error']}")
                result: dict[str, Any] = message.get("result", {})
                return result

        try:
            return await asyncio.wait_for(wait(), timeout)
        except TimeoutError:
            print(f"  ! {method} did not answer in {timeout:g}s", file=sys.stderr)
            return {}

    async def start(self) -> None:
        await self.call("Page.enable")
        await self.call("Runtime.enable")
        await self.call(
            "Emulation.setDeviceMetricsOverride",
            width=CAPTURE_SIZE[0],
            height=CAPTURE_SIZE[1],
            deviceScaleFactor=CAPTURE_SCALE,
            mobile=False,
        )

    async def goto(self, url: str, settle: float = 1.8) -> None:
        """Navigate and let the page settle.

        A fixed settle rather than the load event: everything interesting here
        arrives from /api after load, so the event fires on a page of skeletons.
        """
        await self.call("Page.navigate", url=url)
        await asyncio.sleep(settle)

    async def js(self, expression: str, timeout: float = 15.0) -> Any:
        """Evaluate in the page. Top-level await works; the value comes back."""
        result = await self.call(
            "Runtime.evaluate",
            timeout=timeout,
            expression=f"(async () => {{ {expression} }})()",
            awaitPromise=True,
            returnByValue=True,
        )
        return result.get("result", {}).get("value")

    async def spawn(self, expression: str) -> None:
        """Start something in the page without waiting for it to finish.

        For anything whose *happening* is the point - a long smooth scroll.
        Awaiting it would run it to completion between two frames, so only the
        finished state would ever reach the GIF.
        """
        await self.call(
            "Runtime.evaluate",
            timeout=10.0,
            expression=f"(async () => {{ {expression} }})()",
            awaitPromise=False,
            returnByValue=False,
        )

    async def shoot(self, delay_ms: int | None = None) -> None:
        data = await self.call("Page.captureScreenshot", format="png")
        if not data:
            return
        # Straight to disk at capture resolution; the encoder reads it back later.
        path = self._frames_dir / f"frame-{len(self.frames):06d}.png"
        path.write_bytes(base64.b64decode(data["data"]))
        self.frames.append(path)
        self.stamps.append(time.monotonic())
        self.forced.append(delay_ms)

    async def hold(self, seconds: float, fps: int) -> None:
        """Film the page in real time for a while, at roughly `fps`.

        Roughly, because a screenshot round trip costs whatever it costs. The
        real timestamps are kept and turned into per-frame delays at the end, so
        a slow capture stretches that frame rather than speeding the GIF up.
        """
        interval = 1.0 / fps
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            started = time.monotonic()
            await self.shoot()
            remaining = interval - (time.monotonic() - started)
            if remaining > 0:
                await asyncio.sleep(remaining)

    async def lapse(
        self,
        check: str,
        *,
        every: float,
        frame_ms: int,
        budget: int,
        timeout: float,
        label: str = "",
    ) -> bool:
        """Time-lapse the page until `check` evaluates truthy in it.

        One frame every `every` seconds, played back at `frame_ms` - so a run
        that takes six minutes becomes a few seconds of GIF in which the tally
        climbs and the log scrolls. The alternative is filming the whole thing at
        7fps and throwing away nine frames in ten, which costs six minutes of
        screenshots to arrive at the same animation.

        How long the run takes is not known in advance and is not stable: it
        depends on the model, the dataset and what else has the GPU. So the
        interval is not fixed either. Whenever the frame count reaches `budget`,
        every second frame is dropped and the interval doubles - which leaves the
        surviving frames evenly spaced, at a coarser step, and costs one halving
        rather than a decision made up front. The clip therefore lands between
        `budget/2` and `budget` frames whether the run took four minutes or forty,
        and only its speed changes with the length of the take.

        Returns whether the condition came true before the timeout.
        """
        first = len(self.frames)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            await self.shoot(delay_ms=frame_ms)
            if await self.js(check):
                return True
            if len(self.frames) - first >= budget:
                self._decimate(first)
                every *= 2
            await asyncio.sleep(every)
        print(f"  ! {label or 'lapse'} still not done after {timeout:g}s", file=sys.stderr)
        return False

    def _decimate(self, first: int) -> None:
        """Halve the frames captured since `first`, keeping every second one."""
        for path in self.frames[first + 1 :: 2]:
            path.unlink(missing_ok=True)
        self.frames[first:] = self.frames[first::2]
        self.stamps[first:] = self.stamps[first::2]
        self.forced[first:] = self.forced[first::2]

    async def wait_offscreen(self, check: str, *, every: float, timeout: float, label: str) -> bool:
        """Wait for something long without filming any of it.

        For the download, which is bandwidth rather than anything to look at.
        Whatever this waits through becomes a cut in the finished GIF, captioned
        with how long it actually took.
        """
        started = time.monotonic()
        deadline = started + timeout
        while time.monotonic() < deadline:
            if await self.js(check):
                elapsed = time.monotonic() - started
                print(f"  · {label}: {elapsed / 60:.1f} min, off camera")
                return True
            await asyncio.sleep(every)
        print(f"  ! {label} did not finish within {timeout / 60:.0f} min", file=sys.stderr)
        return False


# --------------------------------------------------------------------------- #
# The page verbs.
#
# Written against the text a user sees rather than CSS selectors: the labels are
# the product and they change far less often than a soup of utility classes.
# Every one reports whether it found its target, so a take that silently skipped
# half the app says so in the output instead of in the finished GIF.
# --------------------------------------------------------------------------- #

#: A caption strip, for the two things a silent GIF cannot say for itself: which
#: act this is, and that a cut just removed real elapsed time. Drawn in the app's
#: own surface colours so it reads as part of the recording rather than as a
#: browser artefact, and pinned bottom-left where nothing else lives.
CAPTION = """
let bar = document.getElementById('vd-demo-caption');
const text = %s;
if (!text) { if (bar) bar.remove(); return true; }
if (!bar) {
  bar = document.createElement('div');
  bar.id = 'vd-demo-caption';
  bar.style.cssText = [
    'position:fixed', 'left:1.25rem', 'bottom:1.25rem', 'z-index:2147483647',
    'padding:0.5rem 0.85rem', 'border-radius:0.5rem',
    'background:rgba(10,12,16,0.88)', 'border:1px solid rgba(120,140,180,0.35)',
    'color:#e9edf5', 'font:500 0.875rem/1.2 ui-sans-serif,system-ui,sans-serif',
    'letter-spacing:0.01em', 'box-shadow:0 8px 24px rgba(0,0,0,0.45)',
    'pointer-events:none', 'max-width:36rem',
  ].join(';');
  document.body.appendChild(bar);
}
bar.textContent = text;
return true;
"""

#: The sidebar. Matched inside `nav` rather than by text alone, because "Compare"
#: is both a page in the sidebar and the button that starts one.
NAV = """
const el = [...document.querySelectorAll('nav button')]
  .find((b) => b.textContent.trim().startsWith(%s));
if (el) el.click();
return !!el;
"""

#: Clicking by label, scoped to `main`. Scoped because the sidebar shadows half
#: the page's vocabulary: "Runs" contains "Run", and "Compare" is both a nav item
#: and the button that starts a comparison, so an unscoped search for either
#: navigates away instead of pressing the thing that was meant.
#:
#: Ties break towards the shortest label, which is the innermost control when
#: buttons nest - a card is not a click target just because it contains one.
CLICK_BY_TEXT = """
const wanted = %s;
const mode = %s;
const root = document.querySelector('main') || document;
// Case-insensitive, because the label on screen and the text in the DOM are
// not always the same string: the difficulty filters are `capitalize`d in CSS
// and hold "hard" in the markup, so matching what the eye reads means folding
// case rather than transcribing the source.
const hit = (n) => {
  const text = n.textContent.trim().toLowerCase();
  const want = wanted.toLowerCase();
  if (mode === 'exact') return text === want;
  if (mode === 'starts') return text.startsWith(want);
  return text.includes(want);
};
const el = [...root.querySelectorAll('a, button')]
  .filter(hit)
  .sort((a, b) => a.textContent.trim().length - b.textContent.trim().length)[0];
if (el) el.click();
return !!el;
"""

#: A button inside the card for one model. The key is the only thing on a card
#: that is guaranteed unique - two cards can share a display name across a
#: family, and none of them carry an id.
#:
#: "Smallest element containing the key" is not the card: that is the little div
#: holding the name and the key, which contains no buttons at all. The card is
#: the smallest element that contains *both* the key and the button being asked
#: for, which is what this looks for.
CLICK_IN_CARD = """
const key = %s;
const label = %s;
const card = [...document.querySelectorAll('article, li, div')]
  .filter((n) => n.textContent.includes(key))
  .filter((n) => [...n.querySelectorAll('button, a')].some((b) => b.textContent.includes(label)))
  .sort((a, b) => a.textContent.length - b.textContent.length)[0];
if (!card) return false;
const btn = [...card.querySelectorAll('button, a')].find((b) => b.textContent.includes(label));
if (btn) btn.click();
return !!btn;
"""

#: React owns every input's value, so assigning to `.value` is overwritten on the
#: next render. The native setter plus a bubbling event is what React's synthetic
#: event system actually listens for.
#:
#: `nth` picks between selects offering the same options - Compare has a model
#: picker for each side, and they are identical lists.
SELECT_VALUE = """
const value = %s;
const nth = %d;
const matching = [...document.querySelectorAll('select')]
  .filter((s) => [...s.options].some((o) => o.value === value));
const el = matching[nth];
if (!el) return false;
const proto = window.HTMLSelectElement.prototype;
Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value);
el.dispatchEvent(new Event('change', { bubbles: true }));
return true;
"""

SCROLL_TO_TEXT = """
const wanted = %s;
const el = [...document.querySelectorAll('h1, h2, h3, section, table')]
  .find((n) => n.textContent.includes(wanted));
if (!el) return false;
el.scrollIntoView({ behavior: 'smooth', block: 'center' });
return true;
"""

SCROLL_BY = "window.scrollBy({ top: %d, behavior: 'smooth' }); return true;"

#: A fraction of the way down, for the report - which is one page holding every
#: sample and runs to some twenty-five thousand pixels. Scrolling that in fixed
#: steps would either take a minute of footage or stop a tenth of the way in, and
#: how far down the evidence starts depends on how many samples the dataset has.
SCROLL_TO_FRACTION = """
window.scrollTo({ top: document.body.scrollHeight * %s, behavior: 'smooth' });
return true;
"""
SCROLL_TOP = "window.scrollTo({ top: 0, behavior: 'smooth' }); return true;"


def click(text: str, mode: str = "exact") -> str:
    """Click a control in the page body by its label.

    Exact by default: a label that is a whole button is the common case, and a
    substring match on this interface reaches the wrong control often enough
    that the default should be the strict one.
    """
    return CLICK_BY_TEXT % (json.dumps(text), json.dumps(mode))


def in_card(key: str, label: str) -> str:
    return CLICK_IN_CARD % (json.dumps(key), json.dumps(label))


def pick(value: str, nth: int = 0) -> str:
    return SELECT_VALUE % (json.dumps(value), nth)


def caption(text: str | None) -> str:
    return CAPTION % json.dumps(text or "")


class Tour:
    """The verbs an act is written in, plus what it is measuring."""

    def __init__(self, session: Session, args: argparse.Namespace) -> None:
        self.session = session
        self.url = args.url.rstrip("/")
        self.api = args.api.rstrip("/")
        self.fps = args.fps
        self.baseline = args.baseline
        self.candidate = args.candidate
        self.dataset = args.dataset
        #: Filled in by `act_run`, read by `act_compare`.
        self.baseline_run_id: str = ""
        #: Filled in by `act_compare`, read by `act_report`.
        self.comparison_id: str = ""

    async def beat(self, expression: str, seconds: float, name: str = "") -> None:
        """Do something in the page, then film the result."""
        result = await self.session.js(expression)
        if name and result is False:
            print(f"  ! {name}: nothing matched", file=sys.stderr)
        await self.session.hold(seconds, self.fps)

    async def say(self, text: str | None, seconds: float = 0.0) -> None:
        await self.session.js(caption(text))
        if seconds:
            await self.session.hold(seconds, self.fps)

    async def visit(self, hash_path: str, seconds: float) -> None:
        """Go somewhere and film it.

        Through Page.navigate rather than assigning window.location inside an
        evaluation: the assignment tears down the execution context the
        evaluation is running in, and its reply can be lost with it.
        """
        await self.session.goto(f"{self.url}/{hash_path}")
        await self.session.hold(seconds, self.fps)


# --------------------------------------------------------------------------- #
# The acts.
# --------------------------------------------------------------------------- #

#: Truthy in the page once a model key is installed. Runs through the frontend's
#: own origin, so the Vite proxy carries it to the backend without CORS.
MODEL_INSTALLED = """
const r = await fetch('/api/v1/models');
const d = await r.json();
return d.installed.some((m) => m.key === %s);
"""

#: The newest run or comparison, whatever its state.
NEWEST = """
const r = await fetch('/api/v1/%s?limit=1');
const d = await r.json();
const row = (d.%s || [])[0];
return row ? row.id : '';
"""

#: Done, and *not* the one that was newest before the button was pressed.
#:
#: The identity check is the whole point. Without it the tour reads the previous
#: run - completed months ago, sitting at the top of the list until this one
#: overtakes it - decides the work is finished the instant it starts, and cuts to
#: a scorecard for something else entirely.
FINISHED = """
const r = await fetch('/api/v1/%s?limit=1');
const d = await r.json();
const row = (d.%s || [])[0];
return !!row && row.id !== %s && ['completed', 'failed', 'cancelled'].includes(row.status);
"""


def newest(kind: str) -> str:
    return NEWEST % (kind, kind)


def finished(kind: str, previous: str) -> str:
    return FINISHED % (kind, kind, json.dumps(previous))


async def act_models(t: Tour) -> None:
    """The catalog, the Fit Estimate, and a model actually being downloaded."""
    await t.visit("#/models", 1.0)
    await t.say("Every vision model LM Studio has on disk, sized against this machine", 2.6)
    await t.beat(SCROLL_BY % 320, 2.2)
    await t.say("Fit Estimate: fits, tight, CPU offload, or too big for the card", 2.6)

    await t.beat(SCROLL_TOP, 1.0)
    await t.say(None)
    await t.beat(click("Available to download", "starts"), 2.4, "available tab")
    await t.say("Sixteen more, six families, four publishers - facts only, no rankings", 2.8)
    await t.beat(SCROLL_BY % 260, 2.0)
    await t.say(None, 0.6)

    # The download itself. Clicked on camera, and the card says what it can
    # honestly say: LM Studio's build has no progress endpoint that answers, so
    # the UI points at LM Studio for the percentage instead of inventing one.
    await t.beat(SCROLL_TOP, 1.2)
    await t.say(f"Downloading {t.baseline} - one click", 1.2)
    await t.beat(in_card(t.baseline, "Download"), 5.0, "download button")

    await t.say(f"{t.baseline} downloading - the wait is cut from here")
    finished = await t.session.wait_offscreen(
        MODEL_INSTALLED % json.dumps(t.baseline),
        every=5.0,
        timeout=60 * 45,
        label=f"download {t.baseline}",
    )
    if not finished:
        print("  ! carrying on without the download having landed", file=sys.stderr)

    await t.say("…download finished, several minutes later", 2.4)
    await t.beat(NAV % json.dumps("Models"), 2.4, "back to models")
    await t.say("Now on disk, measured against the GPU it has to run on", 3.0)
    await t.say(None, 0.4)


#: What the featured dataset asks, in three words, for its caption. Keyed by
#: slug so `--dataset` picks the right blurb rather than a hardcoded task name -
#: featuring chart-read-mini and calling it "Counting" is the kind of small lie
#: that undermines a demo built on being exact.
DATASET_BLURB = {
    "count-mini": "Counting one shape among distractors",
    "chart-read-mini": "Reading a bar chart",
    "ocr-mini": "Transcribing plates, labels and signs",
    "invoice-extract-mini": "Extracting five invoice fields as JSON",
}


async def act_datasets(t: Tour) -> None:
    """Four generated datasets, every image beside its ground truth."""
    await t.visit("#/datasets", 1.2)
    await t.say("Four datasets, 460 samples, generated in-repo from a fixed seed", 3.0)
    await t.beat(SCROLL_BY % 300, 2.2)

    await t.beat(SCROLL_TOP, 0.8)
    await t.say(None, 0.3)
    await t.visit("#/datasets/ocr-mini", 1.6)
    await t.say("Ground truth is exact by construction, not annotated", 2.6)
    await t.beat(SCROLL_BY % 420, 2.4)

    await t.say("Three difficulty bands, so a verdict can be broken down by them")
    await t.beat(click("Hard"), 2.8, "hard band")
    await t.say(None, 0.4)

    await t.visit(f"#/datasets/{t.dataset}", 1.6)
    await t.say(
        f"{DATASET_BLURB.get(t.dataset, 'The dataset')} — what the run and comparison measure", 2.6
    )
    await t.beat(SCROLL_BY % 420, 2.6)
    await t.say(None, 0.4)


async def act_run(t: Tour) -> None:
    """One model over one dataset, streamed sample by sample."""
    await t.visit("#/runs", 1.4)
    await t.beat(pick(t.baseline), 1.4, "model select")
    await t.beat(pick(t.dataset), 1.6, "dataset select")
    await t.say("Temperature, seed, token budget and sampler are set per run", 1.0)
    await t.beat(click("Parameters", "starts"), 3.2, "parameters panel")
    await t.beat(SCROLL_BY % 260, 2.4)
    await t.beat(click("Parameters", "starts"), 1.0, "close parameters")
    await t.say(None, 0.4)

    await t.beat(SCROLL_TOP, 0.8)
    previous = str(await t.session.js(newest("runs")) or "")
    await t.beat(click("Run"), 6.0, "run")
    await t.say("Live over SSE: phase, tally, and one line per sample")

    # The run itself, at one frame every few seconds. The tally climbing and the
    # log scrolling is the whole point of the shot; the wall clock is not.
    await t.session.lapse(
        finished("runs", previous),
        every=2.0,
        frame_ms=70,
        budget=120,
        timeout=60 * 45,
        label="run",
    )
    # Kept for `act_compare`, which reuses this run rather than paying for it
    # twice - which is also the feature that act is there to show.
    t.baseline_run_id = str(await t.session.js(newest("runs")) or "")
    await t.say("120 samples, scored against ground truth", 3.0)
    await t.beat(SCROLL_BY % 380, 3.0)
    await t.say("Latency, time to first token, tokens per answer, score per 1000", 3.4)
    await t.beat(SCROLL_BY % 380, 3.0)
    await t.say(None, 0.4)


#: The newest finished run over a given dataset, whatever produced it.
NEWEST_FINISHED_RUN = """
const r = await fetch('/api/v1/runs?limit=20');
const d = await r.json();
const run = (d.runs || []).find(
  (x) => x.status === 'completed' && x.dataset_slug === %s
);
return run ? run.id : '';
"""


async def act_compare(t: Tour) -> None:
    """Baseline against candidate, and the verdict that comes out."""
    # Normally the run act just finished and handed this over. Falling back to
    # the newest finished run over the same dataset is what makes `--only
    # compare` a usable re-take: a botched take should cost the clip, not the
    # GPU time that produced the measurement it was filming.
    if not t.baseline_run_id:
        t.baseline_run_id = str(
            await t.session.js(NEWEST_FINISHED_RUN % json.dumps(t.dataset)) or ""
        )

    await t.visit("#/compare", 1.4)
    # Candidate first, while both sides are still model pickers: the two selects
    # carry the same options, so the candidate is simply the second of them.
    # Dataset next, and only then the baseline's switch to a finished run - a
    # reused run fixes the dataset to whatever it measured, so choosing it last
    # means never fighting the form over which dataset is in play.
    await t.beat(pick(t.candidate, 1), 2.0, "candidate model")
    await t.beat(pick(t.dataset, 0), 1.8, "dataset")
    await t.say("Baseline: the run just finished, reused rather than measured again", 1.2)
    await t.beat(click("Use a finished run"), 2.4, "reuse baseline")
    if t.baseline_run_id:
        await t.beat(pick(t.baseline_run_id, 0), 2.4, "baseline run")
    await t.say("One lock across both sides, so nothing changes the machine between them", 3.0)
    previous = str(await t.session.js(newest("comparisons")) or "")
    await t.beat(click("Compare"), 6.0, "compare")
    await t.say(None, 0.2)

    await t.session.lapse(
        finished("comparisons", previous),
        every=2.5,
        frame_ms=70,
        budget=140,
        timeout=60 * 90,
        label="comparison",
    )
    t.comparison_id = str(await t.session.js(newest("comparisons")) or "")

    await t.say("A verdict with a 95% confidence interval, not an impression", 3.4)
    await t.beat(SCROLL_TO_TEXT % json.dumps("Regression matrix"), 3.4, "matrix")
    await t.say("Fixed against broke, with an exact McNemar test", 3.0)
    await t.beat(click("Fixed"), 3.0, "fixed filter")
    await t.say("Every sample, both answers, one ground truth", 3.0)
    await t.beat(SCROLL_BY % 420, 3.0)
    await t.say(None, 0.4)


async def act_report(t: Tour) -> None:
    """The exported report, and the simulated publish."""
    if not t.comparison_id:
        t.comparison_id = str(await t.session.js(newest("comparisons")) or "")
    if not t.comparison_id:
        print("  ! no comparison to report on", file=sys.stderr)
        return

    await t.visit(f"#/compare/{t.comparison_id}", 1.4)
    await t.beat(SCROLL_TO_TEXT % json.dumps("Export"), 2.6, "export")
    await t.say("HTML, JSON and CSV, all rendered from one assembled document", 3.0)
    await t.beat(click("Upload to cloud"), 4.0, "upload")
    await t.say(
        "A versioned key, a real ETag, a URL that expires - simulated, and labelled so", 3.4
    )
    await t.say(None, 0.4)

    await t.session.goto(f"{t.api}/api/v1/comparisons/{t.comparison_id}/report.html", settle=2.0)
    await t.say("The report itself: self-contained HTML, no network calls at all", 2.6)
    await t.beat(SCROLL_BY % 620, 2.6)
    await t.beat(SCROLL_BY % 620, 2.6)
    await t.say("Every sample, both answers, and the image each was asked about", 1.0)
    # Straight to the evidence. The samples are the bulk of the file - scrolling
    # to them at 600px a step would take longer than anyone will watch.
    await t.beat(SCROLL_TO_FRACTION % "0.30", 2.8)
    await t.beat(SCROLL_TO_FRACTION % "0.45", 2.8)
    await t.beat(SCROLL_TO_FRACTION % "0.62", 2.8)
    await t.say("Thumbnails are embedded as data URIs, so it opens years from now", 2.8)
    await t.beat(SCROLL_TO_FRACTION % "0.995", 2.6)
    await t.say("Save as PDF prints this, paginated, from the browser itself", 3.0)
    await t.say(None, 0.4)


#: The acts, in the order they are filmed. Later ones depend on what earlier ones
#: leave behind - `run` needs the model `models` downloads, `compare` reuses the
#: run `run` produced - so `--only` is for iterating on one act against state that
#: already exists, not for cherry-picking a fresh take.
ACTS = {
    "models": act_models,
    "datasets": act_datasets,
    "run": act_run,
    "compare": act_compare,
    "report": act_report,
}


# --------------------------------------------------------------------------- #
# Assembly.
# --------------------------------------------------------------------------- #


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    sys.exit(
        "ffmpeg is not on PATH. Install it, pass --ffmpeg PATH, or record GIFs "
        "instead with --format gif."
    )


def frame_durations(stamps: list[float], forced: list[int | None]) -> list[int]:
    """Per-frame on-screen time in ms: a `lapse` override, else real elapsed time
    to the next frame, clamped to 20..600ms so a slow capture neither flickers nor
    stalls."""
    durations: list[int] = []
    for index in range(len(stamps)):
        override = forced[index]
        if override is not None:
            durations.append(max(20, override))
        elif index + 1 < len(stamps):
            durations.append(min(600, max(20, round((stamps[index + 1] - stamps[index]) * 1000))))
        else:
            durations.append(durations[-1] if durations else 140)
    return durations


def build_mp4(
    frames: list[Path],
    stamps: list[float],
    forced: list[int | None],
    out: Path,
    ffmpeg: str,
    crf: int,
    fps: int,
) -> None:
    """Encode the frames as H.264, holding each for its real duration via the
    concat demuxer, resampled to a constant `fps`."""
    if len(frames) < 2:
        print(f"  ! {out.name}: nothing captured", file=sys.stderr)
        return

    durations = frame_durations(stamps, forced)
    work = frames[0].parent
    # Run ffmpeg from the frames' dir so names need no quoting; repeat the last so
    # the demuxer honours its duration.
    lines: list[str] = []
    for path, ms in zip(frames, durations, strict=True):
        lines.append(f"file '{path.name}'")
        lines.append(f"duration {ms / 1000:.4f}")
    lines.append(f"file '{frames[-1].name}'")
    listing = work / f"{out.stem}.concat.txt"
    listing.write_text("\n".join(lines), encoding="utf-8")

    out.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing.name,
            "-vf",
            f"fps={fps},format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "veryslow",
            "-movflags",
            "+faststart",
            str(out),
        ],
        cwd=work,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    listing.unlink(missing_ok=True)
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed on {out.name}:\n{result.stderr.decode(errors='replace')}")
    span = stamps[-1] - stamps[0]
    print(
        f"wrote {out.name}: {len(frames)} frames, {span:.0f}s filmed, "
        f"{out.stat().st_size / 1_000_000:.1f} MB"
    )


def build_gif(
    frames: list[Path],
    stamps: list[float],
    forced: list[int | None],
    out: Path,
    width: int,
    colors: int,
) -> None:
    """Quantise against one shared palette and write the GIF."""
    if len(frames) < 2:
        print(f"  ! {out.name}: nothing captured", file=sys.stderr)
        return

    # Read the PNGs back and downscale to the GIF width (one act at a time).
    images: list[Image.Image] = []
    for path in frames:
        image = Image.open(path).convert("RGB")
        if image.width != width:
            scale = width / image.width
            image = image.resize((width, round(image.height * scale)), Image.Resampling.LANCZOS)
        images.append(image)

    # One palette for the whole animation, derived from a strip of sampled
    # frames. Per-frame palettes track colour better but defeat the frame
    # differencing that keeps a GIF of a mostly-static page small, and they make
    # the background shimmer between frames that should be identical.
    step = max(1, len(images) // 24)
    sample = images[::step]
    size = images[0].size
    strip = Image.new("RGB", (size[0], size[1] * len(sample)))
    for index, frame in enumerate(sample):
        strip.paste(frame, (0, index * size[1]))
    palette = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)

    # dither=NONE deliberately. Floyd-Steinberg looks better on one still frame
    # and is a disaster across an animation: the noise it adds differs everywhere
    # frame to frame, so nothing compresses and the file roughly triples for an
    # interface that is mostly flat dark grey anyway.
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in images]

    durations = frame_durations(stamps, forced)
    out.parent.mkdir(parents=True, exist_ok=True)
    quantised[0].save(
        out,
        save_all=True,
        append_images=quantised[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    span = stamps[-1] - stamps[0]
    print(
        f"wrote {out.name}: {len(frames)} frames, {span:.0f}s filmed, "
        f"{sum(durations) / 1000:.0f}s playback, {out.stat().st_size / 1_000_000:.1f} MB"
    )


async def print_pdf(session: Session, api: str, comparison_id: str, out: Path) -> None:
    """Print the report the way the report's own button does.

    Chrome's print path against the report's print stylesheet - the same two
    things that produce the PDF when someone presses *Save as PDF* in the
    toolbar. Committing one means the README can link a real example instead of
    describing one.
    """
    await session.goto(f"{api}/api/v1/comparisons/{comparison_id}/report.html", settle=2.5)
    result = await session.call(
        "Page.printToPDF",
        timeout=120.0,
        printBackground=True,
        preferCSSPageSize=True,
    )
    if not result.get("data"):
        print("  ! printToPDF returned nothing", file=sys.stderr)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(result["data"]))
    print(f"wrote {out.name}: {out.stat().st_size / 1_000_000:.1f} MB")


async def record(args: argparse.Namespace) -> None:
    only = {a.strip() for a in args.only.split(",") if a.strip()} if args.only else set()
    unknown = only - set(ACTS)
    if unknown:
        sys.exit(f"unknown act(s): {', '.join(sorted(unknown))}. Pick from {', '.join(ACTS)}.")

    formats = {"mp4", "gif"} if args.format == "both" else {args.format}
    if formats - {"mp4", "gif"}:
        sys.exit(f"unknown format {args.format!r}. Pick mp4, gif or both.")
    ffmpeg = find_ffmpeg(args.ffmpeg) if "mp4" in formats else ""

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    frames_dir = Path(mkdtemp(prefix="visiondiff-frames-"))
    try:
        binary = find_chrome(args.chrome)
        with chrome(binary) as endpoint:
            async with websockets.connect(endpoint, max_size=64 * 1024 * 1024) as socket:
                session = Session(socket, frames_dir)
                await session.start()
                tour = Tour(session, args)

                for name, act in ACTS.items():
                    if only and name not in only:
                        continue
                    print(f"--- {name}")
                    session.mark(name)
                    await act(tour)

                if tour.comparison_id and (not only or "report" in only):
                    await print_pdf(
                        session, tour.api, tour.comparison_id, out_dir / "sample-report.pdf"
                    )

        print(f"captured {len(session.frames)} frames")
        if args.keep_frames:
            directory = Path(args.keep_frames)
            directory.mkdir(parents=True, exist_ok=True)
            for frame in session.frames:
                shutil.copy(frame, directory / frame.name)
            print(f"frames written to {directory}")

        # Each act runs to the start of the next, the last to the end of the take.
        bounds = [*(index for _, index in session.acts), len(session.frames)]
        for (name, start), end in zip(session.acts, bounds[1:], strict=True):
            seg = (
                session.frames[start:end],
                session.stamps[start:end],
                session.forced[start:end],
            )
            if "mp4" in formats:
                build_mp4(*seg, out_dir / f"demo-{name}.mp4", ffmpeg, args.crf, args.mp4_fps)
            if "gif" in formats:
                build_gif(*seg, out_dir / f"demo-{name}.gif", args.width, args.colors)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:5173")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--out-dir", default="docs/media")
    parser.add_argument("--format", default="mp4", help="mp4, gif or both")
    parser.add_argument("--only", default=None, help="comma-separated act names")
    parser.add_argument("--fps", type=int, default=7, help="frames captured per second")
    parser.add_argument("--mp4-fps", type=int, default=30, help="frame rate of the encoded MP4")
    parser.add_argument("--crf", type=int, default=23, help="H.264 quality, lower is better")
    parser.add_argument("--width", type=int, default=900, help="GIF width in pixels")
    parser.add_argument("--colors", type=int, default=64, help="GIF palette size, 32-256")
    parser.add_argument("--baseline", default="qwen/qwen3-vl-2b")
    parser.add_argument("--candidate", default="qwen/qwen3-vl-8b")
    parser.add_argument("--dataset", default="chart-read-mini")
    parser.add_argument("--ffmpeg", default=None, help="path to ffmpeg")
    parser.add_argument("--chrome", default=None)
    parser.add_argument("--keep-frames", default=None)
    args = parser.parse_args()

    for name, target in (("frontend", args.url), ("backend", f"{args.api}/api/v1/health")):
        try:
            urllib.request.urlopen(target, timeout=4).read(1)
        except OSError:
            sys.exit(f"Nothing is serving the {name} at {target}. Start it with start.bat first.")

    asyncio.run(record(args))


if __name__ == "__main__":
    main()
