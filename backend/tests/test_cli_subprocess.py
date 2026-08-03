"""The `lms` subprocess layer actually running.

Every other CLI test mocks above this level, so a broken ``_run_cli`` passed the
whole suite and only failed once the real server served a request. These tests
execute a real subprocess — using the current Python interpreter, which is always
present — so the code path is genuinely covered without needing LM Studio.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from app.core.config import Settings
from app.core.errors import ToolMissingError, VisionDiffError
from app.lmstudio import cli


@pytest.fixture
def python_as_cli(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Point the CLI runner at this interpreter instead of `lms`."""
    settings = Settings()
    monkeypatch.setattr(cli, "_require_cli", lambda _s: sys.executable)
    return settings


async def test_run_cli_executes_and_captures_stdout(python_as_cli: Settings) -> None:
    code, stdout, _stderr = await cli._run_cli(python_as_cli, "-c", "print('hello')")

    assert code == 0
    assert stdout.strip() == "hello"


async def test_run_cli_captures_stderr_and_exit_code(python_as_cli: Settings) -> None:
    code, _stdout, stderr = await cli._run_cli(
        python_as_cli, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"
    )

    assert code == 3
    assert "boom" in stderr


async def test_run_cli_times_out_with_a_clear_message(python_as_cli: Settings) -> None:
    with pytest.raises(VisionDiffError) as excinfo:
        await cli._run_cli(python_as_cli, "-c", "import time; time.sleep(30)", timeout_s=0.5)

    assert "timed out" in str(excinfo.value)


async def test_run_cli_does_not_block_the_event_loop(python_as_cli: Settings) -> None:
    """The subprocess runs in a worker thread, so the loop stays responsive."""
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.02)
            ticks += 1

    await asyncio.gather(
        cli._run_cli(python_as_cli, "-c", "import time; time.sleep(0.3)"),
        tick(),
    )

    assert ticks == 5


def test_run_cli_works_on_a_selector_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard for the bug that broke every request on Windows.

    uvicorn installs a SelectorEventLoop on Windows, which has no subprocess
    support at all: ``asyncio.create_subprocess_exec`` raises NotImplementedError
    there, so every catalog request returned a 500. Running the subprocess in a
    worker thread must work on any loop implementation.

    Synchronous on purpose — it drives its own loop, which cannot be nested
    inside the one an async test already runs on.
    """
    monkeypatch.setattr(cli, "_require_cli", lambda _s: sys.executable)

    loop = asyncio.SelectorEventLoop()
    try:
        code, stdout, _ = loop.run_until_complete(
            cli._run_cli(Settings(), "-c", "print('selector-ok')")
        )
    finally:
        loop.close()

    assert code == 0
    assert stdout.strip() == "selector-ok"


async def test_missing_cli_raises_actionable_error() -> None:
    settings = Settings(lms_cli_path="C:/definitely/not/here/lms.exe")

    with pytest.raises(ToolMissingError) as excinfo:
        await cli._run_cli(settings, "ls")

    assert "VD_LMS_CLI_PATH" in (excinfo.value.remedy or "")


async def test_list_model_paths_degrades_to_empty_without_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing CLI must not take the catalog endpoint down."""
    monkeypatch.setattr(
        cli, "_require_cli", lambda _s: (_ for _ in ()).throw(ToolMissingError("no lms"))
    )

    assert await cli.list_model_paths(Settings()) == {}
