"""Non-blocking background action tests for TestBench TUI (stdlib only)."""

from __future__ import annotations

import os
from pathlib import Path
import select
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hermes_testbench.schema import RunRecord, RunStatus
from hermes_testbench.tui import _BackgroundActionRunner, _execute_action
from hermes_testbench.tui_render import TuiAction, TuiState


def _make_run(
    run_id: str = "tb_20261129_120000_nb000001",
    project: str = "hxmail",
    project_root: str = "/tmp/hxmail",
    profile: str = "unit",
    status: str = RunStatus.RUNNING,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        project=project,
        project_root=project_root,
        revision="abc1234",
        profile=profile,
        status=status,
        created_at="2026-11-29T12:00:00Z",
        repro_instructions="pytest -q",
    )


class _FakeStore:
    def __init__(self, run: RunRecord) -> None:
        self._run = run

    def get_run(self, rid: str) -> RunRecord | None:
        if rid == self._run.run_id:
            return self._run
        return None


class _FakeEngine:
    def __init__(
        self,
        run: RunRecord,
        *,
        delay_s: float = 0.25,
        cancel_exc: Exception | None = None,
        spawn_exc: Exception | None = None,
    ) -> None:
        self.store = _FakeStore(run)
        self.delay_s = delay_s
        self.cancel_exc = cancel_exc
        self.spawn_exc = spawn_exc
        self.cancel_calls: list[str] = []
        self.spawn_calls: list[tuple[Path, str]] = []
        self.started = threading.Event()

    def cancel(self, run_id: str) -> RunRecord:
        self.cancel_calls.append(run_id)
        self.started.set()
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.cancel_exc is not None:
            raise self.cancel_exc
        return _make_run(run_id=run_id, status=RunStatus.CANCELLED)

    def spawn_async(self, project_root: Path, *, profile: str, wait_up_to_s: float = 0.15) -> RunRecord:
        self.spawn_calls.append((project_root, profile))
        self.started.set()
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.spawn_exc is not None:
            raise self.spawn_exc
        return _make_run(
            run_id="tb_20261129_120001_nb000002",
            project_root=str(project_root),
            profile=profile,
            status=RunStatus.RUNNING,
        )


def _wait_wake_and_drain(wake_r: int, runner: _BackgroundActionRunner, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    results = []
    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        rlist, _, _ = select.select([wake_r], [], [], remaining)
        if wake_r in rlist:
            while True:
                try:
                    chunk = os.read(wake_r, 256)
                    if not chunk:
                        break
                except OSError:
                    break
            results.extend(runner.drain_results())
            if results:
                return results
    raise AssertionError("Timed out waiting for wake pipe notification")


class TuiNonblockingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wake_r, self.wake_w = os.pipe()
        os.set_blocking(self.wake_r, False)
        os.set_blocking(self.wake_w, False)
        self.runner = _BackgroundActionRunner(wake_fd=self.wake_w)
        self.run = _make_run()
        self.state = TuiState(runs=(self.run,))

    def tearDown(self) -> None:
        self.runner.shutdown()
        for fd in (self.wake_r, self.wake_w):
            try:
                os.close(fd)
            except OSError:
                pass

    def test_copy_repro_nonblocking_ack_and_wakeup(self) -> None:
        called: list[str] = []

        def slow_copy(text: str) -> str:
            called.append(text)
            time.sleep(0.25)
            return "Copied repro to clipboard"

        with patch("hermes_testbench.tui._copy_text", side_effect=slow_copy):
            t0 = time.monotonic()
            next_state = _execute_action(
                _FakeEngine(self.run),  # type: ignore[arg-type]
                self.state,
                TuiAction("copy_repro", {"repro": "pytest -q"}),
                runner=self.runner,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            self.assertLess(elapsed_ms, 50.0)
            self.assertEqual(next_state.minibuffer, "Copying repro...")
            self.assertTrue(self.runner.is_busy("copy"))

            results = _wait_wake_and_drain(self.wake_r, self.runner)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].slot, "copy")
            self.assertEqual(results[0].minibuffer, "Copied repro to clipboard")
            self.assertFalse(results[0].refresh)
            self.assertEqual(called, ["pytest -q"])
            self.assertFalse(self.runner.is_busy("copy"))

    def test_cancel_run_nonblocking_ack_and_wakeup(self) -> None:
        eng = _FakeEngine(self.run, delay_s=0.25)
        t0 = time.monotonic()
        next_state = _execute_action(
            eng,  # type: ignore[arg-type]
            self.state,
            TuiAction("cancel_run", {"run_id": self.run.run_id}),
            runner=self.runner,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0)
        self.assertEqual(next_state.minibuffer, f"Cancelling {self.run.run_id}...")
        self.assertTrue(self.runner.is_busy("action"))

        results = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].minibuffer, f"cancelled {self.run.run_id}")
        self.assertTrue(results[0].refresh)
        self.assertEqual(eng.cancel_calls, [self.run.run_id])

    def test_rerun_nonblocking_ack_and_wakeup(self) -> None:
        eng = _FakeEngine(self.run, delay_s=0.25)
        t0 = time.monotonic()
        next_state = _execute_action(
            eng,  # type: ignore[arg-type]
            self.state,
            TuiAction("rerun", {"run_id": self.run.run_id}),
            runner=self.runner,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0)
        self.assertEqual(next_state.minibuffer, "Starting rerun...")

        results = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].minibuffer, "launched tb_20261129_120001_nb000002 (RUNNING)")
        self.assertTrue(results[0].refresh)
        self.assertEqual(len(eng.spawn_calls), 1)

    def test_run_profile_nonblocking_ack_and_wakeup(self) -> None:
        eng = _FakeEngine(self.run, delay_s=0.25)
        t0 = time.monotonic()
        next_state = _execute_action(
            eng,  # type: ignore[arg-type]
            self.state,
            TuiAction("run_profile", {"profile": "unit", "project": "hxmail"}),
            runner=self.runner,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0)
        self.assertEqual(next_state.minibuffer, "Starting unit...")

        results = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].minibuffer, "launched tb_20261129_120001_nb000002 (RUNNING)")
        self.assertTrue(results[0].refresh)
        self.assertEqual(eng.spawn_calls, [(Path("/tmp/hxmail"), "unit")])

    def test_duplicate_suppression_and_two_slot_concurrency(self) -> None:
        eng = _FakeEngine(self.run, delay_s=0.25)
        copy_calls = 0

        def slow_copy(_text: str) -> str:
            nonlocal copy_calls
            copy_calls += 1
            time.sleep(0.25)
            return "Copied repro to tmux buffer"

        with patch("hermes_testbench.tui._copy_text", side_effect=slow_copy):
            # Submit 1st action + 1st copy -> both slots active concurrently
            s1 = _execute_action(eng, self.state, TuiAction("cancel_run", {"run_id": self.run.run_id}), runner=self.runner)  # type: ignore[arg-type]
            s2 = _execute_action(eng, s1, TuiAction("copy_repro", {"repro": "pytest"}), runner=self.runner)  # type: ignore[arg-type]
            self.assertEqual(s1.minibuffer, f"Cancelling {self.run.run_id}...")
            self.assertEqual(s2.minibuffer, "Copying repro...")
            self.assertTrue(self.runner.is_busy("action"))
            self.assertTrue(self.runner.is_busy("copy"))

            # Duplicate in-flight action and copy are rejected immediately
            dup_act = _execute_action(eng, s2, TuiAction("rerun", {"run_id": self.run.run_id}), runner=self.runner)  # type: ignore[arg-type]
            dup_copy = _execute_action(eng, s2, TuiAction("copy_repro", {"repro": "pytest"}), runner=self.runner)  # type: ignore[arg-type]
            self.assertEqual(dup_act.minibuffer, "Action already in progress")
            self.assertEqual(dup_copy.minibuffer, "Action already in progress")

            # Drain both completions
            collected = []
            deadline = time.monotonic() + 2.0
            while len(collected) < 2 and time.monotonic() < deadline:
                collected.extend(_wait_wake_and_drain(self.wake_r, self.runner, timeout=1.0))

            self.assertEqual(len(collected), 2)
            self.assertEqual(len(eng.cancel_calls), 1)
            self.assertEqual(len(eng.spawn_calls), 0)
            self.assertEqual(copy_calls, 1)

    def test_error_recovery_frees_slots(self) -> None:
        eng_fail = _FakeEngine(
            self.run,
            delay_s=0.05,
            cancel_exc=RuntimeError("boom cancel"),
            spawn_exc=RuntimeError("boom spawn"),
        )

        # 1. Failing copy recovers and frees "copy" slot
        with patch("hermes_testbench.tui._copy_text", side_effect=OSError("pbcopy hung")):
            _execute_action(eng_fail, self.state, TuiAction("copy_repro", {"repro": "x"}), runner=self.runner)  # type: ignore[arg-type]
            res = _wait_wake_and_drain(self.wake_r, self.runner)
            self.assertIn("copy failed: pbcopy hung", res[0].minibuffer)
            self.assertFalse(self.runner.is_busy("copy"))

        with patch("hermes_testbench.tui._copy_text", return_value="Copied repro to clipboard"):
            _execute_action(eng_fail, self.state, TuiAction("copy_repro", {"repro": "x"}), runner=self.runner)  # type: ignore[arg-type]
            res = _wait_wake_and_drain(self.wake_r, self.runner)
            self.assertEqual(res[0].minibuffer, "Copied repro to clipboard")

        # 2. Failing cancel recovers and frees "action" slot
        _execute_action(eng_fail, self.state, TuiAction("cancel_run", {"run_id": self.run.run_id}), runner=self.runner)  # type: ignore[arg-type]
        res = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertIn("cancel failed: boom cancel", res[0].minibuffer)
        self.assertFalse(res[0].refresh)
        self.assertFalse(self.runner.is_busy("action"))

        # 3. Failing rerun/run_profile recovers and frees "action" slot
        _execute_action(eng_fail, self.state, TuiAction("rerun", {"run_id": self.run.run_id}), runner=self.runner)  # type: ignore[arg-type]
        res = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertIn("rerun failed: boom spawn", res[0].minibuffer)
        self.assertFalse(self.runner.is_busy("action"))

        eng_ok = _FakeEngine(self.run, delay_s=0.02)
        _execute_action(eng_ok, self.state, TuiAction("run_profile", {"profile": "unit"}), runner=self.runner)  # type: ignore[arg-type]
        res = _wait_wake_and_drain(self.wake_r, self.runner)
        self.assertEqual(res[0].minibuffer, "launched tb_20261129_120001_nb000002 (RUNNING)")
        self.assertTrue(res[0].refresh)

    def test_clean_nonblocking_shutdown_with_inflight_worker(self) -> None:
        eng = _FakeEngine(self.run, delay_s=0.3)
        _execute_action(
            eng,  # type: ignore[arg-type]
            self.state,
            TuiAction("cancel_run", {"run_id": self.run.run_id}),
            runner=self.runner,
        )
        self.assertTrue(eng.started.wait(timeout=1.0))

        t0 = time.monotonic()
        self.runner.shutdown()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)

        # Further submissions after shutdown are rejected cleanly
        self.assertFalse(self.runner.submit("copy", "copy_repro", lambda: ("ok", False)))

        # Wait past worker completion to ensure no late wake-pipe write or queued result occurs
        time.sleep(0.35)
        self.assertEqual(self.runner.drain_results(), [])
        rlist, _, _ = select.select([self.wake_r], [], [], 0.01)
        self.assertEqual(rlist, [])


if __name__ == "__main__":
    unittest.main()
