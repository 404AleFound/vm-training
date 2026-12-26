import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.logger import RUN_END, clear_logs, shutdown_logging, start_run


class RunLogTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(shutdown_logging)
        self.root = Path(temp.name) / "experiment"

    def test_start_run_keeps_completed_runs_and_removes_interrupted_runs(self) -> None:
        done, logger = start_run(self.root)
        weights = done / "best.pth"
        weights.write_bytes(b"completed")
        logger.info(RUN_END)
        shutdown_logging()
        interrupted, logger = start_run(self.root)
        logger.info("Missing marker %s in this run", RUN_END)
        (interrupted / "best.pth").touch()
        (interrupted / "plots").mkdir()
        (interrupted / "plots" / "curves.png").touch()
        shutdown_logging()
        current, _ = start_run(self.root)
        self.assertTrue((done / "train.log").is_file())
        self.assertEqual(weights.read_bytes(), b"completed")
        self.assertFalse(interrupted.exists())
        self.assertTrue((current / "train.log").is_file())
        self.assertEqual(set(self.root.iterdir()), {done, current})

    def test_clear_skips_active_and_unrelated_runs(self) -> None:
        current, _ = start_run(self.root)
        weights = current / "best.pth"
        weights.write_bytes(b"in progress")
        unrelated = self.root / "notes" / "train.log"
        unrelated.parent.mkdir()
        unrelated.touch()
        clear_logs(self.root)
        self.assertTrue((current / "train.log").exists())
        self.assertEqual(weights.read_bytes(), b"in progress")
        self.assertTrue(unrelated.exists())
        shutdown_logging()
        clear_logs(self.root)
        self.assertFalse(current.exists())
        clear_logs(self.root)
        self.assertTrue(unrelated.exists())

    def test_clear_only_visits_direct_timestamped_runs_with_a_log(self) -> None:
        timestamp = "20261226-140000-123456"
        empty = self.root / timestamp
        empty.mkdir(parents=True)
        (empty / "train.log").touch()
        nested = self.root / "archive" / timestamp
        nested.mkdir(parents=True)
        (nested / "train.log").touch()
        other = self.root.parent / "other" / timestamp
        other.mkdir(parents=True)
        (other / "train.log").touch()
        clear_logs(self.root)
        self.assertFalse(empty.exists())
        self.assertTrue((nested / "train.log").is_file())
        self.assertTrue((other / "train.log").is_file())
