import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.search_agent_hyperparameters import (
    _config_key,
    _load_trial_cache,
    _load_previous_search_results,
    _mean_reward,
    _recover_interrupted_trial,
    _save_trial_cache,
)


class MeanRewardTests(unittest.TestCase):
    def test_raises_clear_error_when_aggregate_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_dir = Path(temp_dir)

            with self.assertRaisesRegex(
                RuntimeError,
                "terminou sem gerar.*aggregated_rewards.csv",
            ):
                _mean_reward(result_dir)

    def test_returns_average_reward_from_aggregate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_dir = Path(temp_dir)
            aggregate_dir = result_dir / "aggregate"
            aggregate_dir.mkdir()
            with (aggregate_dir / "aggregated_rewards.csv").open(
                "w", newline="", encoding="utf-8"
            ) as rewards_file:
                writer = csv.DictWriter(
                    rewards_file,
                    fieldnames=["round", "reward_mean", "reward_std"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"round": 1, "reward_mean": 0.25, "reward_std": 0.1},
                        {"round": 2, "reward_mean": 0.75, "reward_std": 0.1},
                    ]
                )

            self.assertEqual(_mean_reward(result_dir), 0.5)

    def test_rejects_aggregate_with_incomplete_rounds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result_dir = Path(temp_dir)
            aggregate_dir = result_dir / "aggregate"
            aggregate_dir.mkdir()
            with (aggregate_dir / "aggregated_rewards.csv").open(
                "w", newline="", encoding="utf-8"
            ) as rewards_file:
                writer = csv.DictWriter(
                    rewards_file,
                    fieldnames=["round", "reward_mean"],
                )
                writer.writeheader()
                writer.writerow({"round": 1, "reward_mean": 0.25})

            with self.assertRaisesRegex(ValueError, "Esperava 2 recompensas"):
                _mean_reward(result_dir, expected_rounds=2)


class TrialCacheTests(unittest.TestCase):
    def test_cache_survives_reload_and_rounds_are_part_of_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "trial_cache.json"
            cache = {
                "completed": {"key": {"mean_reward": 0.5}},
                "pending": None,
            }

            _save_trial_cache(cache_path, cache)

            self.assertEqual(_load_trial_cache(cache_path), cache)
            self.assertNotEqual(
                _config_key({"learning_rate": 0.1}, 10),
                _config_key({"learning_rate": 0.1}, 20),
            )

    def test_loads_completed_configuration_from_previous_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            search_dir = results_dir / "hyperparameter_search" / "search-1"
            configs_dir = search_dir / "configs"
            result_dir = results_dir / "2026-01-01_00-00-00"
            configs_dir.mkdir(parents=True)
            aggregate_dir = result_dir / "aggregate"
            aggregate_dir.mkdir(parents=True)

            config_path = configs_dir / "learning_rate_1.yaml"
            config_path.write_text("learning_rate: 0.1\n", encoding="utf-8")
            with (aggregate_dir / "aggregated_rewards.csv").open(
                "w", newline="", encoding="utf-8"
            ) as rewards_file:
                writer = csv.DictWriter(
                    rewards_file,
                    fieldnames=["round", "reward_mean"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"round": 1, "reward_mean": 0.25},
                        {"round": 2, "reward_mean": 0.75},
                    ]
                )
            with (search_dir / "summary.csv").open(
                "w", newline="", encoding="utf-8"
            ) as summary_file:
                writer = csv.DictWriter(
                    summary_file,
                    fieldnames=["parameter", "value", "mean_reward", "result_dir"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "parameter": "learning_rate",
                        "value": "0.1",
                        "mean_reward": "0.5",
                        "result_dir": str(result_dir.relative_to(root)),
                    }
                )

            with (
                patch("scripts.search_agent_hyperparameters.ROOT", root),
                patch(
                    "scripts.search_agent_hyperparameters.RESULTS_DIR",
                    results_dir,
                ),
            ):
                completed = _load_previous_search_results(rounds=2)

            key = _config_key({"learning_rate": 0.1}, 2)
            self.assertEqual(completed[key]["mean_reward"], 0.5)

    def test_removes_incomplete_result_from_interrupted_trial(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            run_dir = results_dir / "2026-01-01_00-00-00"
            run_dir.mkdir(parents=True)
            cache_path = results_dir / "hyperparameter_search" / "trial_cache.json"
            cache_path.parent.mkdir()
            cache = {
                "completed": {},
                "pending": {
                    "config": {"learning_rate": 0.1},
                    "rounds": 2,
                    "existing_runs": [],
                },
            }

            with (
                patch("scripts.search_agent_hyperparameters.ROOT", root),
                patch(
                    "scripts.search_agent_hyperparameters.RESULTS_DIR",
                    results_dir,
                ),
            ):
                _recover_interrupted_trial(cache, cache_path)

            self.assertFalse(run_dir.exists())
            self.assertIsNone(cache["pending"])


if __name__ == "__main__":
    unittest.main()
