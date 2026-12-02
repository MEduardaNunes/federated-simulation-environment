import csv
import tempfile
import unittest
from pathlib import Path

from scripts.search_agent_hyperparameters import _mean_reward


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


if __name__ == "__main__":
    unittest.main()
