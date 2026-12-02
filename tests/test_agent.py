import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from flwr.app import ArrayRecord

from structure.classes.agent import ReplayBuffer, SelectionClientAgent
from structure.classes.custom_strategy import SimulationDQN
from structure.classes.federated_classes import SimulationEnvironment
from structure.server_app import (
    _load_global_model_checkpoint,
    _save_global_model_checkpoint,
)


class ReplayBufferTests(unittest.TestCase):
    def test_stores_joint_action_as_mask_with_full_reward(self):
        memory = ReplayBuffer(capacity=4, obs_size=3, action_size=5)

        memory.add(
            obs=np.zeros(3, dtype=np.float32),
            action=[1, 4],
            reward=6.0,
            next_obs=np.ones(3, dtype=np.float32),
            done=False,
        )

        transition = memory.buffer[0]
        np.testing.assert_array_equal(
            transition.action, np.array([0, 1, 0, 0, 1], dtype=np.float32)
        )
        self.assertEqual(transition.reward, 6.0)

    def test_discrete_action_is_encoded_as_one_hot(self):
        memory = ReplayBuffer(capacity=4, obs_size=2, action_size=3)

        memory.add(np.zeros(2), action=2, reward=1.0, next_obs=np.ones(2), done=True)

        np.testing.assert_array_equal(
            memory.buffer[0].action, np.array([0, 0, 1], dtype=np.float32)
        )


class SelectionClientAgentTests(unittest.TestCase):
    def test_from_yaml_loads_hyperparameters_and_applies_runtime_overrides(self):
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "agent.yaml"
            config_path.write_text(
                "learning_rate: 0.001\nbatch_size: 1\nhidden_sizes: [8]\n",
                encoding="utf-8",
            )

            agent = SelectionClientAgent.from_yaml(
                config_path,
                env=None,
                observation_size=6,
                action_size=3,
                selection_size=2,
                seed=7,
            )

        self.assertEqual(agent.learning_rate, 0.001)
        self.assertEqual(agent.batch_size, 1)
        self.assertEqual(agent.policy_net.net[0].out_features, 8)
        self.assertEqual(agent.selection_size, 2)

    def test_from_yaml_rejects_unknown_hyperparameters(self):
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "agent.yaml"
            config_path.write_text("unknown_parameter: 1\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unknown_parameter"):
                SelectionClientAgent.from_yaml(config_path)

    def test_global_model_checkpoint_round_trip(self):
        source_model = torch.nn.Linear(2, 1)
        restored_model = torch.nn.Linear(2, 1)

        with TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "global-model.pt"
            _save_global_model_checkpoint(
                ArrayRecord(source_model.state_dict()),
                checkpoint_path,
            )
            _load_global_model_checkpoint(restored_model, checkpoint_path)

        for source, restored in zip(
            source_model.parameters(), restored_model.parameters()
        ):
            torch.testing.assert_close(source, restored)

    def test_selection_replay_keeps_one_joint_transition(self):
        agent = SelectionClientAgent(
            env=None,
            observation_size=6,
            action_size=3,
            selection_size=2,
            batch_size=1,
            hidden_sizes=(8,),
            seed=7,
        )
        state = np.zeros(6, dtype=np.float32)
        next_state = np.ones(6, dtype=np.float32)

        agent.remember_selection(state, [0, 2], 4.5, next_state, False)

        self.assertEqual(len(agent.memory), 1)
        np.testing.assert_array_equal(
            agent.memory.buffer[0].action,
            np.array([1, 0, 1], dtype=np.float32),
        )
        self.assertEqual(agent.memory.buffer[0].reward, 4.5)
        self.assertIsNotNone(agent.optimize_model())


class SimulationEnvironmentRewardTests(unittest.TestCase):
    def setUp(self):
        self.env = SimulationEnvironment(
            num_clients=3,
            divergences_kl=np.zeros(3, dtype=np.float32),
            number_of_examples=np.ones(3, dtype=np.int32),
            costs_communication=np.array([1.0, 2.0, 3.0]),
        )
        self.env.reset()

    def test_communication_reward_uses_fixed_cost_range(self):
        low_cost_selection = np.array([True, True, False])
        high_cost_selection = np.array([False, True, True])

        low_cost_reward = self.env._reward_communication(low_cost_selection)
        self.env.round = 50
        high_cost_reward = self.env._reward_communication(high_cost_selection)

        self.assertAlmostEqual(low_cost_reward, 0.75)
        self.assertAlmostEqual(high_cost_reward, 0.25)
        self.assertAlmostEqual(
            self.env._reward_communication(low_cost_selection), low_cost_reward
        )

    def test_fairness_reward_is_round_to_round_improvement(self):
        selected = np.array([True, False, False])
        self.env.participation_count[:] = [1, 0, 0]
        first_reward = self.env.compute_reward(
            current_accuracy=0.0,
            selected_clients=selected,
            w1=0.0,
            w2=0.0,
            w3=1.0,
        )

        self.env.participation_count[:] = [1, 1, 0]
        second_reward = self.env.compute_reward(
            current_accuracy=0.0,
            selected_clients=selected,
            w1=0.0,
            w2=0.0,
            w3=1.0,
        )

        self.assertAlmostEqual(first_reward, 1.0 / 3.0)
        self.assertAlmostEqual(second_reward, 1.0 / 3.0)

    def test_empty_participation_has_no_fairness_reward(self):
        reward = self.env.compute_reward(
            current_accuracy=0.0,
            selected_clients=np.zeros(3, dtype=bool),
            w1=0.0,
            w2=0.0,
            w3=1.0,
        )

        self.assertEqual(reward, 0.0)

    def test_reward_components_are_exposed_separately(self):
        selected = np.array([True, False, False])
        self.env.participation_count[:] = [1, 0, 0]
        reward = self.env.compute_reward(
            current_accuracy=0.8,
            selected_clients=selected,
            w1=10.0,
            w2=0.5,
            w3=1.0,
        )

        components = self.env.last_reward_components
        self.assertIn("accuracy_weighted", components)
        self.assertIn("communication_weighted", components)
        self.assertIn("fairness_weighted", components)
        self.assertAlmostEqual(
            reward,
            components["accuracy_weighted"]
            + components["communication_weighted"]
            + components["fairness_weighted"],
        )

    def test_accuracy_penalty_is_not_asymmetric(self):
        selected = np.array([True, False, False])
        self.env.round = 1

        self.env.last_accuracy = 0.2
        negative_reward = self.env.compute_reward(
            current_accuracy=0.1,
            selected_clients=selected,
            w1=10.0,
            w2=0.0,
            w3=0.0,
        )
        self.env.last_accuracy = 0.1
        positive_reward = self.env.compute_reward(
            current_accuracy=0.2,
            selected_clients=selected,
            w1=10.0,
            w2=0.0,
            w3=0.0,
        )

        self.assertAlmostEqual(negative_reward, -1.0)
        self.assertAlmostEqual(positive_reward, 1.0)


class SimulationDQNTests(unittest.TestCase):
    def test_saves_checkpoint_at_interval_and_final_round(self):
        class AgentStub:
            best_checkpoint_score = float("-inf")

            def selection_state(self, observation, eligible_mask):
                return np.asarray(observation)

            def remember_selection(self, state, selected, reward, next_state, done):
                pass

            def optimize_model(self):
                return None

            def update_target_network(self):
                pass

            def save_checkpoint(self, path, score):
                self.saved = (path, score)

        strategy = object.__new__(SimulationDQN)
        strategy._pending_state = np.zeros(2, dtype=np.float32)
        strategy._pending_selected_indices = [0]
        strategy.selection_agent = AgentStub()
        strategy.simulation_environment = type("Environment", (), {"round": 9})()
        strategy.checkpoint_path = "checkpoint.pt"
        strategy.checkpoint_interval = 10
        strategy.reward_history = []

        def observe(round_number, done=False):
            strategy.simulation_environment.round = round_number
            strategy._pending_state = np.zeros(2, dtype=np.float32)
            strategy._pending_selected_indices = [0]
            strategy.observe_transition(
                next_observation=np.ones(2, dtype=np.float32),
                reward=0.5,
                next_eligible_mask=np.ones(1, dtype=bool),
                done=done,
            )

        observe(9)
        self.assertFalse(hasattr(strategy.selection_agent, "saved"))
        observe(10)
        self.assertEqual(strategy.selection_agent.saved, ("checkpoint.pt", 0.5))
        del strategy.selection_agent.saved
        observe(11, done=True)
        self.assertEqual(strategy.selection_agent.saved, ("checkpoint.pt", 0.5))

    def test_replay_uses_selected_clients_not_responders(self):
        class AgentStub:
            def selection_state(self, observation, eligible_mask):
                return observation

            def remember_selection(self, state, selected, reward, next_state, done):
                self.transition = (selected, reward)

            def optimize_model(self):
                return None

            def update_target_network(self):
                pass

        strategy = object.__new__(SimulationDQN)
        strategy._pending_state = np.zeros(2, dtype=np.float32)
        strategy._pending_selected_indices = [0, 2]
        strategy.selection_agent = AgentStub()
        strategy.reward_history = []
        strategy.checkpoint_path = None

        strategy.observe_transition(
            next_observation=np.ones(2, dtype=np.float32),
            reward=3.0,
            next_eligible_mask=np.ones(3, dtype=bool),
            done=False,
        )

        self.assertEqual(strategy.selection_agent.transition, ([0, 2], 3.0))
        self.assertIsNone(strategy._pending_selected_indices)


if __name__ == "__main__":
    unittest.main()
