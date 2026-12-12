import unittest
from Youssef_Malak_CS311_Integrated import shortest_reset_word, extract_features, perturb_one_transition
import random


class TestDFASynchronization(unittest.TestCase):
    def test_one_letter_reset(self):
        # On input 'a', all states go to state 0.
        transitions = [[0, 1], [0, 0], [0, 1]]
        self.assertEqual(shortest_reset_word(transitions, 3), "a")

    def test_non_synchronizing_dfa(self):
        # Both letters act as identity transitions.
        transitions = [[0, 0], [1, 1]]
        self.assertIsNone(shortest_reset_word(transitions, 2))

    def test_shortest_word_length_two(self):
        # 'a' maps {0,1,2} to {0,1}; then 'b' maps {0,1} to {0}.
        transitions = [[0, 0], [1, 0], [1, 1]]
        word = shortest_reset_word(transitions, 3)
        self.assertIsNotNone(word)
        self.assertEqual(len(word), 2)

    def test_perturbation_changes_exactly_one_cell(self):
        original = [[0, 1], [1, 0], [2, 2]]
        changed, details = perturb_one_transition(original, 3, random.Random(7))
        differences = sum(
            original[i][j] != changed[i][j]
            for i in range(3) for j in range(2)
        )
        self.assertEqual(differences, 1)
        self.assertNotEqual(details["old_target"], details["new_target"])

    def test_feature_values_exist(self):
        transitions = [[0, 1], [0, 0], [0, 1]]
        features = extract_features(transitions, 3)
        self.assertEqual(features["states_n"], 3)
        self.assertEqual(features["alphabet_size_k"], 2)
        self.assertIn("rank_min", features)


if __name__ == "__main__":
    unittest.main()
