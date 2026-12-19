import unittest

from text_builder import SpellingBuffer, apply_sign_to_text


class ApplySignToTextTests(unittest.TestCase):
    def test_letters_build_fingerspelled_text(self):
        self.assertEqual(apply_sign_to_text("HE", "L"), "HEL")

    def test_space_and_delete_controls(self):
        self.assertEqual(apply_sign_to_text("HELLO", "space"), "HELLO ")
        self.assertEqual(apply_sign_to_text("HELLO", "del"), "HELL")
        self.assertEqual(apply_sign_to_text("", "del"), "")

    def test_nothing_does_not_change_text(self):
        self.assertEqual(apply_sign_to_text("HELLO", "nothing"), "HELLO")

    def test_buffer_emits_a_held_sign_once_until_rearmed(self):
        buffer = SpellingBuffer()

        buffer.accept("L")
        buffer.accept("L")
        self.assertEqual(buffer.text, "L")

        buffer.accept("nothing")
        buffer.accept("L")
        self.assertEqual(buffer.text, "LL")

    def test_buffer_accepts_different_letters_in_sequence(self):
        buffer = SpellingBuffer()
        for letter in "HEL":
            buffer.accept(letter)
        buffer.accept("nothing")
        buffer.accept("L")
        buffer.accept("O")

        self.assertEqual(buffer.text, "HELLO")

    def test_proposed_sign_is_not_added_until_confirmed(self):
        buffer = SpellingBuffer()

        buffer.propose("A")

        self.assertEqual(buffer.text, "")
        self.assertEqual(buffer.pending_sign, "A")
        self.assertTrue(buffer.confirm_pending())
        self.assertEqual(buffer.text, "A")
        self.assertIsNone(buffer.pending_sign)

    def test_pending_prediction_tracks_new_stable_signs(self):
        buffer = SpellingBuffer()

        buffer.propose("A")
        buffer.propose("B")

        self.assertEqual(buffer.pending_sign, "B")
        self.assertTrue(buffer.confirm_pending())
        self.assertEqual(buffer.text, "B")

    def test_prediction_of_last_added_sign_clears_pending_proposal(self):
        buffer = SpellingBuffer()
        buffer.propose("A")
        buffer.confirm_pending()
        buffer.propose("B")

        buffer.propose("A")

        self.assertIsNone(buffer.pending_sign)
        self.assertEqual(buffer.text, "A")

    def test_rejected_sign_is_not_added_again_until_rearmed(self):
        buffer = SpellingBuffer()

        buffer.propose("B")
        self.assertTrue(buffer.reject_pending())
        buffer.propose("B")

        self.assertEqual(buffer.text, "")
        self.assertIsNone(buffer.pending_sign)

    def test_clear_discards_pending_sign(self):
        buffer = SpellingBuffer()
        buffer.propose("C")

        buffer.clear()

        self.assertEqual(buffer.text, "")
        self.assertIsNone(buffer.pending_sign)

    def test_confirmed_fingerspelling_allows_repeated_letters_after_rearm(self):
        buffer = SpellingBuffer()
        for letter in "HEL":
            buffer.propose(letter)
            self.assertTrue(buffer.confirm_pending())
        buffer.propose("nothing")
        buffer.propose("L")
        self.assertTrue(buffer.confirm_pending())
        buffer.propose("O")
        self.assertTrue(buffer.confirm_pending())

        self.assertEqual(buffer.text, "HELLO")


if __name__ == "__main__":
    unittest.main()
