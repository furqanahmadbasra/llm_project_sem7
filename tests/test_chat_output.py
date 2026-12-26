import unittest
from unittest.mock import Mock

from src.chat_output import ChatEndProcessor, decode_answer


class ChatOutputTests(unittest.TestCase):
    def decode(self, ids, text, prefix="Done.", ending="\n<|endoftext|>"):
        tok = Mock()
        tok.decode.side_effect = [text + ending, text, prefix]
        result = decode_answer(tok, ids)
        self.assertEqual(result["raw_response"], text + ending)
        self.assertEqual(result["response"], text)
        return result

    def test_display_only(self):
        for token, marker in [(83699, "FilterWhere"), (151450, "핮"), (128, "�"), (65922, " norge")]:
            with self.subTest(marker=marker):
                result = self.decode([13, token, 198, 151643], "Done." + marker)
                self.assertEqual(result["display_response"], "Done.")
                self.assertEqual(result["trailing_artifact_id"], token)

    def test_urdu(self):
        result = self.decode([145738, 83699, 198, 151643], "درست۔FilterWhere", "درست۔")
        self.assertEqual(result["display_response"], "درست۔")

    def test_preserve_legitimate_or_uncertain_text(self):
        for ids, text, prefix, ending in [
            ([10, 83699, 198, 151643], "Use FilterWhere", "Use", "\n<|endoftext|>"),
            ([10, 83699, 13, 151645], "Use FilterWhere.", "", "<|im_end|>"),
            ([13, 83699], "Done.FilterWhere", "", ""),
            ([13, 99, 198, 151643], "Done.中", "", "\n<|endoftext|>"),
            ([13, 83699, 198, 151643], "Done.FilterWhere", "", "\n<other>"),
        ]:
            with self.subTest(text=text):
                result = self.decode(ids, text, prefix, ending)
                self.assertIsNone(result["trailing_artifact_id"])
                self.assertEqual(result["display_response"], text)

    def test_demo_stops_only_for_diffuse_near_end(self):
        import torch

        scores = torch.zeros((3, 4096))
        scores[:, 1] = 0.25
        scores[1, 2] = -2  # diffuse, but the end token is implausible
        scores[2, 1:3] = 15  # confident, even though the end token is competitive
        original = scores.clone()
        out = ChatEndProcessor(2)(None, scores)
        self.assertEqual(out[0].softmax(0)[2].item(), 1)
        self.assertTrue(torch.equal(out[1:], original[1:]))
