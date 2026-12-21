import unittest
from unittest.mock import Mock

from tinker_workflows.evaluation.decoding import make_response_decoder


class ResponseDecodingTest(unittest.TestCase):
    def test_all_visible_segments_are_opt_in(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = "<think>hidden<visible>first<end><think>hidden<visible>second"
        options = dict(response_start="<visible>", response_end="<end>")
        self.assertEqual(make_response_decoder(tokenizer, **options)([1]), "second")
        self.assertEqual(make_response_decoder(tokenizer, decode_segments="last_only", **options)([1]), "second")
        self.assertEqual(make_response_decoder(tokenizer, decode_segments="all", **options)([1]), "firstsecond")

        tokenizer.decode.return_value = "<think>still thinking"
        self.assertEqual(make_response_decoder(tokenizer, decode_segments="all", **options)([1]), "")
        self.assertEqual(make_response_decoder(tokenizer, decode_segments="last_only", **options)([1]), "")

    def test_no_start_marker_configured(self):
        tokenizer = Mock()
        tokenizer.decode.return_value = "answer<end>ignored"
        for mode in ("all", "last_only"):
            with self.subTest(mode=mode):
                decode = make_response_decoder(tokenizer, response_end="<end>", decode_segments=mode)
                self.assertEqual(decode([1]), "answer")
