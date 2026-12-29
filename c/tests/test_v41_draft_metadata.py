import unittest

from tools.gguf_import import dspark_noise


class DraftMetadata(unittest.TestCase):
    def test_mask_requires_same_token_ids(self):
        main = {"tokenizer.ggml.tokens": ["a", "mask"]}
        draft = {**main, "tokenizer.ggml.mask_token_id": 1}
        self.assertEqual(dspark_noise(main, draft), 1)
        for bad in (-1, 2, True, None):
            self.assertIsNone(dspark_noise(main, {**draft, "tokenizer.ggml.mask_token_id": bad}))
        self.assertIsNone(dspark_noise(main, {**draft, "tokenizer.ggml.tokens": ["mask", "a"]}))

    def test_native_key(self):
        main = {"deepseek41.dspark.noise_token_id": 7}
        self.assertEqual(dspark_noise(main, {}), 7)
        self.assertIsNone(dspark_noise(main, {"tokenizer.ggml.mask_token_id": 6}))
