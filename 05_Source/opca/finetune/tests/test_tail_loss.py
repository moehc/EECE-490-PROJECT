"""The training loss computed on the labelled tail only (train_lora.tail_loss_sum) equals the model's own
causal-LM loss. Needs torch and transformers; skipped without them (the rest of the suite is stdlib)."""
import importlib.util
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAVE_TORCH, "torch and transformers not installed")
class TailLoss(unittest.TestCase):
    def test_equals_the_full_loss_and_keeps_only_the_tail(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from train_lora import left_pad_collate, tail_loss_sum

        torch.manual_seed(0)
        m = Qwen2ForCausalLM(Qwen2Config(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2)).eval()
        items = []
        for length, middle in ((40, 5), (70, 3), (55, 11)):
            ids = torch.randint(1, 500, (length,)).tolist()
            items.append({"input_ids": ids, "labels": [-100] * (length - middle) + ids[length - middle:]})
        ref_sum, ref_n = 0.0, 0
        with torch.no_grad():
            for it in items:  # each sequence alone, no padding: the reference
                lab = torch.tensor([it["labels"]])
                n = int((lab[:, 1:] != -100).sum())
                ref_sum += float(m(input_ids=torch.tensor([it["input_ids"]]), labels=lab).loss) * n
                ref_n += n
            shapes = []
            hook = m.lm_head.register_forward_hook(lambda mod, i, o: shapes.append(tuple(o.shape)))
            s, n = tail_loss_sum(m, left_pad_collate(items, pad_id=0))
            hook.remove()
        self.assertEqual(int(n), ref_n)
        self.assertAlmostEqual(float(s) / int(n), ref_sum / ref_n, places=4)
        self.assertEqual(shapes, [(3, 12, 500)])  # longest middle (11) + 1, not the padded length (70)


if __name__ == "__main__":
    unittest.main()
