"""Check the text-only loader and the compact per-layer lookup against stock Gemma 4."""
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

if __package__:
    from .model import _load_text, native_parity
else:
    from model import _load_text, native_parity


class TextLoader(unittest.TestCase):
    def test_lookup(self):
        config = Gemma4TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            vocab_size_per_layer_input=128, hidden_size_per_layer_input=32,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=64,
            num_kv_shared_layers=2, sliding_window=16, max_position_embeddings=256,
            layer_types=["sliding_attention","full_attention"]*2, final_logit_softcapping=30.)
        config._attn_implementation = "eager"
        torch.manual_seed(440)
        stock = Gemma4ForCausalLM(config).eval()
        with torch.no_grad():
            for p in stock.parameters():
                p.copy_(p.bfloat16().float())
        tokens = torch.randint(5,80,(2,43))
        state = {"model.language_model."+key:value.bfloat16()
                 for key,value in stock.model.state_dict().items()}
        state["model.language_model.layers.3.self_attn.k_proj.weight"] = torch.zeros(5)
        state["model.audio_tower.dummy"] = torch.ones(2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_file(state, path/"model.safetensors")
            model = _load_text(path, config, "cpu", tokens.unique())
        self.assertEqual(model.model.embed_tokens_per_layer.weight.size(0), len(tokens.unique()))
        torch.testing.assert_close(stock.model.embed_tokens_per_layer(tokens),
                                   model.model.embed_tokens_per_layer(tokens), rtol=0,atol=0)
        ref = stock(tokens,use_cache=False).logits
        actual = model(tokens,use_cache=False).logits
        torch.testing.assert_close(actual,ref,rtol=0,atol=0)
        self.assertLess(native_parity(model,tokens)["max_tv"], 1e-4)
        with self.assertRaises(IndexError):
            model.model.embed_tokens_per_layer(torch.tensor([120]))


if __name__ == "__main__":
    unittest.main()
