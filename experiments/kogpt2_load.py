"""Load the pretrained KoGPT2 (skt/kogpt2-base-v2) into our GPTModel. Stage 2.

Files (data/, never committed), from https://huggingface.co/skt/kogpt2-base-v2:

    data/kogpt2/config.json  data/kogpt2/pytorch_model.bin  data/kogpt2/tokenizer.json

KoGPT2 is a Hugging Face GPT2 checkpoint. Its weights fit GPTModel with two changes:

- Hugging Face Conv1D stores a weight as (in, out). nn.Linear stores it as (out, in),
  so every Conv1D weight is transposed.
- c_attn holds W_query, W_key, W_value side by side in one (768, 2304) weight,
  so it is split in three along the out axis.

Use it from another script, or through try_model.py:

    python experiments/try_model.py --scale kogpt2
"""

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import GPTModel  # noqa: E402

KOGPT2_DIR = ROOT / "data" / "kogpt2"

# From data/kogpt2/config.json. drop_rate 0: the model is only evaluated here.
KOGPT2_CONFIG = {
    "vocab_size": 51200,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

EOS_ID = 1  # "</s>", eos_token_id in config.json


class KoGPT2Tokenizer:
    """The KoGPT2 tokenizer behind the encode, decode, and id_to_token names of BPETokenizer."""

    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(str(path))
        self.id_to_token = {}
        for (piece, token_id) in self.tokenizer.get_vocab().items():
            self.id_to_token[token_id] = piece.encode("utf-8")

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)


def copy_into(parameter, weight):
    if parameter.shape != weight.shape:
        raise ValueError(f"shape {tuple(parameter.shape)} != {tuple(weight.shape)}")
    with torch.no_grad():
        parameter.copy_(weight)


def load_block(block, state, prefix, emb_dim):
    copy_into(block.norm1.scale, state[prefix + "ln_1.weight"])
    copy_into(block.norm1.shift, state[prefix + "ln_1.bias"])

    qkv_weight = state[prefix + "attn.c_attn.weight"]
    (query_weight, key_weight, value_weight) = torch.split(qkv_weight, emb_dim, dim=1)
    copy_into(block.att.W_query.weight, query_weight.T)
    copy_into(block.att.W_key.weight, key_weight.T)
    copy_into(block.att.W_value.weight, value_weight.T)

    qkv_bias = state[prefix + "attn.c_attn.bias"]
    (query_bias, key_bias, value_bias) = torch.split(qkv_bias, emb_dim, dim=0)
    copy_into(block.att.W_query.bias, query_bias)
    copy_into(block.att.W_key.bias, key_bias)
    copy_into(block.att.W_value.bias, value_bias)

    copy_into(block.att.out_proj.weight, state[prefix + "attn.c_proj.weight"].T)
    copy_into(block.att.out_proj.bias, state[prefix + "attn.c_proj.bias"])

    copy_into(block.norm2.scale, state[prefix + "ln_2.weight"])
    copy_into(block.norm2.shift, state[prefix + "ln_2.bias"])

    copy_into(block.ff.layers[0].weight, state[prefix + "mlp.c_fc.weight"].T)
    copy_into(block.ff.layers[0].bias, state[prefix + "mlp.c_fc.bias"])
    copy_into(block.ff.layers[2].weight, state[prefix + "mlp.c_proj.weight"].T)
    copy_into(block.ff.layers[2].bias, state[prefix + "mlp.c_proj.bias"])


def load_kogpt2():
    """(model, tokenizer, config) like try_model.load_model, in eval mode."""
    state = torch.load(KOGPT2_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = GPTModel(KOGPT2_CONFIG)
    emb_dim = KOGPT2_CONFIG["emb_dim"]

    copy_into(model.tok_emb.weight, state["transformer.wte.weight"])
    copy_into(model.pos_emb.weight, state["transformer.wpe.weight"])
    for (layer_number, block) in enumerate(model.trf_blocks):
        load_block(block, state, f"transformer.h.{layer_number}.", emb_dim)
    copy_into(model.final_norm.scale, state["transformer.ln_f.weight"])
    copy_into(model.final_norm.shift, state["transformer.ln_f.bias"])
    copy_into(model.out_head.weight, state["lm_head.weight"])

    model.eval()
    tokenizer = KoGPT2Tokenizer(KOGPT2_DIR / "tokenizer.json")
    return (model, tokenizer, KOGPT2_CONFIG)
