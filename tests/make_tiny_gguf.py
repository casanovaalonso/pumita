from pathlib import Path
import subprocess
import sys
import torch
import sentencepiece as spm
from transformers import (LlamaTokenizer, MistralConfig, MistralForCausalLM,
                          GraniteConfig, GraniteForCausalLM)
root = Path(__file__).resolve().parents[1]
torch.manual_seed(42)
out = root / 'build' / 'tiny-gguf'
out.mkdir(parents=True, exist_ok=True)
corpus = out / 'corpus.txt'
corpus.write_text(('hello world test model response prompt text\n' * 100), encoding='utf-8')
spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(out / 'tokenizer'), vocab_size=32,
                               bos_id=1, eos_id=2, unk_id=0, pad_id=3, hard_vocab_limit=False)
tokenizer = LlamaTokenizer(vocab_file=str(out / 'tokenizer.model'))
common = dict(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
              bos_token_id=1, eos_token_id=2, pad_token_id=3)
for name, cls, config in [('mistral', MistralForCausalLM, MistralConfig(**common)),
                           ('granite', GraniteForCausalLM, GraniteConfig(**common))]:
    path = out / name
    path.mkdir(exist_ok=True)
    cls(config).eval().save_pretrained(path, safe_serialization=True)
    tokenizer.save_pretrained(path)
    fork = root / 'build/reader' if (root / 'build/reader').is_dir() else root.parent / 'llama.cpp'
    subprocess.run([sys.executable, str(fork / 'convert_hf_to_gguf.py'),
                    str(path), '--outtype', 'f16', '--outfile', str(out / f'{name}.gguf')], check=True)
