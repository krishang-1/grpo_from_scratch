"""A tiny random Qwen2-architecture model + a locally-trained tokenizer with a
Qwen-style chat template. No downloads: tests run offline on CPU in seconds,
but exercise the exact same code paths (left padding, chat template, EOS
handling, LoRA wrapping of q/k/v/o/gate/up/down) as the real 0.5B run.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _build_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.",
        "How many clips did Natalia sell altogether? The answer is \\boxed{72}.",
        "Please reason step by step, and put your final answer within \\boxed{}.",
        "system user assistant 0 1 2 3 4 5 6 7 8 9 + - * / = ( ) { } $ , .",
    ] * 20
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=["<|im_start|>"])
    tok.chat_template = CHAT_TEMPLATE
    return tok


def _build_model(tok, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Qwen2ForCausalLM(cfg)
    model.generation_config.eos_token_id = [tok.eos_token_id, tok.pad_token_id]  # mirrors Qwen instruct
    model.generation_config.pad_token_id = tok.pad_token_id
    return model.eval()


@pytest.fixture(scope="session")
def tiny_tok():
    return _build_tokenizer()


@pytest.fixture
def tiny_model(tiny_tok):
    return _build_model(tiny_tok)


@pytest.fixture
def toy_problems():
    return [
        {"question": "What is 2 + 3?", "gold": "5"},
        {"question": "Natalia sold 48 clips in April and half as many in May. How many in total?", "gold": "72"},
        {"question": "What is 7 * 6?", "gold": "42"},
        {"question": "A shirt costs $15 and pants cost $25. Total?", "gold": "40"},
    ]
