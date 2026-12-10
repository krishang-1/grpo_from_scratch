"""SFT baseline: target formatting, prompt masking, loss correctness, and that it actually fits."""
import json

import torch

from grpo import merge
from grpo.config import GRPOConfig
from grpo.data import gsm8k_solution
from grpo.rewards import is_correct
from grpo.sft import SFTTrainer, build_example, collate, masked_ce
from grpo.tasks import get_task, mbpp_problem


def test_gsm8k_solution_is_in_policy_format_and_scores_correct():
    s = gsm8k_solution("Natalia sold 48/2 = <<48/2=24>>24 clips.\nTotal 48+24 = <<48+24=72>>72.\n#### 72")
    assert "<<" not in s and s.endswith("\\boxed{72}.") and is_correct(s, "72")
    assert gsm8k_solution("... #### 1,234").endswith("\\boxed{1234}.")


def test_mbpp_solution_passes_its_own_tests():
    row = {"task_id": 1, "text": "Add two numbers.", "code": "def add(a, b):\n    return a + b",
           "test_list": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"], "test_setup_code": ""}
    p = mbpp_problem(row)
    assert get_task("mbpp").score(p["solution"], p["gold"])


def test_prompt_tokens_are_masked_and_eos_is_learned(tiny_tok):
    msgs = get_task("gsm8k").messages("What is 2 + 3?")
    ids, labels = build_example(tiny_tok, msgs, "\\boxed{5}", max_len=512)
    n_prompt = len(tiny_tok(tiny_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                            add_special_tokens=False)["input_ids"])
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:] == ids[n_prompt:] and ids[-1] == tiny_tok.eos_token_id


def test_masked_ce_matches_hf_loss(tiny_model, tiny_tok):
    msgs = get_task("gsm8k").messages("What is 2 + 3?")
    batch = collate([build_example(tiny_tok, msgs, "The answer is \\boxed{5}.", 512),
                     build_example(tiny_tok, msgs, "\\boxed{5}", 512)], tiny_tok.pad_token_id, "cpu")
    out = tiny_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
    loss_sum, n = masked_ce(out.logits, batch["labels"])
    assert torch.allclose(loss_sum / n, out.loss, atol=1e-5)
    assert batch["attention_mask"][1].sum() < batch["attention_mask"][0].sum()   # shorter row is right-padded


def test_sft_fits_and_writes_mergeable_checkpoint(tmp_path, tiny_tok):
    from conftest import _build_model
    probs = [{"question": "What is 2 + 3?", "gold": "5", "solution": "\\boxed{5}"},
             {"question": "What is 7 * 6?", "gold": "42", "solution": "\\boxed{42}"}]
    cfg = GRPOConfig(output_dir=str(tmp_path / "sft"), steps=40, prompts_per_step=2, micro_batch_size=2,
                     lr=1e-2, warmup_steps=1, eval_every=0, save_every=40, grad_checkpointing=False,
                     lora_r=8, lora_alpha=16, dtype="fp32")
    model = _build_model(tiny_tok)
    with torch.no_grad():   # same toy-capacity fix as the GRPO learning test: x8 embeddings let logits move
        model.model.embed_tokens.weight.mul_(8)
    SFTTrainer(cfg, model, tiny_tok, probs).train()
    rows = [json.loads(l) for l in open(tmp_path / "sft" / "train.jsonl")]
    assert rows[-1]["loss"] < 0.5 * rows[0]["loss"], (rows[0]["loss"], rows[-1]["loss"])
    d = merge.load_run_deltas(tmp_path / "sft" / "checkpoint")
    assert len(d) == 2 * 7 and json.load(open(tmp_path / "sft" / "config.json"))["method"] == "sft"
