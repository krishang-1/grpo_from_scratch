"""LoRA wrapping and the sampler/trainer log-prob agreement."""
import torch

from grpo.data import to_messages
from grpo.lora import (adapters_disabled, inject_lora, load_lora_state_dict, lora_parameters,
                       lora_state_dict, merge_lora)
from grpo.policy import completion_mask_from_ids, encode_prompts, generate_rollouts, per_token_logps


def _batch(tok, model):
    enc = encode_prompts(tok, [to_messages("What is 2 + 3?"), to_messages("A much longer question about clips sold in April and May?")], 128, "cpu")
    return enc


def test_lora_starts_as_identity_and_only_adapters_train(tiny_model, tiny_tok):
    enc = _batch(tiny_tok, tiny_model)
    before = tiny_model(**enc).logits
    n = inject_lora(tiny_model, r=4, alpha=8)
    assert n == 2 * 7  # 2 layers x (q,k,v,o,gate,up,down)
    assert torch.allclose(before, tiny_model(**enc).logits, atol=1e-6)  # B = 0 at init
    trainable = [p for p in tiny_model.parameters() if p.requires_grad]
    assert trainable and all(any(p is q for q in lora_parameters(tiny_model)) for p in trainable)


def test_adapters_disabled_is_base_model_and_merge_matches(tiny_model, tiny_tok):
    enc = _batch(tiny_tok, tiny_model)
    base = tiny_model(**enc).logits
    inject_lora(tiny_model, r=4, alpha=8)
    with torch.no_grad():
        for p in lora_parameters(tiny_model):
            p.normal_(0, 0.2)
    adapted = tiny_model(**enc).logits
    assert not torch.allclose(base, adapted, atol=1e-3)
    with adapters_disabled(tiny_model):
        assert torch.allclose(base, tiny_model(**enc).logits, atol=1e-6)
    state = lora_state_dict(tiny_model)
    merge_lora(tiny_model)
    assert torch.allclose(adapted, tiny_model(**enc).logits, atol=1e-4)
    assert len(state) == 2 * 14


def test_lora_state_roundtrip(tiny_tok):
    from conftest import _build_model
    a, b = _build_model(tiny_tok, seed=0), _build_model(tiny_tok, seed=0)
    inject_lora(a, r=4, alpha=8)
    inject_lora(b, r=4, alpha=8)
    with torch.no_grad():
        for p in lora_parameters(a):
            p.normal_()
    load_lora_state_dict(b, lora_state_dict(a))
    enc = _batch(tiny_tok, a)
    assert torch.allclose(a(**enc).logits, b(**enc).logits)


def test_completion_mask_stops_after_first_eos():
    comp = torch.tensor([[5, 6, 9, 0, 0], [5, 6, 7, 8, 4], [9, 0, 0, 0, 0]])
    mask, trunc = completion_mask_from_ids(comp, {9})
    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]
    assert trunc.tolist() == [False, True, False]


def test_rollout_layout_groups_are_contiguous(tiny_model, tiny_tok):
    torch.manual_seed(0)
    msgs = [to_messages("What is 2 + 3?"), to_messages("What is 7 * 6 and why?")]
    roll = generate_rollouts(tiny_model, tiny_tok, msgs, group_size=3, max_new_tokens=12)
    assert roll.input_ids.size(0) == 6
    prompts = roll.input_ids[:, : roll.input_ids.size(1) - roll.n_completion]
    assert torch.equal(prompts[0], prompts[2]) and not torch.equal(prompts[2], prompts[3])
    assert len(roll.texts) == 6


def test_recomputed_logps_match_sampler(tiny_model, tiny_tok):
    """The key correctness check: log-probs recomputed by the trainer (left-padded batch,
    explicit position ids, sliced logits) equal what the sampler actually sampled from."""
    torch.manual_seed(0)
    inject_lora(tiny_model, r=4, alpha=8)
    with torch.no_grad():
        for p in lora_parameters(tiny_model):
            p.normal_(0, 0.1)  # make sure the adapted path is what's being checked
    msgs = [to_messages("What is 2 + 3?"), to_messages("A much longer question about clips sold in April and May?")]
    roll, gen_logits = generate_rollouts(tiny_model, tiny_tok, msgs, group_size=2, max_new_tokens=10,
                                         return_logits=True)
    C = roll.n_completion
    targets = roll.input_ids[:, -C:]
    sampler_lp = torch.log_softmax(gen_logits.float(), -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        trainer_lp = per_token_logps(tiny_model, roll.input_ids, roll.attention_mask, C)
    m = roll.completion_mask.bool()
    assert torch.allclose(sampler_lp[m], trainer_lp[m], atol=1e-4), (sampler_lp[m] - trainer_lp[m]).abs().max()
