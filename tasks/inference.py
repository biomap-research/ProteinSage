#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import torch
from transformers import AutoTokenizer, AutoModel


def parse_args():
    p = argparse.ArgumentParser("ProteinSage inference (normalized shapes)")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--seq", type=str, required=True)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--max_len", type=int, default=None, help="Optional truncation length.")
    p.add_argument("--drop_special_tokens", action="store_true", help="Drop BOS/EOS if present.")
    p.add_argument("--save_pt", type=str, default=None, help="Optional path to save outputs as .pt")
    return p.parse_args()


def to_dtype(s: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]


def choose_device(s: str):
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def normalize_hidden_state(x: torch.Tensor) -> torch.Tensor:
    """
    Normalize a single hidden state tensor to [B, L, H].
    Common possibilities we handle:
      - [B, L, H] (standard)
      - [L, B, H] (sequence-first)
      - [L, H] or [B, H] (degenerate, uncommon) -> will raise
    """
    if x.ndim != 3:
        raise ValueError(f"Unexpected hidden_state ndim={x.ndim}, shape={tuple(x.shape)}")
    d0, d1, d2 = x.shape
    if d1 <= 8 and d0 > d1:
        return x.permute(1, 0, 2).contiguous()
    return x


def normalize_attention(a: torch.Tensor, batch_size: int) -> torch.Tensor:
    """
    Normalize a single attention tensor to [B, heads, L, L].
    Common possibilities we handle:
      - [B, heads, L, L] (standard)
      - [heads, L, L]    (no batch)
      - [L, L]           (single head) -> expand
    """
    if a.ndim == 4:
        return a
    if a.ndim == 3:
        # [heads, L, L] -> [B, heads, L, L]
        heads, L1, L2 = a.shape
        if L1 != L2:
            raise ValueError(f"Attention not square: {tuple(a.shape)}")
        a = a.unsqueeze(0)  # [1, heads, L, L]
        if batch_size != 1:
            a = a.expand(batch_size, -1, -1, -1).contiguous()
        return a
    if a.ndim == 2:
        # [L, L] -> [B, 1, L, L]
        L1, L2 = a.shape
        if L1 != L2:
            raise ValueError(f"Attention not square: {tuple(a.shape)}")
        a = a.unsqueeze(0).unsqueeze(0)
        if batch_size != 1:
            a = a.expand(batch_size, -1, -1, -1).contiguous()
        return a
    raise ValueError(f"Unexpected attention ndim={a.ndim}, shape={tuple(a.shape)}")


def maybe_drop_special(enc, tensor_B_L_H=None, tensor_B_heads_L_L=None):
    """
    Drop special tokens consistently from tensors if requested.
    We assume special tokens are at the ends (BOS/EOS style).
    """
    # We can drop by using attention_mask to find active tokens.
    # But many protein tokenizers use special tokens at ends; simplest is slicing [1:-1].
    # Use input_ids length L.
    L = enc["input_ids"].shape[-1]
    if L <= 2:
        return tensor_B_L_H, tensor_B_heads_L_L

    if tensor_B_L_H is not None:
        tensor_B_L_H = tensor_B_L_H[:, 1:-1, :].contiguous()
    if tensor_B_heads_L_L is not None:
        tensor_B_heads_L_L = tensor_B_heads_L_L[:, :, 1:-1, 1:-1].contiguous()
    return tensor_B_L_H, tensor_B_heads_L_L


def main():
    args = parse_args()
    device = choose_device(args.device)
    dtype = to_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        cache_dir="/dev/null",
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    seq = args.seq.strip().upper()
    print(f"Sequence length (raw): {len(seq)}")

    enc = tokenizer(
        seq,
        add_special_tokens=True,
        return_tensors="pt",
        truncation=(args.max_len is not None),
        max_length=args.max_len,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    B, L = enc["input_ids"].shape
    print(f"Tokenized length (with special tokens): {L}")

    with torch.inference_mode():
        out = model(**enc, output_hidden_states=True, output_attentions=True, return_dict=True)

    # ----- Hidden states -----
    hidden_states = out.hidden_states
    if hidden_states is None:
        raise RuntimeError("Model did not return hidden_states. Check output_hidden_states=True support.")

    print(f"Num hidden_states returned: {len(hidden_states)} (often = num_layers + 1)")

    # Print raw per-layer shapes (helps debug remote_code conventions)
    for i, hs in enumerate(hidden_states):
        print(f"  hidden_states[{i}] raw shape: {tuple(hs.shape)}")

    # Normalize each to [B, L, H], then stack -> [layers, B, L, H]
    hs_norm = [normalize_hidden_state(hs).detach() for hs in hidden_states]
    hs_stack = torch.stack(hs_norm, dim=0)  # [layers, B, L, H]
    print(f"Hidden states (stacked): {tuple(hs_stack.shape)}  # [layers, B, L, H]")

    # Optionally drop the last layer to mimic your original snippet style
    hs_stack_wo_last = hs_stack[:-1]
    print(f"Hidden states (stacked, w/o last): {tuple(hs_stack_wo_last.shape)}  # [layers, B, L, H]")

    # Token embeddings example: take batch=0 -> [layers, L, H]
    token_embeddings = hs_stack_wo_last[:, 0, :, :]
    print(f"Token embeddings (batch0): {tuple(token_embeddings.shape)}  # [layers, L, H]")

    # ----- Attentions -----
    attentions = out.attentions
    attn_stack = None
    if attentions is None:
        print("Attentions: None (model did not return attentions).")
    else:
        print(f"Num attention tensors returned: {len(attentions)}")
        for i, a in enumerate(attentions):
            print(f"  attentions[{i}] raw shape: {tuple(a.shape)}")

        # Normalize each to [B, heads, L, L]
        attn_norm = [normalize_attention(a, batch_size=B).detach() for a in attentions]
        attn_stack = torch.stack(attn_norm, dim=0)  # [layers_attn, B, heads, L, L]
        print(f"Attentions (stacked): {tuple(attn_stack.shape)}  # [layers, B, heads, L, L]")

    # ----- Optional: drop special tokens -----
    if args.drop_special_tokens:
        # Drop on embeddings and attention consistently
        # embeddings: currently token_embeddings is [layers, L, H] (batch0), but we can drop on hs_stack too.
        hs_stack_dropped, attn_stack_dropped = hs_stack, attn_stack
        # Drop tokens on batch-first hidden states [layers, B, L, H] by reshaping to [B,L,H] per layer
        # easiest: operate on hs_stack (layers,B,L,H) via slicing in L dimension
        hs_stack_dropped = hs_stack[:, :, 1:-1, :].contiguous()
        if attn_stack_dropped is not None:
            attn_stack_dropped = attn_stack[:, :, :, 1:-1, 1:-1].contiguous()

        print(f"Hidden states (dropped specials): {tuple(hs_stack_dropped.shape)}  # [layers, B, L', H]")
        if attn_stack_dropped is not None:
            print(f"Attentions (dropped specials): {tuple(attn_stack_dropped.shape)}  # [layers, B, heads, L', L']")

        hs_stack = hs_stack_dropped
        attn_stack = attn_stack_dropped

    # ----- Optional save -----
    if args.save_pt is not None:
        payload = {
            "input_ids": enc["input_ids"].detach().cpu(),
            "attention_mask": enc.get("attention_mask", None).detach().cpu() if "attention_mask" in enc else None,
            "hidden_states": hs_stack.detach().cpu(),  # [layers, B, L, H]
            "attentions": attn_stack.detach().cpu() if attn_stack is not None else None,  # [layers, B, heads, L, L]
        }
        torch.save(payload, args.save_pt)
        print(f"Saved outputs to: {args.save_pt}")


if __name__ == "__main__":
    main()

# env CUDA_VISIBLE_DEVICES=0 \
# python tasks/inference.py \
#   --model_path ./model_zoom/ProteinSage650 \
#   --seq MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM \
#   --device cuda \
#   --dtype bf16 
