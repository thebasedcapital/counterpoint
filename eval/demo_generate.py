"""CLI demo & Neural VM execution-trace inspector for CounterpointLM.

Runs autoregressive generation with `return_trace=True` on every decode step,
inspecting the per-token CausalInstructionScheduler programs (`L/G/R/C`),
ops/token, KV-cache footprint (`cache.kv_bytes() / seq_len`), and the
elastic compute-price dial (`--prices`).

Example (CPU smoke test):
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv-cuda/bin/python eval/demo_generate.py \\
        --device cpu --max-new-tokens 12 --prices 0.0,0.025
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F

from counterpoint import CounterpointLM, ExperimentConfig
from counterpoint.scheduler import COMMIT, GLOBAL, LOCAL, REFINE

OP_CHARS = ("L", "G", "R", "C")
DEFAULT_PROMPTS = [
    "The history of mathematics begins with",
    "In a computer processor, the instruction scheduler",
]


@dataclass
class TokenTrace:
    step: int
    token_id: int
    token_text: str
    ops_executed: int
    ticks_used: int
    program: tuple[str, ...]


@dataclass
class GenerationResult:
    prompt: str
    compute_price: float
    prompt_len: int
    generated_ids: list[int]
    decoded_text: str
    traces: list[TokenTrace]
    avg_ops_per_tok: float
    avg_ticks_per_tok: float
    op_shares: dict[str, float]
    unique_programs: int
    kv_bytes: int
    seq_len: int
    kv_bytes_per_tok: float


class _TokenizerAdapter:
    """Wrapper over HuggingFace `tokenizers.Tokenizer` with a pure-Python JSON fallback."""

    def __init__(self, tokenizer_path: Path, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self._hf_tok: Any = None
        self._vocab: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        self._byte_decoder: dict[str, int] = {}
        self._byte_encoder: dict[int, str] = {}

        try:
            from tokenizers import Tokenizer as HFTokenizer  # type: ignore

            if tokenizer_path.is_file():
                self._hf_tok = HFTokenizer.from_file(str(tokenizer_path))
                return
            print(
                f"[warn] Tokenizer file not found at {tokenizer_path}; using byte fallback.",
                file=sys.stderr,
            )
        except ImportError:
            if tokenizer_path.is_file():
                print(
                    "[warn] `tokenizers` package is not installed; using pure-Python tokenizer.json fallback.",
                    file=sys.stderr,
                )
                self._load_json_fallback(tokenizer_path)
                return
            print(
                f"[warn] `tokenizers` not installed and {tokenizer_path} missing; using byte fallback.",
                file=sys.stderr,
            )

        self._init_byte_tables()

    @staticmethod
    def _gpt2_bytes_to_unicode() -> dict[int, str]:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    def _init_byte_tables(self) -> None:
        self._byte_encoder = self._gpt2_bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}

    def _load_json_fallback(self, tokenizer_path: Path) -> None:
        self._init_byte_tables()
        raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        model = raw.get("model", {})
        vocab = dict(model.get("vocab", {}))
        for item in raw.get("added_tokens", []):
            vocab[item["content"]] = int(item["id"])
        self._vocab = vocab
        self._id_to_tok = {idx: tok for tok, idx in vocab.items()}
        merges = model.get("merges", [])
        self._bpe_ranks = {}
        for rank, entry in enumerate(merges):
            pair = tuple(entry.split()) if isinstance(entry, str) else tuple(entry)
            if len(pair) == 2:
                self._bpe_ranks[(pair[0], pair[1])] = rank

    def _bpe(self, token: str) -> list[str]:
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self._bpe_ranks.get(p, float("inf")))
            if best not in self._bpe_ranks:
                break
            first, second = best
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return list(word)

    def encode(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            return [int(i) for i in self._hf_tok.encode(text).ids]
        if self._vocab:
            encoded = "".join(self._byte_encoder[b] for b in text.encode("utf-8"))
            ids: list[int] = []
            for piece in self._bpe(encoded):
                if piece in self._vocab:
                    ids.append(self._vocab[piece])
                else:
                    for ch in piece:
                        if ch in self._vocab:
                            ids.append(self._vocab[ch])
            if ids:
                return ids
        return [b % self.vocab_size for b in text.encode("utf-8")]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        if self._hf_tok is not None:
            return str(self._hf_tok.decode(ids, skip_special_tokens=skip_special_tokens))
        if self._id_to_tok:
            pieces = [self._id_to_tok.get(i, "") for i in ids]
            raw_bytes = bytearray()
            out_parts: list[str] = []
            for piece in pieces:
                if piece.startswith("<|") and piece.endswith("|>"):
                    if raw_bytes:
                        out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                        raw_bytes.clear()
                    if not skip_special_tokens:
                        out_parts.append(piece)
                    continue
                for ch in piece:
                    if ch in self._byte_decoder:
                        raw_bytes.append(self._byte_decoder[ch])
                    else:
                        if raw_bytes:
                            out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                            raw_bytes.clear()
                        out_parts.append(ch)
            if raw_bytes:
                out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
            return "".join(out_parts)
        return bytes([i % 256 for i in ids]).decode("utf-8", errors="replace")

    def decode_token(self, token_id: int) -> str:
        return self.decode([token_id], skip_special_tokens=False)


def _extract_state_dict(ckpt_obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
            return ckpt_obj["model"]
        if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
            return ckpt_obj["state_dict"]
        return ckpt_obj
    raise TypeError(f"Unsupported checkpoint object type: {type(ckpt_obj).__name__}")


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > top_p
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def _extract_token_program(trace: dict[str, Any], pos: int) -> tuple[str, ...]:
    ops: list[str] = []
    for prog_t, alive_t in zip(trace["programs"], trace["alive_masks"]):
        if bool(alive_t[0, pos].item()):
            op_id = int(prog_t[0, pos].item())
            ops.append(OP_CHARS[op_id])
    return tuple(ops)


@torch.no_grad()
def run_traced_generation(
    model: CounterpointLM,
    tokenizer: _TokenizerAdapter,
    prompt: str,
    *,
    max_new_tokens: int,
    compute_price: float,
    temperature: float,
    top_p: float,
    seed: int,
    device: torch.device,
    active_max_ticks: int | None = None,
    use_amp: bool = False,
) -> GenerationResult:
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError(f"Prompt encoded to 0 tokens: {prompt!r}")

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0.0 else None

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if (use_amp and device.type == "cuda")
        else torch.autocast(device_type=device.type, enabled=False)
    )

    with amp_ctx:
        out = model(
            x,
            use_cache=True,
            compute_price=compute_price,
            active_max_ticks=active_max_ticks,
            return_trace=True,
        )
        cache = out["cache"]
        logits = out["logits"][:, -1, :]
        pending_program = _extract_token_program(out["trace"], pos=-1)

        generated_ids: list[int] = []
        traces: list[TokenTrace] = []

        for step_idx in range(max_new_tokens):
            next_tok = _sample_next_token(
                logits, temperature=temperature, top_p=top_p, generator=gen
            )
            tid = int(next_tok.item())
            generated_ids.append(tid)
            ops_executed = sum(1 for ch in pending_program if ch != "C")
            traces.append(
                TokenTrace(
                    step=step_idx,
                    token_id=tid,
                    token_text=tokenizer.decode_token(tid),
                    ops_executed=ops_executed,
                    ticks_used=len(pending_program),
                    program=pending_program,
                )
            )
            step_out = model(
                next_tok,
                cache=cache,
                use_cache=True,
                compute_price=compute_price,
                active_max_ticks=active_max_ticks,
                return_trace=True,
            )
            cache = step_out["cache"]
            logits = step_out["logits"][:, -1, :]
            pending_program = _extract_token_program(step_out["trace"], pos=0)

    op_counts = {ch: 0 for ch in OP_CHARS}
    total_ops = 0
    total_ticks = 0
    unique_progs: set[tuple[str, ...]] = set()
    for tr in traces:
        total_ops += tr.ops_executed
        total_ticks += tr.ticks_used
        unique_progs.add(tr.program)
        for ch in tr.program:
            op_counts[ch] += 1

    total_decisions = max(sum(op_counts.values()), 1)
    n_tok = max(len(traces), 1)
    op_shares = {ch: op_counts[ch] / total_decisions for ch in OP_CHARS}
    kv_bytes = int(cache.kv_bytes())
    seq_len = int(cache.seq_len())
    kv_bytes_per_tok = kv_bytes / max(seq_len, 1)
    decoded_gen = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return GenerationResult(
        prompt=prompt,
        compute_price=compute_price,
        prompt_len=len(prompt_ids),
        generated_ids=generated_ids,
        decoded_text=prompt + decoded_gen,
        traces=traces,
        avg_ops_per_tok=total_ops / n_tok,
        avg_ticks_per_tok=total_ticks / n_tok,
        op_shares=op_shares,
        unique_programs=len(unique_progs),
        kv_bytes=kv_bytes,
        seq_len=seq_len,
        kv_bytes_per_tok=kv_bytes_per_tok,
    )


def _format_op_dist(shares: dict[str, float]) -> str:
    return " ".join(f"{ch}={shares[ch] * 100:4.1f}%" for ch in OP_CHARS)


def _print_result(res: GenerationResult) -> None:
    print(f"\n--- compute_price = {res.compute_price:.4f} ---")
    print(f"Generated : {res.decoded_text!r}")
    print(
        f"Metrics   : avg_ops/tok={res.avg_ops_per_tok:.2f} | "
        f"avg_ticks={res.avg_ticks_per_tok:.2f} | "
        f"unique_progs={res.unique_programs} | "
        f"KV={res.kv_bytes_per_tok:.1f} B/tok ({res.kv_bytes} B / {res.seq_len} tok)"
    )
    print(f"Op dist   : {_format_op_dist(res.op_shares)}")
    if not res.traces:
        return
    tok_col_w = max(14, min(24, max(len(repr(t.token_text)) for t in res.traces) + 1))
    header = f"  {'Step':>4}  {'Token':<{tok_col_w}}  {'Ticks':>5}  {'Ops':>3}  VM Program"
    print(header)
    print("  " + "-" * (len(header) + 18))
    for tr in res.traces:
        tok_repr = repr(tr.token_text)
        if len(tok_repr) > tok_col_w:
            tok_repr = tok_repr[: tok_col_w - 3] + "..."
        prog_str = " ".join(tr.program)
        print(
            f"  {tr.step:>4}  {tok_repr:<{tok_col_w}}  {tr.ticks_used:>5}  {tr.ops_executed:>3}  {prog_str}"
        )


def _print_price_comparison(prompt: str, results: list[GenerationResult]) -> None:
    print(f"\n=== Elastic Compute Summary for Prompt: {prompt!r} ===")
    print(
        f"  {'Price':>8}  {'Ops/Tok':>7}  {'Ticks':>6}  {'Progs':>5}  "
        f"{'KV B/tok':>8}  {'L / G / R / C':<26}  Continuation"
    )
    print("  " + "-" * 96)
    for res in results:
        dist_compact = (
            f"{res.op_shares['L']*100:4.1f}/{res.op_shares['G']*100:4.1f}/"
            f"{res.op_shares['R']*100:4.1f}/{res.op_shares['C']*100:4.1f}%"
        )
        cont = res.decoded_text[len(res.prompt) :].replace("\n", "\\n")
        if len(cont) > 42:
            cont = cont[:39] + "..."
        print(
            f"  {res.compute_price:>8.4f}  {res.avg_ops_per_tok:>7.2f}  "
            f"{res.avg_ticks_per_tok:>6.2f}  {res.unique_programs:>5}  "
            f"{res.kv_bytes_per_tok:>8.1f}  {dist_compact:<26}  {cont!r}"
        )

    low, high = results[0], results[-1]
    drop = low.avg_ops_per_tok - high.avg_ops_per_tok
    pct = (drop / low.avg_ops_per_tok * 100.0) if low.avg_ops_per_tok > 0 else 0.0
    print(
        f"  -> Elastic dial p={low.compute_price:.3f} (max quality) vs "
        f"p={high.compute_price:.3f} (fast budget): "
        f"{low.avg_ops_per_tok:.2f} -> {high.avg_ops_per_tok:.2f} ops/tok "
        f"({drop:+.2f} ops/tok, {pct:+.1f}% compute savings)"
    )


def _parse_prices(raw: str) -> list[float]:
    prices = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not prices:
        raise ValueError("--prices must specify at least one numeric compute_price")
    return sorted(prices)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CounterpointLM CLI generation demo & Neural VM execution-trace inspector."
    )
    p.add_argument(
        "--config",
        type=str,
        default="configs/counterpoint_v4_30m.yaml",
        help="Path to Counterpoint ExperimentConfig YAML.",
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default="runs/v4_30m_2000s/counterpoint.pt",
        help="Path to CounterpointLM checkpoint (.pt state_dict).",
    )
    p.add_argument(
        "--tokenizer",
        type=str,
        default="/home/dell/data/counterpoint/tokenizer.json",
        help="Path to HuggingFace tokenizers JSON file.",
    )
    p.add_argument(
        "--prompt",
        nargs="+",
        default=None,
        help="One or more input prompts (defaults to built-in diverse prompts).",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Number of tokens to generate per prompt/price.",
    )
    p.add_argument(
        "--prices",
        type=str,
        default="0.0,0.015,0.025",
        help="Comma-separated compute_price values to sweep (e.g. '0.0,0.015,0.025').",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 for greedy argmax).",
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling probability threshold when temperature > 0.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling when temperature > 0.",
    )
    p.add_argument(
        "--active-max-ticks",
        type=int,
        default=None,
        help="Optional test-time clock extrapolation tick budget.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: 'auto', 'cpu', or 'cuda'.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = _resolve_device(args.device)
    prices = _parse_prices(args.prices)
    prompts = args.prompt if args.prompt is not None else list(DEFAULT_PROMPTS)

    cfg = ExperimentConfig.from_yaml(args.config)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = CounterpointLM(cfg.counterpoint)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(_extract_state_dict(raw_ckpt), strict=True)
    model.to(device).eval()

    tokenizer = _TokenizerAdapter(Path(args.tokenizer), cfg.counterpoint.vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    kv_banks = cfg.counterpoint.operators.kv_write_ticks
    sampling_desc = (
        "greedy (temp=0.0)"
        if args.temperature <= 0.0
        else f"sample (temp={args.temperature}, top_p={args.top_p}, seed={args.seed})"
    )

    print("==========================================================================")
    print("CounterpointLM — Neural VM Autoregressive Demo & Execution Trace Inspector")
    print("==========================================================================")
    print(f"Config     : {args.config} ({cfg.name})")
    print(f"Checkpoint : {ckpt_path} ({n_params / 1e6:.2f}M params)")
    print(
        f"VM Arch    : max_ticks={cfg.counterpoint.max_ticks}, cores={cfg.counterpoint.num_cores}, "
        f"kv_write_ticks={list(kv_banks) if kv_banks else 'per-tick'}"
    )
    print(
        f"Runtime    : device={device}, max_new_tokens={args.max_new_tokens}, "
        f"{sampling_desc}, prices={prices}"
    )

    use_amp = device.type == "cuda" and cfg.train.dtype == "float16"

    for p_idx, prompt in enumerate(prompts):
        print("\n==========================================================================")
        print(f"Prompt [{p_idx + 1}/{len(prompts)}]: {prompt!r}")
        print("==========================================================================")
        per_price: list[GenerationResult] = []
        for price in prices:
            res = run_traced_generation(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                compute_price=price,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                device=device,
                active_max_ticks=args.active_max_ticks,
                use_amp=use_amp,
            )
            _print_result(res)
            per_price.append(res)

        if len(per_price) > 1:
            _print_price_comparison(prompt, per_price)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
