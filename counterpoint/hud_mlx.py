"""Live Split-Pane Counterpoint Routing HUD & OpenAI-Compatible SSE Server for Apple Silicon (MLX).

Usage:
  # Live split-pane terminal HUD streaming tokens + real-time L/G/R/C operator traces:
  python3 -m counterpoint.hud_mlx --model-dir ./hf_instruct_v7 --prompt 'Write a Python function...'

  # OpenAI-compatible HTTP/1.1 SSE API server (/v1/chat/completions, /v1/models, /health):
  python3 -m counterpoint.hud_mlx --model-dir ./hf_instruct_v7 --serve --port 8080
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

try:
    from counterpoint.mlx_runtime import CounterpointMLXModel
except Exception:
    from mlx_runtime import CounterpointMLXModel

OP_COLORS = {
    "L": "\033[38;5;39mL\033[0m",   # Cyan-blue: LOCAL (GatedDeltaNet)
    "G": "\033[38;5;214mG\033[0m",  # Amber: GLOBAL (4-bank MQA)
    "R": "\033[38;5;177mR\033[0m",  # Violet: REFINE (SwiGLU)
    "C": "\033[38;5;46mC\033[0m",   # Green: COMMIT (early exit)
    "·": "\033[38;5;240m·\033[0m",  # Dim dot: skipped post-COMMIT tick!
}


def color_trace(tr: str) -> str:
    return "".join(OP_COLORS.get(ch, ch) for ch in tr)


def run_hud(args: argparse.Namespace) -> None:
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = CounterpointMLXModel(args.model_dir, quantize_bits=args.bits, group_size=64, dtype=mx.float16)
    load_s = time.perf_counter() - t_load
    wmb = model.weight_mb()

    prompt = args.prompt
    if args.chat:
        prompt_text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = prompt
    pids = tok.encode(prompt_text, add_special_tokens=False)

    # Warmup 2 tokens silently for accurate Metal timing
    if not args.no_warmup:
        for _ in model.stream_generate(pids[: min(len(pids), 8)], max_new_tokens=2, num_ticks=args.ticks, compute_price=args.price, loopcd_omega=args.loopcd):
            pass

    quant_lbl = f"INT{args.bits}" if args.bits else "FP16"
    print(f"\033[1;36m╭─ COUNTERPOINT-135M-MAX LIVE ROUTING HUD (Apple Silicon MLX · {quant_lbl} · {wmb['total_mb']:.1f} MB · load {load_s:.2f}s) ─╮\033[0m")
    print(
        f"\033[90m  K={args.ticks} ticks | compute_price={args.price:.3f} | LoopCD={args.loopcd:.2f} | "
        f"KV=1,024 B/tok (4-bank MQA) | "
        f"{OP_COLORS['L']}=GDN {OP_COLORS['G']}=4-Bank-MQA {OP_COLORS['R']}=SwiGLU {OP_COLORS['C']}=COMMIT {OP_COLORS['·']}=Skipped\033[0m\n"
    )
    print(f"\033[1mPROMPT:\033[0m {prompt}\n")

    records = []
    tot_ops = {"L": 0, "G": 0, "R": 0, "C": 0}
    t_start = time.perf_counter()
    streamed_text = ""

    for idx, (tid, dt_ms, meta) in enumerate(
        model.stream_generate(
            pids,
            max_new_tokens=args.max_tokens,
            num_ticks=args.ticks,
            compute_price=args.price,
            loopcd_omega=args.loopcd,
            eos_token_id=tok.eos_token_id,
        )
    ):
        piece = tok.decode([tid], skip_special_tokens=False)
        streamed_text += piece
        for k in ("L", "G", "R", "C"):
            tot_ops[k] += meta[k]
        tr = meta["trace"]
        active_ops = sum(1 for c in tr if c in "LGR")
        records.append({
            "idx": idx,
            "token": piece,
            "tid": tid,
            "trace": tr,
            "active_ops": active_ops,
            "ms": round(dt_ms, 2),
            "seq_len": meta["seq_len"],
        })
        if args.trace_stream:
            disp = repr(piece)[1:-1]
            print(
                f"  {idx+1:3d} │ {disp:<16s} │ [{color_trace(tr)}] │ {active_ops:2d}/{args.ticks} ops │ {dt_ms:5.2f} ms",
                flush=True,
            )
        else:
            sys.stdout.write(piece)
            sys.stdout.flush()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    n_tok = len(records)
    tps = n_tok / elapsed
    tot_all = max(sum(tot_ops.values()), 1)
    kv_kb = (records[-1]["seq_len"] if records else len(pids)) * 1024 / 1024.0
    print("\n\n\033[1;36m├─ LIVE TELEMETRY ──────────────────────────────────────────────────────────────────────────┤\033[0m")
    print(
        f"  Speed: \033[1;32m{tps:6.1f} tok/s\033[0m ({elapsed*1000/max(n_tok,1):.2f} ms/tok) | "
        f"Weights: \033[1m{wmb['total_mb']:.1f} MB\033[0m ({quant_lbl}) | "
        f"KV Cache: \033[1m{kv_kb:.1f} KB\033[0m (1,024 B/tok)"
    )
    print(
        f"  Routing: {OP_COLORS['L']}={100*tot_ops['L']/tot_all:4.1f}%  "
        f"{OP_COLORS['G']}={100*tot_ops['G']/tot_all:4.1f}%  "
        f"{OP_COLORS['R']}={100*tot_ops['R']/tot_all:4.1f}%  "
        f"{OP_COLORS['C']}={100*tot_ops['C']/tot_all:4.1f}%  "
        f"| Mean active ops/tok: {sum(r['active_ops'] for r in records)/max(n_tok,1):.2f}/{args.ticks}"
    )
    print("\033[1;36m╰───────────────────────────────────────────────────────────────────────────────────────────╯\033[0m")

    if args.save_trace:
        payload = {
            "model_dir": str(args.model_dir),
            "quant": quant_lbl,
            "weight_mb": wmb,
            "load_s": round(load_s, 3),
            "ticks": args.ticks,
            "price": args.price,
            "loopcd": args.loopcd,
            "prompt": prompt,
            "output": streamed_text,
            "tok_per_s": round(tps, 2),
            "ms_per_tok": round(elapsed * 1000 / max(n_tok, 1), 2),
            "op_counts": tot_ops,
            "records": records,
        }
        Path(args.save_trace).write_text(json.dumps(payload, indent=2))
        print(f"Saved trace JSON -> {args.save_trace}")


def run_server(args: argparse.Namespace) -> None:
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = CounterpointMLXModel(args.model_dir, quantize_bits=args.bits, group_size=64, dtype=mx.float16)
    wmb = model.weight_mb()
    model_id = Path(args.model_dir).name

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": model_id, "weights_mb": wmb, "kv_bytes_per_tok": 1024})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode())
            msgs = body.get("messages", [])
            max_toks = int(body.get("max_tokens", args.max_tokens))
            ticks = int(body.get("num_ticks", args.ticks))
            price = float(body.get("compute_price", args.price))
            loopcd = float(body.get("loopcd_omega", args.loopcd))
            stream = bool(body.get("stream", False))

            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            pids = tok.encode(prompt_text, add_special_tokens=False)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                for tid, _, meta in model.stream_generate(
                    pids, max_new_tokens=max_toks, num_ticks=ticks, compute_price=price, loopcd_omega=loopcd, eos_token_id=tok.eos_token_id
                ):
                    piece = tok.decode([tid], skip_special_tokens=True)
                    chunk = {
                        "id": "cp-stream",
                        "object": "chat.completion.chunk",
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        "counterpoint_trace": meta["trace"],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                t0 = time.perf_counter()
                out_ids = []
                for tid, _, _ in model.stream_generate(
                    pids, max_new_tokens=max_toks, num_ticks=ticks, compute_price=price, loopcd_omega=loopcd, eos_token_id=tok.eos_token_id
                ):
                    out_ids.append(tid)
                dt = max(time.perf_counter() - t0, 1e-6)
                text = tok.decode(out_ids, skip_special_tokens=True)
                self._json(200, {
                    "id": "cp-chat",
                    "object": "chat.completion",
                    "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(pids), "completion_tokens": len(out_ids), "tok_per_s": round(len(out_ids) / dt, 1)},
                })

        def log_message(self, fmt: str, *a) -> None:
            return

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Counterpoint MLX OpenAI API serving {model_id} ({wmb['total_mb']:.1f} MB INT{args.bits}) on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterpoint-135M-Max Apple Silicon MLX Live Routing HUD & OpenAI Server")
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--bits", type=int, default=4, choices=[0, 4, 8])
    ap.add_argument("--ticks", type=int, default=16)
    ap.add_argument("--price", type=float, default=0.0)
    ap.add_argument("--loopcd", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--prompt", type=str, default='Write a Python function to check if an integer n is prime:\n```python\ndef is_prime(n: int) -> bool:\n')
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--trace-stream", action="store_true", help="Print per-token colored L/G/R/C routing traces")
    ap.add_argument("--save-trace", type=str, default=None, help="Save structured JSON trace for HUD visualization")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--serve", action="store_true", help="Run OpenAI-compatible HTTP SSE server")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    if args.serve:
        run_server(args)
    else:
        run_hud(args)


if __name__ == "__main__":
    main()
