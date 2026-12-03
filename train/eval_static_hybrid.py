"""Train & evaluate the 3rd control arm: matched-param, matched-KV Static GDN-Hybrid.

Runs on the EXACT same seed, token ordinals, optimizer, LR schedule, and 64-batch
disjoint holdout as `runs/v3_30m_2000s/results.json`, then computes 3-way paired
bootstrap 95% CIs (Counterpoint v3 vs Static GDN-Hybrid vs 6L Modern Transformer).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from counterpoint import ExperimentConfig, StaticHybridConfig, StaticHybridLM
from counterpoint.nn import count_parameters
from train.benchmark import evaluate_holdout, paired_bootstrap_ci, train_model
from train.data import Uint16TokenDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="3-way Static GDN-Hybrid control benchmark")
    parser.add_argument("--config", type=str, default="configs/counterpoint_v3_30m.yaml")
    parser.add_argument("--v3-results", type=str, default="runs/v3_30m_2000s/results.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3_30m_2000s")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = Uint16TokenDataset(cfg.train.data_path, start_token=0, end_token=10_000_000)
    val_data = Uint16TokenDataset(cfg.train.data_path, start_token=10_500_000, end_token=12_500_000)

    # Exact parameter parity (~29.04M) & exact KV parity (2 MQA layers = 512 B/tok) with Counterpoint v3
    sh_cfg = StaticHybridConfig(
        vocab_size=cfg.counterpoint.vocab_size,
        d_model=cfg.counterpoint.d_model,
        n_layers=cfg.control.n_layers,
        attn_layers=(1, 4),
        max_seq_len=cfg.counterpoint.max_seq_len,
        tie_embeddings=cfg.counterpoint.tie_embeddings,
        local_heads=cfg.counterpoint.operators.local_heads,
        local_key_head_dim=cfg.counterpoint.operators.local_key_head_dim,
        local_value_head_dim=64,
        local_conv_kernel=cfg.counterpoint.operators.local_conv_kernel,
        local_alpha_bias=cfg.counterpoint.operators.local_alpha_bias,
        local_beta_bias=cfg.counterpoint.operators.local_beta_bias,
        local_chunk_size=cfg.counterpoint.operators.local_chunk_size,
        use_triton_wy=True,
        num_heads=cfg.counterpoint.operators.num_heads,
        num_kv_heads=cfg.counterpoint.operators.num_kv_heads,
        head_dim=cfg.counterpoint.operators.head_dim,
        rope_theta=cfg.counterpoint.operators.rope_theta,
        global_output_gate=True,
        ffn_hidden_dim=704,
        rms_eps=cfg.counterpoint.operators.rms_eps,
        dropout=0.0,
    )
    sh_model = StaticHybridLM(sh_cfg)
    sh_params = count_parameters(sh_model)
    print(f"=== Static GDN-Hybrid Control (4 GDN + 2 MQA + 6 SwiGLU) | params: {sh_params:,} ===", flush=True)

    sh_train = train_model("static_hybrid", sh_model, train_data, cfg, device)
    sh_eval = evaluate_holdout(sh_model, val_data, cfg, device)
    torch.save(sh_model.state_dict(), out_dir / "static_hybrid.pt")

    v3 = json.loads(Path(args.v3_results).read_text(encoding="utf-8"))
    cp_eval = v3["counterpoint"]["eval"]
    tfm_eval = v3["transformer"]["eval"]

    cp_minus_sh = paired_bootstrap_ci(cp_eval["batch_nlls"], sh_eval["batch_nlls"])
    sh_minus_tfm = paired_bootstrap_ci(sh_eval["batch_nlls"], tfm_eval["batch_nlls"])
    cp_minus_tfm = v3["paired_cp_minus_tfm"]

    report = {
        "static_hybrid_config": sh_cfg.__dict__,
        "static_hybrid": {"train": sh_train, "eval": sh_eval},
        "three_way_paired": {
            "cp_minus_static_hybrid": cp_minus_sh,
            "static_hybrid_minus_transformer": sh_minus_tfm,
            "cp_minus_transformer": cp_minus_tfm,
        },
    }
    (out_dir / "three_way_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ 3-WAY PAIRED RESULTS (262,144 fresh tokens) ================")
    print(f"Counterpoint v3 (29.04M, 512 B KV, 7.6 ops) : NLL {cp_eval['mean_nll']:.4f} (PPL {cp_eval['ppl']:.2f})")
    print(f"Static GDN-Hyb  (29.04M, 512 B KV, 12  ops) : NLL {sh_eval['mean_nll']:.4f} (PPL {sh_eval['ppl']:.2f})")
    print(f"6L Transformer  (29.05M, 4608 B KV, 12 ops) : NLL {tfm_eval['mean_nll']:.4f} (PPL {tfm_eval['ppl']:.2f})")
    print(f"CP - StaticHybrid : {cp_minus_sh['mean_diff']:+.4f}  95% CI [{cp_minus_sh['ci95'][0]:+.4f}, {cp_minus_sh['ci95'][1]:+.4f}]")
    print(f"StaticHybrid - TFM: {sh_minus_tfm['mean_diff']:+.4f}  95% CI [{sh_minus_tfm['ci95'][0]:+.4f}, {sh_minus_tfm['ci95'][1]:+.4f}]")
    print(f"CP - TFM          : {cp_minus_tfm['mean_diff']:+.4f}  95% CI [{cp_minus_tfm['ci95'][0]:+.4f}, {cp_minus_tfm['ci95'][1]:+.4f}]")
    print(f"StaticHybrid train: {sh_train['median_step_ms']:.1f} ms/step | prefill: {sh_eval['median_prefill_ms']:.2f} ms | KV: {sh_eval['decode_bench']['kv_bytes_per_token']:.0f} B/tok")
    print("=============================================================================\n", flush=True)


if __name__ == "__main__":
    main()
