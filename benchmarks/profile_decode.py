"""Quick decode step profiler: times individual kernel groups within a graph replay.

Usage: python benchmarks/profile_decode.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

@torch.inference_mode()
def profile():
    from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig

    cfg = PagedRuntimeConfig(
        model_id="Qwen/Qwen3-8B-FP8",
        kv_dtype="fp8",
        max_concurrent_seqs=88,
        cuda_graph_batch_size=88,
        block_size=10240,
        gpu_memory_utilization=0.90,
        enable_prefix_cache=False,
        continuous_batching=True,
    )
    rt = PagedRuntime(cfg)
    rt.load()

    # Get the B=88 graph and static tensors
    B = 88
    g, s_tids, s_pos, s_ctx, s_bt, s_tok2seq, s_out = rt._graphs[B]

    # Set up realistic decode state: all slots at context ~6500
    s_tids.fill_(1)  # any valid token
    s_pos.fill_(6500)
    s_ctx.fill_(6501)
    # Block tables point to valid blocks
    dummy = rt._dummy_block_id
    s_bt.fill_(dummy)
    for i in range(B):
        s_bt[i, 0] = i  # each seq in its own block

    # Update FA3 meta
    fa3_meta = rt._fa3_decode_meta_dict.get(B)
    if fa3_meta is not None:
        from inference.kernels.flash_attn import update_fa3_decode_meta
        _, _, _, _, sched_buf, max_sl_k = fa3_meta
        m = rt.model
        update_fa3_decode_meta(
            sched_buf, s_ctx, max_sl_k,
            m.num_attention_heads, m.num_kv_heads, m.head_dim,
            cfg.block_size,
        )

    torch.cuda.synchronize()

    # Warm up graph replay
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    # Time graph replay
    N_REPS = 100
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(N_REPS):
        g.replay()
    end_event.record()
    torch.cuda.synchronize()

    total_ms = start_event.elapsed_time(end_event)
    per_replay_ms = total_ms / N_REPS
    print(f"\n{'='*60}")
    print(f"CUDA graph replay (B={B}, ctx=6500): {per_replay_ms:.3f} ms")
    print(f"Tokens per replay: {B}")
    print(f"Effective output tok/s: {B / (per_replay_ms / 1000):.0f}")
    print(f"{'='*60}\n")

    # Now time individual components via eager execution (no graph)
    # This gives relative breakdown even though absolute times may differ
    print("Per-layer breakdown (eager, layer 0 only, B=88, ctx=6500):")
    print("-" * 60)

    model = rt.model
    layer = model.layers[0]
    kv_cache = rt.kv_cache

    # Prepare inputs
    hidden = torch.randn(B, model.hidden_size, dtype=torch.bfloat16, device="cuda")
    write_pos = torch.full((B,), 6500, dtype=torch.int64, device="cuda")
    ctx_after = torch.full((B,), 6501, dtype=torch.int32, device="cuda")
    block_tables = torch.zeros(B, 1, dtype=torch.int32, device="cuda")
    for i in range(B):
        block_tables[i, 0] = i
    tok2seq = torch.arange(B, dtype=torch.int32, device="cuda")
    write_pos_i32 = write_pos.to(torch.int32)
    rope_cs = getattr(model, '_rope_cos_sin_cache', None)

    fa3_meta_val = getattr(model, '_fa3_decode_meta', None)

    from inference.kernels.fp8_gemm import (
        rms_norm_quant_fp8, add_rms_norm_quant_fp8,
        per_token_quant_fp8_e8m0_decode, fp8_linear_preq_dg,
        silu_mul_quant_fp8_decode, _DG_E8M0,
    )
    from inference.kernels.flash_attn import fa3_paged_decode_fp8
    from inference.models.qwen_paged import qk_norm_rope_split_cast_fp8_write_kv

    # Warmup eager
    for _ in range(5):
        layer.forward_decode_only(
            hidden, write_pos, ctx_after, block_tables, tok2seq,
            kv_cache, 0, fa3_decode_meta=fa3_meta_val,
            rope_cos_sin=rope_cs, write_positions_i32=write_pos_i32,
        )
    torch.cuda.synchronize()

    def time_op(name, func, n=50):
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            func()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / n
        print(f"  {name:45s}: {ms*1000:8.1f} µs")
        return ms

    # Individual kernel timings
    # 1. RMS norm + quant
    time_op("rms_norm_quant_fp8",
            lambda: rms_norm_quant_fp8(hidden, layer.input_layernorm_weight, layer.rms_norm_eps))

    # 2. QKV GEMM (DeepGEMM)
    h_q, h_sc = rms_norm_quant_fp8(hidden, layer.input_layernorm_weight, layer.rms_norm_eps)
    time_op("QKV GEMM (DeepGEMM)",
            lambda: fp8_linear_preq_dg(h_q, h_sc, layer.qkv_weight, layer.qkv_dg_scale))

    # 3. QK norm + RoPE + split + fp8 + KV write
    qkv = fp8_linear_preq_dg(h_q, h_sc, layer.qkv_weight, layer.qkv_dg_scale)
    q_size = model.num_attention_heads * model.head_dim
    kv_size = model.num_kv_heads * model.head_dim
    time_op("qk_norm_rope_split_cast_fp8_write_kv",
            lambda: qk_norm_rope_split_cast_fp8_write_kv(
                qkv, layer.q_norm_weight, layer.k_norm_weight,
                rope_cs, write_pos, q_size, kv_size, layer.rms_norm_eps,
                model.num_attention_heads, model.num_kv_heads, model.head_dim,
                kv_cache.key_cache[0], kv_cache.val_cache[0],
                block_tables, kv_cache.block_size))

    # 4. FA3 attention
    q_flat = qk_norm_rope_split_cast_fp8_write_kv(
        qkv, layer.q_norm_weight, layer.k_norm_weight,
        rope_cs, write_pos, q_size, kv_size, layer.rms_norm_eps,
        model.num_attention_heads, model.num_kv_heads, model.head_dim,
        kv_cache.key_cache[0], kv_cache.val_cache[0],
        block_tables, kv_cache.block_size)
    q = q_flat.view(B, model.num_attention_heads, model.head_dim)
    if fa3_meta_val is not None:
        cu_q, q_ds, k_ds, v_ds, sched, max_sl_k = fa3_meta_val
        time_op("FA3 attention (ctx=6500)",
                lambda: fa3_paged_decode_fp8(
                    q, kv_cache.key_cache[0], kv_cache.val_cache[0],
                    block_tables, cu_q, ctx_after,
                    q_ds, k_ds, v_ds, sched, 1.0/(model.head_dim**0.5), max_sl_k))

    # 5. O-proj quant + GEMM
    attn_out = fa3_paged_decode_fp8(
        q, kv_cache.key_cache[0], kv_cache.val_cache[0],
        block_tables, cu_q, ctx_after,
        q_ds, k_ds, v_ds, sched, 1.0/(model.head_dim**0.5), max_sl_k)
    attn_out_2d = attn_out.contiguous().view(B, model.num_attention_heads * model.head_dim)
    time_op("per_token_quant_fp8_e8m0_decode (O-proj)",
            lambda: per_token_quant_fp8_e8m0_decode(attn_out_2d))
    time_op("O-proj GEMM (DeepGEMM)",
            lambda: fp8_linear_preq_dg(*per_token_quant_fp8_e8m0_decode(attn_out_2d),
                                       layer.o_proj_weight, layer.o_proj_dg_scale))

    # 6. Post-attn norm + quant
    o_out = fp8_linear_preq_dg(*per_token_quant_fp8_e8m0_decode(attn_out_2d),
                                layer.o_proj_weight, layer.o_proj_dg_scale)
    time_op("add_rms_norm_quant_fp8 (post-attn)",
            lambda: add_rms_norm_quant_fp8(o_out, hidden, layer.post_attn_layernorm_weight, layer.rms_norm_eps))

    # 7. gate_up GEMM
    gate_q, gate_sc = add_rms_norm_quant_fp8(o_out, hidden, layer.post_attn_layernorm_weight, layer.rms_norm_eps)
    time_op("gate_up GEMM (DeepGEMM)",
            lambda: fp8_linear_preq_dg(gate_q, gate_sc, layer.gate_up_weight, layer.gate_up_dg_scale))

    # 8. silu_mul_quant
    gate_up = fp8_linear_preq_dg(gate_q, gate_sc, layer.gate_up_weight, layer.gate_up_dg_scale)
    time_op("silu_mul_quant_fp8_decode",
            lambda: silu_mul_quant_fp8_decode(gate_up, use_e8m0=_DG_E8M0))

    # 9. down_proj GEMM
    act_q, act_sc = silu_mul_quant_fp8_decode(gate_up, use_e8m0=_DG_E8M0)
    time_op("down_proj GEMM (DeepGEMM)",
            lambda: fp8_linear_preq_dg(act_q, act_sc, layer.down_proj_weight, layer.down_proj_dg_scale))

    # FlashInfer decode comparison
    print("\n" + "-" * 60)
    print("FlashInfer decode comparison (B=88, ctx=6500):")
    print("-" * 60)

    try:
        import flashinfer as fi
        from inference.kernels.flash_attn import _block_tables_to_csr
        import math

        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        indptr, indices, last_page = _block_tables_to_csr(
            block_tables, ctx_after, kv_cache.block_size)

        # Test 1: fp8 Q (matches FA3 path — fused kernel outputs fp8 Q)
        fi_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
        try:
            fi_wrapper.plan(
                indptr, indices, last_page,
                num_qo_heads=model.num_attention_heads,
                num_kv_heads=model.num_kv_heads,
                head_dim=model.head_dim,
                page_size=kv_cache.block_size,
                sm_scale=1.0 / math.sqrt(model.head_dim),
                q_data_type=torch.float8_e4m3fn,
                kv_data_type=torch.float8_e4m3fn,
            )
            for _ in range(5):
                fi_wrapper.run(q, (kv_cache.key_cache[0], kv_cache.val_cache[0]))
            torch.cuda.synchronize()
            time_op("FlashInfer decode fp8 Q (ctx=6500)",
                    lambda: fi_wrapper.run(q, (kv_cache.key_cache[0], kv_cache.val_cache[0])))
        except Exception as e:
            print(f"  FlashInfer fp8 Q error: {e}")

        # Test 2: bf16 Q
        q_bf16 = q.to(torch.bfloat16)
        fi_wrapper2 = fi.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
        fi_wrapper2.plan(
            indptr, indices, last_page,
            num_qo_heads=model.num_attention_heads,
            num_kv_heads=model.num_kv_heads,
            head_dim=model.head_dim,
            page_size=kv_cache.block_size,
            sm_scale=1.0 / math.sqrt(model.head_dim),
            q_data_type=torch.bfloat16,
            kv_data_type=torch.float8_e4m3fn,
        )
        for _ in range(5):
            fi_wrapper2.run(q_bf16, (kv_cache.key_cache[0], kv_cache.val_cache[0]))
        torch.cuda.synchronize()
        time_op("FlashInfer decode bf16 Q (ctx=6500)",
                lambda: fi_wrapper2.run(q_bf16, (kv_cache.key_cache[0], kv_cache.val_cache[0])))

        # Time plan() overhead
        time_op("FlashInfer plan() overhead",
                lambda: fi_wrapper2.plan(
                    indptr, indices, last_page,
                    num_qo_heads=model.num_attention_heads,
                    num_kv_heads=model.num_kv_heads,
                    head_dim=model.head_dim,
                    page_size=kv_cache.block_size,
                    sm_scale=1.0 / math.sqrt(model.head_dim),
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.float8_e4m3fn,
                ))
    except ImportError:
        print("  FlashInfer not available — skipping")
    except Exception as e:
        print(f"  FlashInfer error: {e}")

    print(f"\n{'='*60}")
    print("Note: Eager timings include sync overhead. Graph replay")
    print("avoids launch overhead, so actual step is faster.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    profile()
