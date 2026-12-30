"""Per-query partials, adapted from slime glm5/ops/tilelang_sparse_mla_bwd.py."""

# ruff: noqa
# Adapt from https://github.com/tile-ai/tilelang/blob/4ff81c7d40803d269569e157e847623e84553f78/examples/deepseek_v32/sparse_mla_bwd.py
import tilelang

from tilelang import language as T


@tilelang.jit(
    out_idx=[-2],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
    },
)
def private_bwd(
    H,
    D,
    D_tail,
    topk,
    kv_group=1,
    sm_scale=None,
    is_causal=True,
    skip_empty=True,
    atomic=False,
    block_size=32,
    num_stages=0,
    threads=128,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    assert is_causal == True, "non-casual is not supported now"
    assert topk % block_size == 0, "otherwise will load some index=0 thus causing wrong kv to be loaded"
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    assert indices_dtype == T.int32

    if sm_scale is None:
        sm_scale = (D + D_tail) ** (-0.5)
    sm_scale_mul_reciprocal_log2 = sm_scale * 1.44269504  # log2(e)

    B = 1  # The public wrapper accepts unbatched packed tokens.
    S = T.dynamic("seq_len")
    S_kv = T.dynamic("seq_len_kv")
    H_kv = H // kv_group
    q_shape = [B, S, H, D + D_tail]
    k_shape = [B, S_kv, kv_group, D + D_tail]
    o_shape = [B, S, H, D]
    indices_shape = [B, S, kv_group, topk]
    delta_shape = [B, S, H]
    lse_shape = [B, S, H]
    assert indices_dtype == T.int32
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32

    assert kv_group == 1 and H == 64 and D == 512 and D_tail == 64
    H = H_kv
    padded_H = max(tilelang.math.next_power_of_2(H_kv), 16)
    block_H = min(64, padded_H)
    assert padded_H % block_H == 0
    NH = padded_H // block_H
    BS = block_size
    NS = tilelang.cdiv(topk, block_size)

    split_store = 2

    planes = 1 if atomic else S

    @T.prim_func
    def sparse_mla_bwd_kernel(
        Q: T.Tensor(q_shape, dtype),
        KV: T.Tensor(k_shape, dtype),
        dO: T.Tensor(o_shape, dtype),
        Indices: T.Tensor(indices_shape, indices_dtype),
        Lse: T.Tensor(lse_shape, accum_dtype),
        Delta: T.Tensor(delta_shape, accum_dtype),
        Active: T.Tensor([S, NS], T.int32),
        dQ: T.Tensor(q_shape, dtype),
        Partial: T.Tensor([planes, S_kv, D + D_tail], accum_dtype),
    ):
        with T.Kernel(S, B, kv_group * NH, threads=threads) as (s_i, by, bz):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            Q_tail_shared = T.alloc_shared([block_H, D_tail], dtype)
            KV_shared = T.alloc_shared([BS, D], dtype)
            KV_tail_shared = T.alloc_shared([BS, D_tail], dtype)
            dO_shared = T.alloc_shared([block_H, D], dtype)
            mask = T.alloc_fragment([BS], "bool")

            P_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dP_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dQ_shared = T.alloc_shared([block_H, D], dtype)
            dQ_tail_shared = T.alloc_shared([block_H, D_tail], dtype)

            acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dq = T.alloc_fragment([block_H, D], accum_dtype)
            acc_dq_tail = T.alloc_fragment([block_H, D_tail], accum_dtype)
            acc_dkv = T.alloc_fragment([BS, D], accum_dtype)
            acc_dkv_tail = T.alloc_fragment([BS, D_tail], accum_dtype)
            acc_dkv_shared = T.alloc_shared([BS // split_store, D], accum_dtype)
            acc_dkv_tail_shared = T.alloc_shared([BS // split_store, D_tail], accum_dtype)

            # max_kv_i = s_i

            T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, :D], Q_shared)
            T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, D:], Q_tail_shared)
            T.copy(dO[by, s_i, bz * block_H : (bz + 1) * block_H, :D], dO_shared)

            T.clear(acc_dq)
            T.clear(acc_dq_tail)

            # Process each block of indices
            for i_i in T.Pipelined(NS, num_stages=num_stages):
                if not skip_empty or Active[s_i, i_i] != 0:
                    # Check which indices are valid
                    for bi_i in T.Parallel(BS):
                        # Changed here for thd
                        mask[bi_i] = Indices[by, s_i, bz // NH, i_i * BS + bi_i] != -1

                    # Compute attention scores
                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_p[h_i, bi_i] = T.if_then_else(mask[bi_i], 0, -T.infinity(acc_p.dtype))

                    # Load KV, V for this block of indices
                    for bi_i, d_i in T.Parallel(BS, D):
                        KV_shared[bi_i, d_i] = KV[
                            by, T.max(Indices[by, s_i, bz // NH, i_i * BS + bi_i], 0), bz // NH, d_i
                        ]

                    T.gemm(Q_shared, KV_shared, acc_p, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)

                    for bi_i, d_i in T.Parallel(BS, D_tail):
                        KV_tail_shared[bi_i, d_i] = KV[
                            by, T.max(Indices[by, s_i, bz // NH, i_i * BS + bi_i], 0), bz // NH, D + d_i
                        ]
                    T.gemm(
                        Q_tail_shared, KV_tail_shared, acc_p, transpose_B=True, policy=T.GemmWarpPolicy.FullCol
                    )

                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_p[h_i, bi_i] = T.exp2(
                            acc_p[h_i, bi_i] * sm_scale_mul_reciprocal_log2 - Lse[by, s_i, bz * block_H + h_i]
                        )

                    T.copy(acc_p, P_shared_cast)

                    T.gemm(
                        dO_shared,
                        KV_shared,
                        acc_dp,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )

                    for h_i, bi_i in T.Parallel(block_H, BS):
                        acc_dp[h_i, bi_i] = (
                            acc_p[h_i, bi_i]
                            * (acc_dp[h_i, bi_i] - Delta[by, s_i, bz * block_H + h_i])
                            * sm_scale
                        )

                    T.copy(acc_dp, dP_shared_cast)
                    T.gemm(dP_shared_cast, KV_shared, acc_dq, policy=T.GemmWarpPolicy.FullCol)
                    T.gemm(dP_shared_cast, KV_tail_shared, acc_dq_tail, policy=T.GemmWarpPolicy.FullCol)

                    T.gemm(
                        dP_shared_cast,
                        Q_shared,
                        acc_dkv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    T.gemm(P_shared_cast, dO_shared, acc_dkv, transpose_A=True, policy=T.GemmWarpPolicy.FullCol)

                    T.clear(acc_dkv_tail)
                    T.gemm(
                        dP_shared_cast,
                        Q_tail_shared,
                        acc_dkv_tail,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )

                    for s in range(split_store):
                        for bi_i, d_i in T.Parallel(BS, D):
                            if bi_i < BS // split_store:
                                acc_dkv_shared[bi_i, d_i] = acc_dkv[bi_i + s * (BS // split_store), d_i]

                        for bi_i, d_i in T.Parallel(BS, D_tail):
                            if bi_i < BS // split_store:
                                acc_dkv_tail_shared[bi_i, d_i] = acc_dkv_tail[
                                    bi_i + s * (BS // split_store), d_i
                                ]

                        if atomic:
                            # Matched control: same masking and math, original global atomics.
                            for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                                j = Indices[by, s_i, 0, i_i * BS + bi_i + s * (BS // split_store)]
                                if j >= 0:
                                    T.atomic_addx4(Partial[0, j, d_i * 4], acc_dkv_shared[bi_i, d_i * 4])
                            for bi_i, d_i in T.Parallel(BS // split_store, D_tail // 4):
                                j = Indices[by, s_i, 0, i_i * BS + bi_i + s * (BS // split_store)]
                                if j >= 0:
                                    T.atomic_addx4(
                                        Partial[0, j, D + d_i * 4], acc_dkv_tail_shared[bi_i, d_i * 4]
                                    )
                        else:
                            # A query owns a private FP32 plane. In GLM5-next each valid
                            # KV index occurs at most once in a query (pools + disjoint tail).
                            for bi_i, d_i in T.Parallel(BS // split_store, D):
                                j = Indices[by, s_i, 0, i_i * BS + bi_i + s * (BS // split_store)]
                                if j >= 0:
                                    Partial[s_i, j, d_i] = acc_dkv_shared[bi_i, d_i]
                            for bi_i, d_i in T.Parallel(BS // split_store, D_tail):
                                j = Indices[by, s_i, 0, i_i * BS + bi_i + s * (BS // split_store)]
                                if j >= 0:
                                    Partial[s_i, j, D + d_i] = acc_dkv_tail_shared[bi_i, d_i]

            # Store the accumulated dQ
            T.copy(acc_dq, dQ_shared)
            T.copy(acc_dq_tail, dQ_tail_shared)

            T.copy(dQ_shared, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, :D])
            T.copy(dQ_tail_shared, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, D:])

    return sparse_mla_bwd_kernel
