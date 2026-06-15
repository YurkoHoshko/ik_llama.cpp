#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

ggml_cgraph * llm_build_context::build_lfm2() {
    ggml_cgraph * gf = new_graph_custom();

    GGML_ASSERT(hparams.n_shortconv_l_cache > 1);

    const int64_t conv_kernel = hparams.n_shortconv_l_cache;
    const int64_t conv_state_cols = conv_kernel - 1;

    ggml_tensor * inpL        = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = n_tokens > 1 ? build_inp_out_ids() : nullptr;
    ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    ggml_tensor * KQ_mask_swa = hparams.n_swa > 0 ? build_inp_KQ_mask_swa() : nullptr;

    std::vector<llama_seq_id> token_seq_ids(batch.n_tokens, 0);
    const bool has_explicit_seq_info = batch.n_seq_id != nullptr && batch.seq_id != nullptr;
    for (int i = 0; i < batch.n_tokens; ++i) {
        if (has_explicit_seq_info) {
            GGML_ASSERT(batch.n_seq_id[i] > 0 && "lfm2 expects each token to belong to at least one sequence");
            GGML_ASSERT(batch.n_seq_id[i] == 1 && "lfm2 does not support multi-sequence tokens yet");
            token_seq_ids[i] = batch.seq_id[i][0];
        }
    }

    const llama_seq_id first_seq_id = token_seq_ids[0];
    const bool all_same_seq = std::all_of(token_seq_ids.begin(), token_seq_ids.end(),
            [first_seq_id](llama_seq_id s) { return s == first_seq_id; });

    bool has_unique_seq_ids = true;
    if (!all_same_seq) {
        std::unordered_set<llama_seq_id> seen;
        seen.reserve(token_seq_ids.size());
        for (llama_seq_id s : token_seq_ids) {
            if (!seen.insert(s).second) {
                has_unique_seq_ids = false;
                break;
            }
        }
    }

    lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
    cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
    ggml_set_input(lctx.inp_s_seq_qnext);

    const uint32_t qnext_state_slots = llama_kv_qnext_state_slots(kv_self);
    GGML_ASSERT(qnext_state_slots > 0);
    for (llama_seq_id s : token_seq_ids) {
        GGML_ASSERT(s >= 0);
        GGML_ASSERT((uint32_t) s < qnext_state_slots);
    }

    auto build_shortconv = [&](ggml_tensor * cur, int il, uint32_t state_seq_id, bool reset_state) -> ggml_tensor * {
        const llama_layer & layer = model.layers[il];

        GGML_ASSERT(layer.shortconv.in_proj);
        GGML_ASSERT(layer.shortconv.conv);
        GGML_ASSERT(layer.shortconv.out_proj);
        GGML_ASSERT(kv_self.s_l[il] != nullptr);

        ggml_tensor * bcx = llm_build_lora_mm(lctx, ctx0, layer.shortconv.in_proj, cur);
        cb(bcx, "shortconv_in_proj", il);

        GGML_ASSERT(bcx->ne[0] == 3*n_embd);
        ggml_tensor * b = ggml_view_2d(ctx0, bcx, n_embd, bcx->ne[1], bcx->nb[1], 0);
        ggml_tensor * c = ggml_view_2d(ctx0, bcx, n_embd, bcx->ne[1], bcx->nb[1], n_embd*ggml_element_size(bcx));
        ggml_tensor * x = ggml_view_2d(ctx0, bcx, n_embd, bcx->ne[1], bcx->nb[1], 2*n_embd*ggml_element_size(bcx));

        ggml_tensor * bx = ggml_mul(ctx0, b, x);
        cb(bx, "shortconv_bx", il);
        if (bx->type != GGML_TYPE_F32) {
            bx = ggml_cast(ctx0, bx, GGML_TYPE_F32);
            cb(bx, "shortconv_bx_f32", il);
        }

        ggml_tensor * state_slot = ggml_view_2d(ctx0, kv_self.s_l[il],
                conv_state_cols*n_embd, 1, kv_self.s_l[il]->nb[1],
                (size_t) state_seq_id * kv_self.s_l[il]->nb[1]);
        ggml_tensor * state_slot_2d = ggml_view_2d(ctx0, kv_self.s_l[il],
                conv_state_cols, n_embd, conv_state_cols*ggml_element_size(kv_self.s_l[il]),
                (size_t) state_seq_id * kv_self.s_l[il]->nb[1]);
        ggml_tensor * conv_state = ggml_reshape_3d(ctx0, state_slot, conv_state_cols, n_embd, 1);
        if (reset_state) {
            conv_state = ggml_scale(ctx0, conv_state, 0.0f);
            cb(conv_state, "shortconv_state_reset", il);
        }

        ggml_tensor * conv_raw = ggml_ssm_conv(ctx0, conv_state, bx, layer.shortconv.conv, lctx.inp_s_seq_qnext, nullptr);
        cb(conv_raw, "shortconv_conv_raw", il);

        ggml_tensor * new_state = ggml_view_2d(ctx0, conv_raw,
                conv_state_cols, n_embd,
                conv_kernel*ggml_element_size(conv_raw),
                (n_embd*cur->ne[1] + 1)*ggml_element_size(conv_raw));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_slot_2d));

        ggml_tensor * conv_out = ggml_view_2d(ctx0, conv_raw, n_embd, cur->ne[1],
                n_embd*ggml_element_size(conv_raw), 0);
        cb(conv_out, "shortconv_conv", il);

        ggml_tensor * y = ggml_mul(ctx0, c, conv_out);
        cb(y, "shortconv_gated", il);

        cur = llm_build_lora_mm(lctx, ctx0, layer.shortconv.out_proj, y);
        cb(cur, "shortconv_out_proj", il);

        return cur;
    };

    for (int il = 0; il < n_layer; ++il) {
        const llama_layer & layer = model.layers[il];
        const bool is_recurrent = hparams.is_recurrent(il);

        ggml_tensor * prev_cur = inpL;
        ggml_tensor * cur = llm_build_norm(ctx0, inpL, hparams, layer.attn_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "operator_norm", il);

        if (is_recurrent) {
            if (all_same_seq) {
                cur = build_shortconv(cur, il, (uint32_t) first_seq_id, batch.pos != nullptr && batch.pos[0] == 0);
            } else {
                GGML_ASSERT(has_unique_seq_ids && "lfm2 mixed-sequence batches require unique sequence IDs per token");
                ggml_tensor * out = nullptr;
                for (int64_t i = 0; i < batch.n_tokens; ++i) {
                    ggml_tensor * cur_i = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) i * cur->nb[1]);
                    const bool reset_state_i = batch.pos != nullptr && batch.pos[i] == 0;
                    ggml_tensor * out_i = build_shortconv(cur_i, il, (uint32_t) token_seq_ids[i], reset_state_i);
                    out = out == nullptr ? out_i : ggml_concat(ctx0, out, out_i, 1);
                }
                cur = out;
            }
        } else {
            const bool is_swa = hparams.swa_layers[il] && KQ_mask_swa != nullptr;
            const int64_t n_embd_head = hparams.n_embd_head_k(il);
            GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));

            cur = build_std_attention(gf, nullptr, cur, inp_pos, nullptr, nullptr,
                    is_swa ? KQ_mask_swa : KQ_mask,
                    nullptr, nullptr,
                    1.0f/sqrtf(float(n_embd_head)), 0.0f,
                    is_swa ? hparams.n_swa : 0,
                    il, true, false, false);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            prev_cur = ggml_get_rows(ctx0, prev_cur, inp_out_ids);
        }

        cur = ggml_add(ctx0, prev_cur, cur);
        cb(cur, "attn_or_shortconv_out", il);

        if (layer.ffn_gate_inp) {
            cur = llm_build_std_moe_ffn(ctx0, lctx, layer.ffn_norm, cur,
                    layer.ffn_gate_inp,  nullptr,
                    layer.ffn_up_exps,   nullptr,
                    layer.ffn_gate_exps, nullptr,
                    layer.ffn_down_exps, nullptr,
                    layer.ffn_exp_probs_b,
                    nullptr, nullptr,
                    nullptr, nullptr,
                    nullptr, nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, true, hparams.expert_weights_scale != 0.0f, hparams.expert_weights_scale,
                    (llm_expert_gating_func_type) hparams.expert_gating_func,
                    LLM_FFN_SILU, cb, il, gf, true,
                    layer.ffn_up_gate_exps);
        } else {
            cur = llm_build_ffn(ctx0, lctx, layer.ffn_norm, cur,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, true);
        }
        cb(cur, "ffn_out", il);

        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_output(lctx, ctx0, inpL, model.output, model.output_norm, cb);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
