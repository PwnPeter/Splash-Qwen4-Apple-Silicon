// A prompt's attention through block lists on GPUs without neural accelerators: each row multiplies the blocks that it
// attends itself, where the tile of sparse_attention_tile.h multiplies every row by the blocks of all.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// A step's blocks lie in the stage for all rows. A row's query heads are the rows of an 8 x 8 product and two of its
// blocks the other side: a row's two simdgroups take turns at its products with the keys, then half of the values'
// dimensions each. The statistics and partials are the tile's.
template <uint KVHeads, uint Group, uint HeadDim> struct SplashSparseRows {
  static constexpr constant uint Rows = SPLASH_ATTENTION_LIST_ROWS, Halves = 2, D = HeadDim;
  static constexpr constant uint Blocks = SplashSparseStep<SplashKvNvfp4, Group>::Blocks;
  static constexpr constant uint Tokens = Blocks * SplashSparseBlockTokens, Pairs = Blocks / 2;
  static_assert(Group == 8 && 2 * SplashSparseBlockTokens == 8, "a row's heads by two blocks are an 8 x 8 product");
  static_assert(Rows * Halves * 32 == 256, "a threadgroup is each row's simdgroups");

  struct Scratch {
    uint entries[Blocks];
    device const uchar *key_rows[Blocks];
    device const uchar *key_scale_rows[Blocks];
    alignas(16) bfloat stage[Tokens * D];
    alignas(16) float2 scores[Rows][Pairs][32];
  };

  // The blocks of a step that a row attends, a slot each four bits, and the tokens it sees of each, a bit each four.
  struct Own {
    uint count, slots, allowed;
  };
  static Own own_blocks(threadgroup const uint *entries, uint row, uint causal_end) {
    Own own = {0, 0, 0};
#pragma clang loop unroll(full)
    for (uint slot = 0; slot < Blocks; ++slot) {
      const uint entry = entries[slot];
      if (entry == SplashSparseNoEntry || !(entry >> row & 1u)) continue;
      const uint first = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * SplashSparseBlockTokens;
      const uint seen = causal_end > first ? min(causal_end - first, SplashSparseBlockTokens) : 0;
      own.slots |= slot << 4 * own.count;
      own.allowed |= ((1u << seen) - 1u) << 4 * own.count;
      ++own.count;
    }
    // The odd block's pair is itself, unseen.
    if (own.count % 2) own.slots |= (own.slots >> 4 * (own.count - 1) & 15u) << 4 * own.count;
    return own;
  }
  // The stage's row of token `token` of the row's pair `pair`.
  static uint staged_token(Own own, uint pair, uint token) {
    return (own.slots >> 4 * (2 * pair + token / SplashSparseBlockTokens) & 15u) * SplashSparseBlockTokens +
           token % SplashSparseBlockTokens;
  }

  static void load_step(threadgroup Scratch &scratch, device const SplashKvPage *page_table,
                        thread const SplashKvAddressing<KVHeads, HeadDim, SplashKvNvfp4> &addressing,
                        device const uint *list, uint index, uint end, uint history, uint slot) {
    using Bytes = SplashKvPageBytes<KVHeads, HeadDim, SplashKvNvfp4>;
    constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
    uint entry = SplashSparseNoEntry;
    if (index < end) entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | ((1u << Rows) - 1u);
    const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
    if (block >= history) entry = SplashSparseNoEntry;
    scratch.entries[slot] = entry;
    if (entry == SplashSparseNoEntry) {
      scratch.key_rows[slot] = scratch.key_scale_rows[slot] = nullptr;
      return;
    }
    const SplashKvPageTensors<SplashKvNvfp4> tensors = addressing.page(page_table[block / PageBlocks]);
    const ulong token = block % PageBlocks * SplashSparseBlockTokens;
    scratch.key_rows[slot] = tensors.keys + token * Bytes::TokenData;
    scratch.key_scale_rows[slot] = tensors.key_scales + token * Bytes::TokenScale;
  }

  static void run(device const bfloat *queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
                  uint first_position, uint first_row, uint active_rows, device const uint *list, uint count,
                  uint splits, uint split, device float *partials, device float *statistics, ulong slot,
                  threadgroup Scratch &scratch, uint tid) {
    const uint per_split = splash_sparse_split_entries(count, splits), begin = split * per_split;
    if (begin >= count) return;
    const uint end = min(count, begin + per_split);
    const uint history = splash_sparse_history_blocks(first_position, active_rows);
    const uint row = tid / 32 / Halves, half_index = tid / 32 % Halves, lane = tid % 32;
    // Rows past the active ones repeat the last, whose sums no one reads.
    const uint active = min(row, active_rows - 1);
    const sgmatrix::Lane at = sgmatrix::lane_map(lane);
    const SplashKvAddressing<KVHeads, HeadDim, SplashKvNvfp4> addressing(kv, kv_head);
    constexpr uint Steps = D / 8, HalfSteps = Steps / Halves;
    device const bfloat *query = queries + (active * Group + at.fm) * D + at.fn;
    float2 sums[HalfSteps] = {};
    float row_max = -INFINITY, row_sum = 0.0f;
    if (tid < Blocks) load_step(scratch, page_table, addressing, list, begin + tid, end, history, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = begin; step < end; step += Blocks) {
      splash_sparse_gather_nvfp4<KVHeads, HeadDim, Tokens>(scratch.stage, scratch.key_rows, scratch.key_scale_rows, 0,
                                                           0, tid);
      const Own own = own_blocks(scratch.entries, active, first_position + active + 1);
      const uint pairs = (own.count + 1) / 2;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint pair = half_index; pair < pairs; pair += Halves) {
        threadgroup const bfloat *keys = scratch.stage + staged_token(own, pair, at.fn) * D + at.fm;
        float2 score = 0.0f;
#pragma clang loop unroll(full)
        for (uint k = 0; k < Steps; ++k)
          sgmatrix::mma_acc<bfloat>(score, *reinterpret_cast<device const bfloat2 *>(query + 8 * k),
                                    bfloat2(keys[8 * k], keys[D + 8 * k]));
        scratch.scores[row][pair][lane] = score;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // The scores no longer read the keys, so the values may take their place.
      splash_sparse_gather_nvfp4<KVHeads, HeadDim, Tokens>(
          scratch.stage, scratch.key_rows, scratch.key_scale_rows, addressing.values_offset,
          addressing.value_scales_offset - addressing.key_scales_offset, tid);
      float2 weights[Pairs];
      float largest = -INFINITY;
#pragma clang loop unroll(full)
      for (uint pair = 0; pair < Pairs; ++pair) {
        const uint seen = pair < pairs ? own.allowed >> (8 * pair + at.fn) & 3u : 0u;
        const float2 score = seen ? scratch.scores[row][pair][lane] * splash_attention_scale<HeadDim>() : 0.0f;
        weights[pair] = select(float2(-INFINITY), score, bool2(seen & 1u, seen & 2u));
        largest = max(largest, max(weights[pair].x, weights[pair].y));
      }
      // The four lanes of a head's eight tokens.
      largest = max(largest, simd_shuffle_xor(largest, 1));
      largest = max(largest, simd_shuffle_xor(largest, 8));
      const float next_max = max(row_max, largest);
      const float scale =
          next_max == -INFINITY || next_max == row_max ? 1.0f : fast::exp(row_max - next_max);
      float added = 0.0f;
#pragma clang loop unroll(full)
      for (uint pair = 0; pair < Pairs; ++pair) {
        weights[pair] = select(float2(0.0f), fast::exp(weights[pair] - next_max), weights[pair] != -INFINITY);
        added += weights[pair].x + weights[pair].y;
      }
      added += simd_shuffle_xor(added, 1);
      added += simd_shuffle_xor(added, 8);
      row_sum = row_sum * scale + added;
      row_max = next_max;
      if (scale != 1.0f)
#pragma clang loop unroll(full)
        for (uint d = 0; d < HalfSteps; ++d) sums[d] *= scale;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint pair = 0; pair < pairs; ++pair) {
        threadgroup const bfloat *values =
            scratch.stage + staged_token(own, pair, at.fm) * D + half_index * (D / Halves) + at.fn;
        const bfloat2 weight = bfloat2(weights[pair]);
#pragma clang loop unroll(full)
        for (uint d = 0; d < HalfSteps; ++d)
          sgmatrix::mma_acc<bfloat>(sums[d], weight, *reinterpret_cast<threadgroup const bfloat2 *>(values + 8 * d));
      }
      if (step + Blocks >= end) break;
      if (tid < Blocks) load_step(scratch, page_table, addressing, list, step + Blocks + tid, end, history, tid);
      // Publishes the next step's blocks, and keeps its keys off the stage until every row has read the values.
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong part = slot * (SPLASH_ATTENTION_TILE_ROWS * Group) + (first_row + row) * Group + at.fm;
    device float *target = partials + part * D + half_index * (D / Halves) + at.fn;
#pragma clang loop unroll(full)
    for (uint d = 0; d < HalfSteps; ++d) *reinterpret_cast<device float2 *>(target + 8 * d) = sums[d];
    if (half_index == 0 && at.fn == 0) {
      statistics[part * 2] = row_max;
      statistics[part * 2 + 1] = row_sum;
    }
  }
};

// The bindings and grid of attention_nvfp4_sparse_kv2_g8_vt (shared/sparse_attention.metal).
kernel void attention_nvfp4_sparse_rows_kv2_g8_vt(
    device const bfloat *queries [[buffer(0)]], device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]], device const SplashLaneRows *layout [[buffer(4)]],
    device const uint *lists [[buffer(5)]], device const uint *counts [[buffer(6)]],
    constant SplashAttentionParams &params [[buffer(8)]], constant ulong *page_tables [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Heads = 2, Group = 8, HeadDim = 256, Rows = SPLASH_ATTENTION_LIST_ROWS;
  using Tile = SplashSparseRows<Heads, Group, HeadDim>;
  threadgroup typename Tile::Scratch scratch;
  const uint s = splash_attention_sequence_of_tile(params, group.y);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x % Heads, split = group.x / Heads / SPLASH_SPARSE_PARTS;
  const uint first_row = group.x / Heads % SPLASH_SPARSE_PARTS * Rows, tile_index = group.y - sequence.first_tile;
  const SplashAttentionTile tile =
      splash_attention_tile<Heads, Group, HeadDim>(params, sequence, rows, kv_head, tile_index);
  if (!tile.active || split >= tile.splits || first_row >= tile.active_rows) return;
  const uint first_position = tile.first_position + first_row, part_rows = min(Rows, tile.active_rows - first_row);
  const uint index = sequence.block_list + tile_index * SPLASH_SPARSE_PARTS + first_row / Rows;
  const uint count = splash_sparse_list_count(counts, sequence.block_stride, index, first_position, part_rows);
  Tile::run(queries + tile.offset + ulong(first_row) * Group * HeadDim,
            splash_attention_page_table(page_tables, params, s), params.kv, kv_head, first_position, first_row,
            part_rows, sequence.block_stride ? lists + ulong(index) * sequence.block_stride : nullptr, count,
            tile.splits, split, partials, statistics, tile.first_slot + split, scratch, tid);
}
