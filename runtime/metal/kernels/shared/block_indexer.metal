// Modified by PwnPeter (2026-2027) under Apache-2.0: <=16 KiB double-wide IndexerKeyTile with 32-row 2x16 tree scoring.
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/matmul_lanes.h"
#include "metal/kernels/common/radix_select.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/target_rope.h"
#include "metal/kernels/common/verify_tree.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Past top_blocks complete blocks, a row attends to the top_blocks that score highest and to its tail. A block's score
// is the sum over heads of relu(q_h . k_b) / sqrt(dimension), accumulated in fp32.

constant constexpr uint kDimension = BLOCK_INDEXER_DIMENSION;
constant constexpr float kInvSqrtDim = 0.08838834765f; // 1 / sqrt(128)
constant constexpr uint kHeads = BLOCK_INDEXER_HEADS;
constant constexpr uint kBlock = BLOCK_INDEXER_BLOCK;
constant constexpr uint kPending = BLOCK_INDEXER_PENDING;
constant constexpr uint kPairs = SPLASH_TARGET_ROPE_PAIRS; // rotated pairs (i, i + kPairs)
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = kPageTokens / kBlock;

inline bool indexer_lane(uint lane, uint lanes) {
  return lane < lanes;
}

// `offset` is in bytes, from the start of the lane's state.
inline device bfloat *indexer_pending(constant ulong *lanes, uint lane, uint sets, uint set, uint offset) {
  return reinterpret_cast<device bfloat *>(splash_lane_buffer<uchar>(lanes, lane, sets, set) + offset);
}

// `offset` is in bytes, the layer's index within each entry's plane.
inline device bfloat *indexer_block_key(device const SplashKvPage *index_table, uint offset, uint block) {
  const SplashKvPage entry = index_table[block / kPageBlocks];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageBlocks + block % kPageBlocks) * kDimension;
}

// One value per thread; the inverse RMS of all kDimension.
inline float indexer_rms_scale(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / kDimension + kRmsEpsilon);
}

// Rotates only the first 2 * kPairs dimensions, as the attention does.
template <class Table>
inline void indexer_rotate_store(float value, threadgroup float *rotated, Table cosine,
                                 Table sine, device bfloat *out, uint tid) {
  rotated[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = value;
  if (tid < kPairs) result = value * cosine[tid] - rotated[tid + kPairs] * sine[tid];
  else if (tid < 2 * kPairs) result = value * cosine[tid - kPairs] + rotated[tid - kPairs] * sine[tid - kPairs];
  out[tid] = bfloat(result);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One threadgroup per (row, head, sequence); head == kHeads stores the raw key instead.
inline void indexer_project_row(device const float *query, device const float *key, device const float *query_norm,
                                device const float *rope_cos, device const float *rope_sin, device bfloat *queries,
                                device bfloat *keys, device const SplashLaneRows *layout, uint sequences,
                                uint command_rows, uint3 group, threadgroup float *scratch,
                                threadgroup float *rotated, uint tid, uint lane, uint sg) {
  const uint head = group.y;
  if (!indexer_lane(group.z, sequences)) return;
  const SplashLaneRows rows = layout[group.z];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > command_rows) return;
  const ulong row = ulong(rows.first) + group.x;
  if (head == kHeads) {
    keys[row * kDimension + tid] = bfloat(key[row * kDimension + tid]);
    return;
  }
  const float value = query[(row * kHeads + head) * kDimension + tid];
  const float scale = indexer_rms_scale(value, scratch, lane, sg);
  indexer_rotate_store(value * scale * query_norm[tid], rotated, rope_cos + row * kPairs, rope_sin + row * kPairs,
                       queries + (row * kHeads + head) * kDimension, tid);
}

kernel void block_indexer_project(device const float *query [[buffer(0)]],
                                  device const float *key [[buffer(1)]],
                                  device const float *query_norm [[buffer(2)]],
                                  device const float *rope_cos [[buffer(3)]],
                                  device const float *rope_sin [[buffer(4)]],
                                  device bfloat *queries [[buffer(5)]],
                                  device bfloat *keys [[buffer(6)]],
                                  device const SplashLaneRows *layout [[buffer(7)]],
                                  constant BlockIndexerProjectParams &p [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  indexer_project_row(query, key, query_norm, rope_cos, rope_sin, queries, keys, layout, p.sequences, p.rows, group,
                      scratch, rotated, tid, lane, sg);
}

// For dense steps, which need no queries.
kernel void block_indexer_project_keys(device const float *key [[buffer(0)]],
                                       device bfloat *keys [[buffer(1)]],
                                       device const SplashLaneRows *layout [[buffer(2)]],
                                       constant BlockIndexerProjectParams &p [[buffer(3)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  if (!indexer_lane(group.y, p.sequences)) return;
  const SplashLaneRows rows = layout[group.y];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > p.rows) return;
  const ulong row = ulong(rows.first) + group.x;
  keys[row * kDimension + tid] = bfloat(key[row * kDimension + tid]);
}

// Stores the tokens' mean, normalized and rotated to the position of the block's first token.
inline void indexer_pool_store(float sum, BlockIndexerBlock block, device const float *key_norm,
                               device const float *inverse_frequencies, float rope_scale, device bfloat *out,
                               threadgroup float *scratch, threadgroup float *rotated, threadgroup float *cosine,
                               threadgroup float *sine, uint tid, uint lane, uint sg) {
  if (tid < kPairs) {
    const float2 rope =
        target_rope_pair(uint3(block.rope[0], block.rope[1], block.rope[2]), inverse_frequencies, tid, rope_scale);
    cosine[tid] = rope.x;
    sine[tid] = rope.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = sum / kBlock;
  const float scale = indexer_rms_scale(mean, scratch, lane, sg);
  indexer_rotate_store(mean * scale * key_norm[tid], rotated, cosine, sine, out, tid);
}

// Tokens before the sequence's first row come from its pending keys.
kernel void block_indexer_pool(device const BlockIndexerBlock *blocks [[buffer(0)]],
                               device const bfloat *keys [[buffer(1)]],
                               device const bfloat *pending [[buffer(2)]],
                               device const float *key_norm [[buffer(3)]],
                               device const float *inverse_frequencies [[buffer(4)]],
                               device const SplashKvPage *index_table [[buffer(5)]],
                               constant BlockIndexerSequenceParams &p [[buffer(6)]],
                               uint index [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  if (index >= p.blocks) return;
  const BlockIndexerBlock block = blocks[index];
  const uint first = p.first_position;
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t) {
    const uint position = block.position + t;
    sum += float(position >= first ? keys[ulong(position - first) * kDimension + tid] : pending[t * kDimension + tid]);
  }
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     indexer_block_key(index_table, p.index_offset, block.position / kBlock), scratch, rotated,
                     cosine, sine, tid, lane, sg);
}

// Only a row that ends a block pools it, along its own path; tokens before the anchor come from the lane's pending
// keys. In token order, as block_indexer_pool sums, so that both give the same key.
template <typename Key>
inline void indexer_pool_tree_row(device const BlockIndexerBlock *blocks, device const Key *keys,
                                  device const SplashTreeRow *tree, device const SplashLaneRows *lane_rows,
                                  constant ulong *lanes, device const float *key_norm,
                                  device const float *inverse_frequencies, device bfloat *block_keys,
                                  constant BlockIndexerTreeParams &p, uint row, uint batch, threadgroup float *scratch,
                                  threadgroup float *rotated, threadgroup float *cosine, threadgroup float *sine,
                                  uint tid, uint lane, uint sg) {
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (row >= rows.rows) return;
  const uint anchor = p.first_position[batch], last = anchor + tree[rows.first + row].depth;
  const uint index = last / kBlock - anchor / kBlock;
  if (last % kBlock != kBlock - 1 || index >= p.counts[batch]) return;
  const BlockIndexerBlock block = blocks[ulong(batch) * p.lane_records + index];
  device const bfloat *pending = indexer_pending(lanes, batch, 1, 0, p.pending_offset);
  // Each parent is one token before its child.
  uint path[kBlock] = {};
  uint at = row;
  for (uint t = kBlock; t-- > 0 && block.position + t >= anchor;) {
    path[t] = at;
    if (block.position + t > anchor) at = tree[rows.first + at].parent;
  }
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t)
    sum += float(block.position + t >= anchor ? bfloat(keys[(ulong(rows.first) + path[t]) * kDimension + tid])
                                              : pending[t * kDimension + tid]);
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     block_keys + (ulong(rows.first) + row) * kDimension, scratch, rotated, cosine, sine, tid, lane,
                     sg);
}

kernel void block_indexer_pool_tree(device const BlockIndexerBlock *blocks [[buffer(0)]],
                                    device const bfloat *keys [[buffer(1)]],
                                    device const SplashTreeRow *tree [[buffer(2)]],
                                    device const SplashLaneRows *lane_rows [[buffer(3)]],
                                    device const float *key_norm [[buffer(4)]],
                                    device const float *inverse_frequencies [[buffer(5)]],
                                    device bfloat *block_keys [[buffer(6)]],
                                    constant BlockIndexerTreeParams &p [[buffer(7)]],
                                    constant ulong *lanes [[buffer(8)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  indexer_pool_tree_row(blocks, keys, tree, lane_rows, lanes, key_norm, inverse_frequencies, block_keys, p, group.x,
                        group.y, scratch, rotated, cosine, sine, tid, lane, sg);
}

// The pool rounds the fp32 keys itself, so it waits for no other threadgroup.
kernel void block_indexer_project_pool_tree(device const float *query [[buffer(0)]],
                                            device const float *key [[buffer(1)]],
                                            device const float *query_norm [[buffer(2)]],
                                            device const float *rope_cos [[buffer(3)]],
                                            device const float *rope_sin [[buffer(4)]],
                                            device bfloat *queries [[buffer(5)]],
                                            device bfloat *keys [[buffer(6)]],
                                            device const SplashLaneRows *lane_rows [[buffer(7)]],
                                            device const BlockIndexerBlock *blocks [[buffer(8)]],
                                            device const SplashTreeRow *tree [[buffer(9)]],
                                            device const float *key_norm [[buffer(10)]],
                                            device const float *inverse_frequencies [[buffer(11)]],
                                            device bfloat *block_keys [[buffer(12)]],
                                            constant BlockIndexerTreeProjectParams &p [[buffer(13)]],
                                            constant ulong *lanes [[buffer(14)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  if (group.y <= kHeads) {
    indexer_project_row(query, key, query_norm, rope_cos, rope_sin, queries, keys, lane_rows, p.tree.lanes, p.rows,
                        group, scratch, rotated, tid, lane, sg);
    return;
  }
  indexer_pool_tree_row(blocks, key, tree, lane_rows, lanes, key_norm, inverse_frequencies, block_keys, p.tree,
                        group.x, group.z, scratch, rotated, cosine, sine, tid, lane, sg);
}

// The keys of the block left open at `end`, zero from there on; rows[s] is the key row of the block's slot s.
inline void indexer_store_pending(device const bfloat *keys, thread const uint (&rows)[kPending],
                                  device const bfloat *pending_in, device bfloat *pending_out, uint first,
                                  uint end, uint tid) {
  const uint open = end / kBlock * kBlock;
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint position = open + slot;
    bfloat value = bfloat(0.0f);
    if (position < end)
      value = position >= first ? keys[ulong(rows[slot]) * kDimension + tid] : pending_in[slot * kDimension + tid];
    pending_out[slot * kDimension + tid] = value;
  }
}

// For a prompt sequence, whose retained rows the host knows.
kernel void block_indexer_pending(device const bfloat *keys [[buffer(0)]],
                                  device const bfloat *pending_in [[buffer(1)]],
                                  device bfloat *pending_out [[buffer(2)]],
                                  constant BlockIndexerPendingParams &p [[buffer(3)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint end = p.first_position + p.retained, open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint slot = 0; slot < kPending; ++slot)
    if (open + slot >= p.first_position) rows[slot] = open + slot - p.first_position;
  indexer_store_pending(keys, rows, pending_in, pending_out, p.first_position, end, tid);
}

// Writes the blocks each lane's accepted path completes, and the keys of the block it leaves open. A fold (fold_rows)
// writes only the keys left open after that many rows, and nothing for a shorter path.
kernel void block_indexer_commit(device const bfloat *keys [[buffer(0)]],
                                 device const bfloat *block_keys [[buffer(1)]],
                                 device const uint *paths [[buffer(2)]],
                                 device const SplashLaneRows *lane_rows [[buffer(3)]],
                                 constant BlockIndexerCommitParams &p [[buffer(4)]],
                                 constant ulong *lanes [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const uint path = paths[batch], anchor = p.first_position[batch], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  const uint end = anchor + taken;
  const ulong first = ulong(layer) * p.layer_rows + lane_rows[batch].first;
  const uint sets = p.fold_rows ? 2 : 3;
  // By depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch, sets, 2);
    uint depth = 0;
    for (uint rest = path; rest; rest &= rest - 1, ++depth)
      if ((anchor + depth) % kBlock == kBlock - 1)
        indexer_block_key(index_table, layer * p.index_layer_bytes, (anchor + depth) / kBlock)[tid] =
            block_keys[(first + ctz(rest)) * kDimension + tid];
  }
  // The rows of the path's tokens in the open block, by depth.
  const uint open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint position = max(open, anchor); position < end; ++position)
    rows[position - open] = splash_path_row(path, position - anchor);
  const uint pending = p.pending_offset + layer * uint(kPending * kDimension * sizeof(bfloat));
  indexer_store_pending(keys + first * kDimension, rows, indexer_pending(lanes, batch, sets, 0, pending),
                        indexer_pending(lanes, batch, sets, 1, pending), anchor, end, tid);
}

// Prompt rows run in tiles of kPrefillScoreRows, and those left over in tiles of kScoreRows.
constant constexpr uint kScoreRows = BLOCK_INDEXER_SCORE_ROWS;
constant constexpr uint kPrefillHalfRows = BLOCK_INDEXER_PREFILL_ROWS / 2;
constant constexpr uint kPrefillScoreRows = BLOCK_INDEXER_PREFILL_ROWS;
constant constexpr uint kScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
// 16-byte chunks of a head's or a key's row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);
static_assert((kScoreBlocks * kScoreChunks) % kScoreThreads == 0, "whole 16-byte key chunks per thread");
static_assert(kScoreBlocks % kPageBlocks == 0, "a score step spans whole KV pages");
static_assert((kPageBlocks * kScoreChunks) % 32 == 0, "each simdgroup reads one KV page per key chunk pass");
static_assert(kPrefillHalfRows * 2 == kPrefillScoreRows, "prefill tile runs two 32-row halves");
static_assert(kHeads == 4 && kDimension == 128 && kScoreBlocks == 32 && kScoreThreads == 256,
              "per-simdgroup MPP block indexer geometry");

// Double-wide key tile (64 blocks = 16 KiB -> 2 TGs/core on M4): halves barriers and Q reloads, and gives every
// simdgroup full 16x16 or 16x32 MPP tiles with register-level ReLU + 4-head reduction (zero `products` TG buffer).
// When rows < 4, only the first 32 blocks are used and the second half holds the 1-row query pad.
constant constexpr uint kDoubleScoreBlocks = 2 * kScoreBlocks;
struct IndexerKeyTile {
  alignas(16) bfloat k[kDoubleScoreBlocks * kDimension];
};

// Every simdgroup reads from a single page, so it needs only one index_table entry.
template <uint LoadBlocks = kScoreBlocks>
inline void indexer_load_index(threadgroup bfloat *tile_k, device const SplashKvPage *index_table, uint offset,
                               uint block0, uint blocks, uint tid) {
#pragma unroll
  for (uint chunk = tid; chunk < LoadBlocks * kScoreChunks; chunk += kScoreThreads) {
    const uint b_local = chunk / kScoreChunks;
    const uint page_block = block0 + (b_local / kPageBlocks) * kPageBlocks;
    uint4 data = uint4(0);
    if (page_block < blocks) {
      const SplashKvPage entry = index_table[page_block / kPageBlocks];
      if (block0 + b_local < blocks) {
        const uint index = splash_kv_page_index(entry);
        device const bfloat *key = reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, index) + offset) +
                                   (ulong(index) * kPageBlocks + b_local % kPageBlocks) * kDimension;
        data = reinterpret_cast<device const uint4 *>(key)[chunk % kScoreChunks];
      }
    }
    reinterpret_cast<threadgroup uint4 *>(tile_k)[chunk] = data;
  }
}

// Per-simdgroup MPP matmul2d (M_sg x N_sg x 128) with register-level ReLU + 4-head reduction via
// simd_shuffle_xor(2, 4). Valid on both MatmulLanePairs (Apple9) and MatmulLaneQuads (Apple10/11), where
// lane bits [2:1] encode `head = mh & 3` while bits [0, 3, 4] keep (row, column) invariant.
template <ushort M_sg, ushort N_sg, typename Queries>
inline void indexer_sg_score_tile(Queries q_ptr, threadgroup bfloat *tile_k, device float *scores, uint score_row0,
                                  uint first_valid_r, uint active_rows, uint score_stride, uint block0,
                                  uint col_block_offset, uint limit) {
  constexpr ushort D = kDimension;
  constexpr auto descriptor =
      matmul2d_descriptor(M_sg, N_sg, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> product;
  auto q0 = tensor(q_ptr, extents<int, D, M_sg>(), array<int, 2>{1, D});
  auto k0 = tensor(tile_k + col_block_offset * D, extents<int, D, N_sg>(), array<int, 2>{1, D});
  auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  product.run(q0, k0, dots);
  constexpr ushort Cap = (M_sg * N_sg) / 32;
  static_assert(Cap % 4 == 0, "score tile capacity is a multiple of 4");
  const bool full_tile = block0 + col_block_offset + N_sg <= limit;
#pragma unroll
  for (ushort e = 0; e < Cap; e += 4) {
    const auto idx0 = dots.get_multidimensional_index(e);
    const auto idx2 = dots.get_multidimensional_index(e + 2);
    if (idx2[1] == idx0[1] && idx2[0] == idx0[0] + 2) {
      // Apple10 / Apple11 (MatmulLaneQuads): 4 consecutive columns per lane -> 1x float4 shuffle & 16-byte store.
      const uint col = uint(idx0[0]);
      const uint mh = uint(idx0[1]);
      const uint r = mh >> 2;
      float4 s = max(float4(dots[e], dots[e + 1], dots[e + 2], dots[e + 3]), 0.0f);
      s += simd_shuffle_xor(s, 2);
      s += simd_shuffle_xor(s, 4);
      if ((mh & 3u) == 0u && r >= first_valid_r && r < active_rows) {
        const uint b = block0 + col_block_offset + col;
        if (full_tile || b + 4 <= limit) {
          *reinterpret_cast<device float4 *>(scores + ulong(score_row0 + r) * score_stride + b) = s * kInvSqrtDim;
        } else if (b < limit) {
          s *= kInvSqrtDim;
          device float *dst = scores + ulong(score_row0 + r) * score_stride + b;
          for (uint c = 0; c < 4 && b + c < limit; ++c) dst[c] = s[c];
        }
      }
    } else {
      // Apple9 (MatmulLanePairs): 2 consecutive columns per pair.
      const auto emit_pair = [&](ushort base, uint col, uint mh) {
        const uint r = mh >> 2;
        float2 s = max(float2(dots[base], dots[base + 1]), 0.0f);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 4);
        if ((mh & 3u) == 0u && r >= first_valid_r && r < active_rows) {
          const uint b = block0 + col_block_offset + col;
          if (full_tile || b + 2 <= limit) {
            *reinterpret_cast<device float2 *>(scores + ulong(score_row0 + r) * score_stride + b) = s * kInvSqrtDim;
          } else if (b < limit) {
            scores[ulong(score_row0 + r) * score_stride + b] = s.x * kInvSqrtDim;
          }
        }
      };
      emit_pair(e, uint(idx0[0]), uint(idx0[1]));
      emit_pair(e + 2, uint(idx2[0]), uint(idx2[1]));
    }
  }
}

// Loads a single row into q_pad[0..4*128-1] and zeros the second row, only used when rows == 1.
inline void indexer_load_single_row_q(threadgroup bfloat *q_pad, device const bfloat *queries, uint tid) {
  device const uint4 *src = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < 2 * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(q_pad)[chunk] = chunk < kHeads * kScoreChunks ? src[chunk] : uint4(0);
}

// The group's share [x, y) of the steps; empty past them.
inline uint2 indexer_step_run(uint steps, uint group, uint groups) {
  const uint per = (steps + groups - 1) / groups;
  return uint2(min(steps, group * per), min(steps, group * per + per));
}

// Scores `rows` rows (at most TileRows = 8 or 16) over steps [run.x, run.y) against `index_table`.
// Keeps all 8 simdgroups busy on 64-block double tiles for rows >= 3 (and 4 SGs for rows == 2):
//   rows in [9..16] -> <16, 32> (4 rows x 32 blocks per SG, 6-8 SGs active)
//   rows in [5..8]  -> <16, 16> (4 rows x 16 blocks per SG, all 8 SGs active even in tree16)
//   rows in [2..4]  -> <8,  16> (2 rows x 16 blocks per SG, 4-8 SGs active, 2x fewer barriers)
//   rows == 1       -> <8,  16> over 32-block tile with q_pad in second half (2 contiguous SGs)
template <uint TileRows>
inline void indexer_score_rows_loop(device bfloat *tile_queries, threadgroup bfloat *tile_k,
                                    device const SplashKvPage *index_table, uint index_offset, device float *scores,
                                    uint score_row0, uint rows, uint score_stride, uint2 run, uint limit, uint tid,
                                    uint sg) {
  if constexpr (TileRows > kScoreRows) {
    if (rows > kScoreRows) {
      const uint sg_row = (sg & 3u) * 4;
      const uint col_block_offset = (sg >> 2) * 32;
      const uint q_row = sg_row + 4 <= rows ? sg_row : rows - 4;
      const uint first_valid = sg_row - q_row;
      device bfloat *sg_queries = tile_queries + ulong(q_row) * kHeads * kDimension;
      for (uint s = run.x; s < run.y; s += 2) {
        const uint block0 = s * kScoreBlocks;
        const uint step_limit = min(limit, min(run.y, s + 2) * kScoreBlocks);
        const bool two_steps = s + 1 < run.y;
        if (two_steps) indexer_load_index<kDoubleScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
        else indexer_load_index<kScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_row < rows && block0 + col_block_offset < step_limit)
          indexer_sg_score_tile<4 * kHeads, 32>(sg_queries, tile_k, scores, score_row0 + q_row, first_valid, 4,
                                                score_stride, block0, col_block_offset, step_limit);
        if (s + 2 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      return;
    }
  }
  if (rows >= 5) {
    const uint sg_row = (sg & 1u) * 4;
    const uint col_block_offset = (sg >> 1) * 16;
    const uint q_row = sg_row + 4 <= rows ? sg_row : rows - 4;
    const uint first_valid = sg_row - q_row;
    device bfloat *sg_queries = tile_queries + ulong(q_row) * kHeads * kDimension;
    for (uint s = run.x; s < run.y; s += 2) {
      const uint block0 = s * kScoreBlocks;
      const uint step_limit = min(limit, min(run.y, s + 2) * kScoreBlocks);
      const bool two_steps = s + 1 < run.y;
      if (two_steps) indexer_load_index<kDoubleScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
      else indexer_load_index<kScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_row < rows && block0 + col_block_offset < step_limit)
        indexer_sg_score_tile<4 * kHeads, 16>(sg_queries, tile_k, scores, score_row0 + q_row, first_valid, 4,
                                              score_stride, block0, col_block_offset, step_limit);
      if (s + 2 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  if (rows >= 2) {
    const uint sg_row = (sg & 1u) * 2;
    const uint col_block_offset = (sg >> 1) * 16;
    const bool shifted = sg_row + 1 == rows;
    const uint q_row = shifted ? rows - 2 : sg_row;
    const uint first_valid = shifted ? 1u : 0u;
    device bfloat *sg_queries = tile_queries + ulong(q_row) * kHeads * kDimension;
    for (uint s = run.x; s < run.y; s += 2) {
      const uint block0 = s * kScoreBlocks;
      const uint step_limit = min(limit, min(run.y, s + 2) * kScoreBlocks);
      const bool two_steps = s + 1 < run.y;
      if (two_steps) indexer_load_index<kDoubleScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
      else indexer_load_index<kScoreBlocks>(tile_k, index_table, index_offset, block0, step_limit, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_row < rows && block0 + col_block_offset < step_limit)
        indexer_sg_score_tile<2 * kHeads, 16>(sg_queries, tile_k, scores, score_row0 + q_row, first_valid, 2,
                                              score_stride, block0, col_block_offset, step_limit);
      if (s + 2 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }
  threadgroup bfloat *q_pad = tile_k + kScoreBlocks * kDimension;
  indexer_load_single_row_q(q_pad, tile_queries, tid);
  const uint col_block_offset = sg * 16;
  for (uint s = run.x; s < run.y; ++s) {
    const uint block0 = s * kScoreBlocks;
    indexer_load_index<kScoreBlocks>(tile_k, index_table, index_offset, block0, limit, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2 && block0 + col_block_offset < limit)
      indexer_sg_score_tile<2 * kHeads, 16>(q_pad, tile_k, scores, score_row0, 0, 1, score_stride, block0,
                                            col_block_offset, limit);
    if (s + 1 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void block_indexer_score(device bfloat *queries [[buffer(0)]],
                                device const SplashKvPage *index_table [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 groups [[threadgroups_per_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerKeyTile tile;
  const uint row0 = group.y * kPrefillScoreRows;
  if (row0 + kPrefillScoreRows > p.rows) return;
  // The last row completes the most blocks: if it attends to all of them, so does every row of the tile.
  const uint complete = (p.first_position + p.row_offset + row0 + kPrefillScoreRows) / kBlock;
  const uint2 run = indexer_step_run((complete + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x);
  if (complete <= p.top_blocks || run.x == run.y) return;
  const uint sg_row0 = sg * 8;
  device bfloat *sg_queries = queries + (ulong(p.row_offset) + row0 + sg_row0) * kHeads * kDimension;
  for (uint s = run.x; s < run.y; s += 2) {
    const uint block0 = s * kScoreBlocks;
    const uint step_limit = min(complete, min(run.y, s + 2) * kScoreBlocks);
    const bool two_steps = s + 1 < run.y;
    if (two_steps) indexer_load_index<kDoubleScoreBlocks>(tile.k, index_table, p.index_offset, block0, step_limit, tid);
    else indexer_load_index<kScoreBlocks>(tile.k, index_table, p.index_offset, block0, step_limit, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_sg_score_tile<8 * kHeads, kScoreBlocks>(sg_queries, tile.k, scores, row0 + sg_row0, 0, 8, p.score_stride,
                                                    block0, 0, step_limit);
    if (two_steps && block0 + kScoreBlocks < step_limit)
      indexer_sg_score_tile<8 * kHeads, kScoreBlocks>(sg_queries, tile.k, scores, row0 + sg_row0, 0, 8, p.score_stride,
                                                      block0, kScoreBlocks, step_limit);
    if (s + 2 < run.y) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void block_indexer_score_small(device bfloat *queries [[buffer(0)]],
                                      device const SplashKvPage *index_table [[buffer(1)]],
                                      device float *scores [[buffer(2)]],
                                      constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint2 groups [[threadgroups_per_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerKeyTile tile;
  const uint row0 = p.rows / kPrefillScoreRows * kPrefillScoreRows + group.y * kScoreRows;
  if (row0 >= p.rows) return;
  const uint rows = min(kScoreRows, p.rows - row0);
  const uint complete = (p.first_position + p.row_offset + row0 + rows) / kBlock;
  const uint2 run = indexer_step_run((complete + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x);
  if (complete <= p.top_blocks || run.x == run.y) return;
  indexer_score_rows_loop<kScoreRows>(queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, tile.k,
                                      index_table, p.index_offset, scores, row0, rows, p.score_stride, run, complete,
                                      tid, sg);
}

// Codes block b's key at b and head h of row r at score_stride + r * kHeads + h; `limits` bound a group's keys.
kernel void block_indexer_code(
    device const bfloat *queries [[buffer(0)]], device const SplashKvPage *index_table [[buffer(1)]],
    device char4 *codes [[buffer(2)]], device float *scales [[buffer(3)]], device float2 *limits [[buffer(4)]],
    constant BlockIndexerSequenceParams &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint groups [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Simdgroups = kScoreThreads / 32;
  threadgroup float2 largest[Simdgroups];
  const uint blocks = (p.first_position + p.rows) / kBlock, entries = blocks + p.rows * kHeads;
  const uint2 run = indexer_step_run((entries + Simdgroups - 1) / Simdgroups, group, groups);
  float2 limit = 0.0f;
  for (uint at = run.x * Simdgroups + sg; at < min(run.y * Simdgroups, entries); at += Simdgroups) {
    const bool own = at < blocks;
    device const bfloat *values =
        own ? indexer_block_key(index_table, p.index_offset, at) : queries + ulong(at - blocks) * kDimension;
    const float4 x = float4(reinterpret_cast<device const bfloat4 *>(values)[lane]), size = fabs(x);
    const Int8Block block = int8_activation_block(simd_max(max(max(size.x, size.y), max(size.z, size.w))));
    const uint to = own ? at : p.score_stride + at - blocks;
    codes[ulong(to) * (kDimension / 4) + lane] = char4(int8_activation_code(x, block.inverse));
    if (lane == 0) scales[to] = block.scale;
    if (own) limit = max(limit, float2(block.scale, simd_sum(dot(x, x))));
  }
  if (lane == 0) largest[sg] = limit;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0) return;
  limit = simd_max(lane < Simdgroups ? largest[lane] : 0.0f);
  if (lane == 0) limits[group] = limit;
}

inline float2 indexer_limits(device const float2 *limits, uint lane) {
  float2 limit = 0.0f;
  for (uint i = lane; i < BLOCK_INDEXER_CODE_GROUPS; i += 32) limit = max(limit, limits[i]);
  return simd_max(limit);
}
// Over this, a row's scores by the codes are at most 127 * 127 * 128 / 64 whatever the norms' weights: fp16 holds them.
inline float indexer_code_unit(float2 limit, float4 scales) {
  return max(64.0f * limit.x * dot(scales, 1.0f), FLT_MIN);
}

kernel void block_indexer_score_codes(
    device int8_t *codes [[buffer(0)]], device const float *scales [[buffer(1)]],
    device const float2 *limits [[buffer(2)]], device half *scores [[buffer(3)]],
    constant BlockIndexerSequenceParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr ushort R = kPrefillScoreRows / 4, N = kScoreBlocks, D = kDimension, Runs = N / MatmulLaneQuads::Stride;
  constexpr auto descriptor = matmul2d_descriptor(R, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> product;
  const uint row0 = (group.y * 4 + sg % 4) * R;
  if (row0 >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + min(row0 + R, p.rows)) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint head0 = p.score_stride + (p.row_offset + row0) * kHeads;
  const ushort2 at = MatmulLaneQuads::at(lane);
  const float2 limit = indexer_limits(limits, lane);
  float4 heads[2];
#pragma unroll
  for (ushort r = 0; r < 2; ++r) {
    heads[r] = *reinterpret_cast<device const float4 *>(scales + head0 + (at.y + 8 * r) * kHeads);
    heads[r] /= indexer_code_unit(limit, heads[r]);
  }
  const uint2 run = indexer_step_run((complete + 2 * N - 1) / (2 * N), group.x, groups.x);
  for (uint block0 = (run.x * 2 + sg / 4) * N; block0 < min(run.y * 2 * N, complete); block0 += 2 * N) {
    // In registers, as four products take them.
    auto keys = product.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    keys.load(tensor(codes + ulong(block0) * D, extents<int, D, N>(), array<int, 2>{1, D}));
    float4 sums[2][Runs] = {};
#pragma clang loop unroll(disable)
    for (ushort h = 0; h < kHeads; ++h) {
      auto queries = tensor(codes + ulong(head0 + h) * D, extents<int, D, R>(), array<int, 2>{1, int(kHeads * D)});
      auto dots = product.template get_destination_cooperative_tensor<decltype(queries), decltype(keys), int>();
      product.run(queries, keys, dots);
#pragma unroll
      for (ushort e = 0; e < 2 * Runs; ++e) {
        const ushort r = e / Runs, j = e % Runs, i = MatmulLaneQuads::element(r, j, Runs);
        sums[r][j] = fma(max(float4(dots[i], dots[i + 1], dots[i + 2], dots[i + 3]), 0.0f), heads[r][h], sums[r][j]);
      }
    }
#pragma unroll
    for (ushort e = 0; e < 2 * Runs; ++e) {
      const ushort r = e / Runs, j = e % Runs;
      const uint b = block0 + at.x + MatmulLaneQuads::Stride * j;
      *reinterpret_cast<device half4 *>(scores + ulong(row0 + at.y + 8 * r) * p.score_stride + b) =
          half4(sums[r][j] * *reinterpret_cast<device const float4 *>(scales + b));
    }
  }
}

// Grid {steps, row tiles a lane, lanes}. A tile's last threadgroup scores the blocks that the rows' own paths complete;
// the others score the index's blocks before the anchor.
template <uint TileRows>
inline void indexer_score_tree_body(
    device bfloat *queries, device const bfloat *block_keys, device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, device float *scores, constant BlockIndexerTreeParams &p,
    constant ulong *lanes, uint3 group, uint3 groups, uint tid, uint sg,
    threadgroup IndexerKeyTile &tile) {
  static_assert(TileRows == kScoreRows || TileRows == SPLASH_TARGET_VERIFY_ROWS, "supported verify row tile");
  const uint batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows lrows = lane_rows[batch];
  const uint before = group.y * TileRows;
  if (lrows.rows <= before) return;
  const uint first = lrows.first + before, rows = min(TileRows, lrows.rows - before);
  const uint anchor = p.first_position[batch], history = anchor / kBlock;
  if ((anchor + before + rows) / kBlock <= p.top_blocks) return;
  const bool own = group.x + 1 == groups.x;
  const uint2 run =
      own ? uint2(0) : indexer_step_run((history + kScoreBlocks - 1) / kScoreBlocks, group.x, groups.x - 1);
  if (!own && run.x == run.y) return;

  device bfloat *lane_queries = queries + ulong(first) * kHeads * kDimension;

  if (own) {
    threadgroup bfloat *q_pad = tile.k + kScoreBlocks * kDimension;
    if (rows == 1) indexer_load_single_row_q(q_pad, lane_queries, tid);
    constexpr ushort N_own = kScoreBlocks;
#pragma unroll
    for (uint chunk = tid; chunk < N_own * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = uint4(0);
      if (row < lrows.rows && (anchor + tree[lrows.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lrows.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr ushort M_own = 2 * kHeads, D = kDimension;
    constexpr auto descriptor =
        matmul2d_descriptor(M_own, N_own, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> product;
    const uint sg_row = sg * 2;
    const bool active_sg = sg < TileRows / 2 && sg_row < rows;
    const bool shifted = rows >= 2 && sg_row + 1 == rows;
    const uint q_row = shifted ? rows - 2 : sg_row;
    const uint first_valid = shifted ? 1u : 0u;
    const uint active = rows == 1 ? 1u : 2u;
    auto k0 = tensor(tile.k, extents<int, D, N_own>(), array<int, 2>{1, D});
    auto q_dev = tensor(lane_queries + ulong(q_row) * kHeads * D, extents<int, D, M_own>(), array<int, 2>{1, D});
    auto q_pad_t = tensor(q_pad, extents<int, D, M_own>(), array<int, 2>{1, D});
    auto dots = product.template get_destination_cooperative_tensor<decltype(q_dev), decltype(k0), float>();
    constexpr ushort Cap = (M_own * N_own) / 32;
    float reduced[Cap];
    if (active_sg) {
      if (rows == 1) product.run(q_pad_t, k0, dots);
      else product.run(q_dev, k0, dots);
#pragma unroll
      for (ushort e = 0; e < Cap; ++e) {
        float v = max(dots[e], 0.0f);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        reduced[e] = v * kInvSqrtDim;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *own_scores = reinterpret_cast<threadgroup float *>(tile.k);
    if (active_sg) {
#pragma unroll
      for (ushort e = 0; e < Cap; ++e) {
        const auto idx = dots.get_multidimensional_index(e);
        const uint col = uint(idx[0]);
        const uint mh = uint(idx[1]);
        const uint r = mh >> 2;
        if ((mh & 3u) == 0u && col < N_own && r >= first_valid && r < active)
          own_scores[(q_row + r) * N_own + col] = reduced[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows) {
      uint depth = 0;
      for (uint rest = tree[first + tid].ancestors; rest; rest &= rest - 1, ++depth)
        if ((anchor + depth) % kBlock == kBlock - 1)
          scores[ulong(first + tid) * p.score_stride + (anchor + depth) / kBlock] =
              own_scores[tid * N_own + ctz(rest)];
    }
    return;
  }

  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(lanes, batch);
  indexer_score_rows_loop<TileRows>(lane_queries, tile.k, index_table, p.index_offset, scores, first, rows,
                                    p.score_stride, run, history, tid, sg);
}

static_assert(SPLASH_LONGEST_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
#define INDEXER_SCORE_TREE_KERNEL(Name, TileRows)                                                                \
  kernel void Name(device bfloat *queries [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],          \
                   device const SplashTreeRow *tree [[buffer(2)]],                                               \
                   device const SplashLaneRows *lane_rows [[buffer(3)]], device float *scores [[buffer(4)]],     \
                   constant BlockIndexerTreeParams &p [[buffer(5)]], constant ulong *lanes [[buffer(6)]],        \
                   uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],         \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {       \
    threadgroup IndexerKeyTile tile;                                                                             \
    indexer_score_tree_body<TileRows>(queries, block_keys, tree, lane_rows, scores, p, lanes, group, groups,     \
                                      tid, sg, tile);                                                            \
  }
INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree, kScoreRows)
INDEXER_SCORE_TREE_KERNEL(block_indexer_score_tree16, SPLASH_TARGET_VERIFY_ROWS)
#undef INDEXER_SCORE_TREE_KERNEL

constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;

kernel void block_indexer_select(device const float *scores [[buffer(0)]],
                                 device uint *mask [[buffer(1)]],
                                 constant BlockIndexerSequenceParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup RadixSelectScratch scratch;
  if (row >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + row + 1) / kBlock;
  radix_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete,
                                   min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1),
                                   mask + (ulong(p.row_offset) + row) * p.mask_words, p.top_blocks, scratch, tid, lane,
                                   sg);
}

// Ranks blocks by the codes' scores and, where four deviations of their error reach the threshold, by bf16 ones.
kernel void block_indexer_select_codes(
    device const half *scores [[buffer(0)]], device uint *mask [[buffer(1)]], device bfloat *queries [[buffer(2)]],
    device const SplashKvPage *index_table [[buffer(3)]], device const float *scales [[buffer(4)]],
    device const float2 *limits [[buffer(5)]], constant BlockIndexerSequenceParams &p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Threads = BLOCK_INDEXER_SELECT_CODES_THREADS, Simdgroups = Threads / 32;
  constexpr uint Bits = 11, Bins = 1u << Bits, Shift = 15 - Bits, NearBits = 24;
  threadgroup RadixSelectScratch x;
  threadgroup atomic_uint certain;
  if (row >= p.rows) return;
  const uint at = p.row_offset + row, complete = (p.first_position + at + 1) / kBlock;
  const uint words = min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(at) * p.mask_words;
  device const half *s = scores + ulong(row) * p.score_stride;
  device const bfloat4 *heads = reinterpret_cast<device const bfloat4 *>(queries + ulong(at) * kHeads * kDimension);
  const auto key = [&](uint b) {
    return reinterpret_cast<device const bfloat4 *>(indexer_block_key(index_table, p.index_offset, b));
  };
  if (complete <= p.top_blocks)
    return radix_select_row<Threads>([](uint) { return 0u; }, complete, words, bits, p.top_blocks, x, tid, lane, sg);
  for (uint i = tid; i < Bins; i += Threads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  if (tid == 0) {
    atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
    atomic_store_explicit(&certain, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint zeros = 0;
  for (uint b = tid * 4; b < complete; b += Threads * 4) {
    const ushort4 bin = *reinterpret_cast<device const ushort4 *>(s + b) >> Shift & ushort(Bins - 1);
#pragma unroll
    for (uint i = 0; i < 4; ++i)
      if (b + i < complete) {
        if (bin[i] == 0) ++zeros;
        else atomic_fetch_add_explicit(&x.histogram[bin[i]], 1u, memory_order_relaxed);
      }
  }
  zeros = simd_sum(zeros);
  if (lane == 0 && zeros) atomic_fetch_add_explicit(&x.histogram[0], zeros, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  radix_threshold<Threads, Bits>(x, Bins, p.top_blocks, tid, lane, sg);
  float length = 0.0f;
#pragma unroll
  for (uint h = 0; h < kHeads; ++h) {
    const float4 q = float4(heads[h * (kDimension / 4) + lane]);
    length += dot(q, q);
  }
  const float4 scale = *reinterpret_cast<device const float4 *>(scales + p.score_stride + at * kHeads);
  const float2 limit = indexer_limits(limits, lane);
  const float unit = indexer_code_unit(limit, scale);
  const float near = 4.0f * sqrt((limit.x * limit.x * simd_sum(length) + limit.y * dot(scale, scale)) / 12.0f) / unit;
  const float least = float(as_type<half>(ushort(x.threshold.bin << Shift))) * (1.0f - 0x1p-10f) - near;
  const float most = float(as_type<half>(ushort((x.threshold.bin + 1) << Shift))) * (1.0f + 0x1p-10f) + near;
  const uint per = (words + Simdgroups - 1) / Simdgroups;
  uint above = 0;
  for (uint w = sg * per; w < min(sg * per + per, words); ++w) {
    const uint b = w * 32 + lane;
    const float v = b < complete ? float(s[b]) : -1.0f;
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(v > most)));
    above += popcount(word);
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    if (b >= complete || v < least || v > most) continue;
    const uint to = atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed);
    if (to < kRadixCandidates) x.candidates[to].y = b;
  }
  if (lane == 0) atomic_fetch_add_explicit(&certain, above, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
  if (count > kRadixCandidates) {
    const auto score = [&](uint b) {
      const float v = float(s[b]);
      if (v > most || v < least) return v > most ? as_type<uint>(FLT_MAX) : 0u;
      float4 dots = 0.0f;
      for (uint i = 0; i < kHeads * (kDimension / 4); ++i)
        dots[i / (kDimension / 4)] += dot(float4(heads[i]), float4(key(b)[i % (kDimension / 4)]));
      return as_type<uint>(dot(max(dots, 0.0f), 1.0f));
    };
    return radix_select_row<Threads>(score, complete, words, bits, p.top_blocks, x, tid, lane, sg);
  }
  // The product takes the heads of two rows, of which this row is the last but in the first row's.
  constexpr ushort M = 2 * kHeads, N = 16, Slice = 32;
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> product;
  const ushort2 to = MatmulLaneQuads::at(ushort(lane));
  const uint before = min(at, 1u);
  const auto two_rows = [&](ushort slice) {
    return tensor(queries + ulong(at - before) * kHeads * kDimension + slice * Slice, extents<int, Slice, M>(),
                  array<int, 2>{1, int(kDimension)});
  };
  // 24 bits between these bounds are finer than the near scores' own fp32 steps.
  const float bound = (least - near) * unit, stretch = float(1u << NearBits) / ((most + near) * unit - bound);
  for (uint first = sg * N; first < count; first += Simdgroups * N) {
    device const bfloat4 *const k[2] = {key(x.candidates[min(first + to.y, count - 1)].y),
                                        key(x.candidates[min(first + to.y + 8, count - 1)].y)};
    auto keys = product.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto dots = product.template get_destination_cooperative_tensor<decltype(two_rows(0)), decltype(keys), float>();
#pragma unroll
    for (ushort i = 0; i < 4; ++i) dots[i] = 0.0f;
#pragma clang loop unroll(disable)
    for (ushort slice = 0; slice < kDimension / Slice; ++slice) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e) keys[e] = k[e / 4 % 2][slice * (Slice / 4) + e / 8 * 4 + to.x / 4][e % 4];
      auto left = two_rows(slice);
      product.run(left, keys, dots);
    }
    float4 sum = max(float4(dots[0], dots[1], dots[2], dots[3]), 0.0f);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    const uint4 place = uint4(clamp((sum - bound) * stretch, 0.0f, float((1u << NearBits) - 1)));
#pragma unroll
    for (ushort i = 0; i < 4; ++i)
      if (to.y == before * kHeads && first + to.x + i < count) x.candidates[first + to.x + i].x = place[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  radix_select_candidates<Threads>(x.candidates, count, NearBits - 1, 0u, 0u,
                                   p.top_blocks - atomic_load_explicit(&certain, memory_order_relaxed), bits, x, tid,
                                   lane, sg);
}

constant constexpr uint kShardThreads = BLOCK_INDEXER_SELECT_SHARD_THREADS;
constant constexpr uint kShardBins = BLOCK_INDEXER_SELECT_HIST_BINS;
constant constexpr uint kShardMaxCands = BLOCK_INDEXER_SELECT_MAX_CANDIDATES;
// The sharded first pass bins a score's bits below the sign from kShardShift.
constant constexpr uint kShardShift = 20;
static_assert(kShardBins == 1u << (31 - kShardShift), "the sharded first pass's bins are a score's top bits");

inline device uchar *indexer_select_row_scratch(device uchar *scratch, uint row) {
  return scratch + ulong(row) * BLOCK_INDEXER_SELECT_SCRATCH_ROW_BYTES;
}

// A sharded selection's dispatches run in the order hist, thresh, gather, select_tree. Each shard takes a slice of a
// row's scores.
kernel void block_indexer_select_hist_tree(device const float *scores [[buffer(0)]],
                                           device const SplashTreeRow *tree [[buffer(1)]],
                                           device const SplashLaneRows *lane_rows [[buffer(2)]],
                                           device uchar *scratch [[buffer(3)]],
                                           constant BlockIndexerTreeParams &p [[buffer(4)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
  // 2 replicas = 16 KiB (2 TGs/core on Apple9/Apple10) instead of 4 replicas = 32 KiB (1 TG/core).
  threadgroup atomic_uint hist[2][kShardBins];
  static_assert(sizeof(hist) <= 16384, "sharded histogram fits in 16 KiB threadgroup memory");
  const uint shard = group.x, batch = group.z;
  if (!indexer_lane(batch, p.lanes) || shard >= p.select_shards) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.y >= rows.rows) return;
  const uint row = rows.first + group.y, anchor = p.first_position[batch], slot = anchor + group.y;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  if (complete <= p.top_blocks) return;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  const uint w_per = (words + p.select_shards - 1) / p.select_shards;
  const uint w0 = min(shard * w_per, words), w1 = min(w0 + w_per, words);
  const uint b0 = min(w0 * 32, complete), b1 = min(w1 * 32, complete);
  for (uint i = tid; i < 2 * kShardBins; i += kShardThreads)
    atomic_store_explicit(&hist[i / kShardBins][i % kShardBins], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *s = scores + ulong(row) * p.score_stride;
  const uint replica = tid & 1u;
  uint zeros = 0;
  const auto count = [&](uint v) {
    const uint bin = (v >> kShardShift) & (kShardBins - 1);
    if (bin == 0u) ++zeros;
    else atomic_fetch_add_explicit(&hist[replica][bin], 1u, memory_order_relaxed);
  };
  const uint quads = (b1 - b0) / 4, tail = b0 + quads * 4 + tid;
  device const uint4 *s4 = reinterpret_cast<device const uint4 *>(s + b0);
  for (uint q = tid; q < quads; q += kShardThreads) {
    const uint4 vals = s4[q];
#pragma unroll
    for (uint c = 0; c < 4; ++c) count(vals[c]);
  }
  if (tail < b1) count(as_type<uint>(s[tail]));
  zeros = simd_sum(zeros);
  if (lane == 0 && zeros)
    atomic_fetch_add_explicit(&hist[replica][0], zeros, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  device uint *out_hist = reinterpret_cast<device uint *>(row_scratch) + ulong(shard) * kShardBins;
  for (uint bin = tid; bin < kShardBins; bin += kShardThreads) {
    out_hist[bin] = atomic_load_explicit(&hist[0][bin], memory_order_relaxed) +
                    atomic_load_explicit(&hist[1][bin], memory_order_relaxed);
  }
}

// Once for all gather shards; also clears the candidate count.
kernel void block_indexer_select_thresh_tree(device const SplashTreeRow *tree [[buffer(0)]],
                                             device const SplashLaneRows *lane_rows [[buffer(1)]],
                                             device uchar *scratch [[buffer(2)]],
                                             constant BlockIndexerTreeParams &p [[buffer(3)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = kShardThreads / 32;
  constexpr uint kRun = kShardBins / kShardThreads;
  threadgroup uint simd_counts[kSimdgroups];
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch];
  const uint complete = (anchor + tree[row].depth + 1) / kBlock;
  if (complete <= p.top_blocks) return;
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  device const uint *shard_hists = reinterpret_cast<device const uint *>(row_scratch);
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint bin = kShardBins - 1 - (tid * kRun + j);
    uint sum = 0;
    for (uint s_idx = 0; s_idx < p.select_shards; ++s_idx)
      sum += shard_hists[ulong(s_idx) * kShardBins + bin];
    run[j] = sum;
    local += sum;
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local + radix_offset<kShardThreads>(simd_counts, lane, sg);
  if (above < p.top_blocks && above + local >= p.top_blocks) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= p.top_blocks) {
        const uint wanted = p.top_blocks - above;
        *reinterpret_cast<device RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET) =
            {kShardBins - 1 - (tid * kRun + j), wanted, run[j] == wanted, run[j]};
        break;
      }
      above += run[j];
    }
  }
  if (tid == 0) {
    device atomic_uint *cand_count =
        reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
    atomic_store_explicit(cand_count, 0u, memory_order_relaxed);
  }
}

// Leaves the threshold bin's blocks to select_tree, for which it gathers their scores. With more than kShardMaxCands of
// them it writes nothing, and select_tree selects the row alone.
kernel void block_indexer_select_gather_tree(device const float *scores [[buffer(0)]],
                                             device const SplashTreeRow *tree [[buffer(1)]],
                                             device const SplashLaneRows *lane_rows [[buffer(2)]],
                                             device uint *mask [[buffer(3)]],
                                             device uchar *scratch [[buffer(4)]],
                                             constant BlockIndexerTreeParams &p [[buffer(5)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = kShardThreads / 32;
  const uint shard = group.x, batch = group.z;
  if (!indexer_lane(batch, p.lanes) || shard >= p.select_shards) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.y >= rows.rows) return;
  const uint row = rows.first + group.y, anchor = p.first_position[batch], slot = anchor + group.y;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  const uint w_per = (words + p.select_shards - 1) / p.select_shards;
  const uint w0 = min(shard * w_per, words), w1 = min(w0 + w_per, words);
  device uint *bits = mask + ulong(row) * p.mask_words;
  if (complete <= p.top_blocks) {
    for (uint w = w0 + tid; w < w1; w += kShardThreads) bits[w] = radix_word_bits(complete + 1, w);
    return;
  }
  device uchar *row_scratch = indexer_select_row_scratch(scratch, row);
  const RadixThreshold threshold =
      *reinterpret_cast<device const RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
  const uint tbin = threshold.bin;
  const bool all = threshold.all != 0;
  if (!all && threshold.count > kShardMaxCands) return;
  device const float *s = scores + ulong(row) * p.score_stride;
  device atomic_uint *cand_count =
      reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
  device uint2 *cands = reinterpret_cast<device uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET);
  for (uint w = w0 + sg; w < w1; w += kSimdgroups) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) : 0u;
    const uint bin = (v >> kShardShift) & (kShardBins - 1);
    const bool gt = b < complete && bin > tbin;
    const bool eq = b < complete && bin == tbin;
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(gt || (all && eq))));
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    if (!all) {
      const uint eq_mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
      if (eq_mask) {
        uint base = 0;
        if (lane == 0) base = atomic_fetch_add_explicit(cand_count, popcount(eq_mask), memory_order_relaxed);
        base = simd_broadcast_first(base);
        if (eq) {
          const uint pos = base + popcount(eq_mask & ((1u << lane) - 1u));
          if (pos < kShardMaxCands) cands[pos] = uint2(v, b);
        }
      }
    }
  }
}

// From the anchor's block on, a verify row's bitmap names the blocks of K/V slots that hold its path's attended rows,
// which it also writes as its row mask.
kernel void block_indexer_select_tree(device const float *scores [[buffer(0)]],
                                      device const SplashTreeRow *tree [[buffer(1)]],
                                      device const SplashLaneRows *lane_rows [[buffer(2)]],
                                      device uint *mask [[buffer(3)]],
                                      device uint *row_masks [[buffer(4)]],
                                      device uchar *select_scratch [[buffer(5)]],
                                      constant BlockIndexerTreeParams &p [[buffer(6)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup RadixSelectScratch scratch;
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch], slot = anchor + group.x;
  const SplashTreeRow place = tree[row];
  const uint complete = (anchor + place.depth + 1) / kBlock;
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(row) * p.mask_words;
  if (p.select_shards > 1) {
    // Unless too many scores fell in the threshold bin, the gather has written the bitmap but for that bin.
    bool done = complete <= p.top_blocks;
    if (!done) {
      device uchar *row_scratch = indexer_select_row_scratch(select_scratch, row);
      const RadixThreshold threshold =
          *reinterpret_cast<device const RadixThreshold *>(row_scratch + BLOCK_INDEXER_SELECT_META_OFFSET);
      if (threshold.all) {
        done = true;
      } else if (threshold.count <= kShardMaxCands) {
        device atomic_uint *count =
            reinterpret_cast<device atomic_uint *>(row_scratch + BLOCK_INDEXER_SELECT_COUNT_OFFSET);
        radix_select_candidates<kShardThreads>(
            reinterpret_cast<device const uint2 *>(row_scratch + BLOCK_INDEXER_SELECT_CANDS_OFFSET),
            atomic_load_explicit(count, memory_order_relaxed), int(kShardShift) - 1, threshold.bin << kShardShift,
            (kShardBins - 1) << kShardShift, threshold.wanted, bits, scratch, tid, lane, sg);
        done = true;
      }
    }
    if (!done)
      radix_select_row<kShardThreads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
                                      scratch, tid, lane, sg);
  } else {
    radix_select_row<kSelectThreads>(scores + ulong(row) * p.score_stride, complete, words, bits, p.top_blocks,
                                     scratch, tid, lane, sg);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid) return;
  uint attended = 0, depth = 0;
  for (uint rest = place.ancestors; rest; rest &= rest - 1, ++depth) {
    const uint block = (anchor + depth) / kBlock;
    if ((bits[block / 32] >> (block % 32)) & 1u) attended |= 1u << ctz(rest);
  }
  row_masks[row] = attended;
  const uint first = anchor / kBlock;
  for (uint w = first / 32; w < min(words, (slot + 1) / kBlock / 32 + 1); ++w)
    bits[w] &= w == first / 32 ? (1u << (first % 32)) - 1u : 0u;
  for (uint rest = attended; rest; rest &= rest - 1) {
    const uint block = (anchor + ctz(rest)) / kBlock;
    bits[block / 32] |= 1u << (block % 32);
  }
}
