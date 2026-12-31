// A prompt's GGUF expert passes on GPUs without neural accelerators (ops::selectMoe): 8 x 8 products over weights
// staged once a tile. A lane loads its own rows, so the gate/up pass reads the step's rows in place, through their
// routes.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"

constant constexpr ushort kMoeFragmentRows = 32, kMoeFragments = kMoeFragmentRows / 8;
using MoeFragmentSums = StagedFragments<kMoeFragmentRows>;

// The first of each fragment's input elements that a lane multiplies, counted from the pass's first row.
struct MoeFragmentInputs {
  uint at[kMoeFragments];
};

// gguf_fragment_steps for one simdgroup, over rows that lie anywhere.
template <class F>
inline void moe_fragment_steps(device const bfloat *input, thread const MoeFragmentInputs &rows, MoeGgufSegment s,
                               uint input_size, uint origin, threadgroup half *stages, threadgroup half2 *tl, uint lane,
                               thread MoeFragmentSums &acc) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP, Columns = GGUF_STAGED_COLUMNS / 8, Inputs = 4;
  const sgmatrix::Lane l = acc.lane;
  const uint steps = input_size / GGUF_STAGED_STEP;
  if (quant_pair_entries<F>(tl, lane, 32)) simdgroup_barrier(mem_flags::mem_threadgroup);
  StagedColumn<F> weights;
  weights.begin(s.w0, s.w1, s.meta, input_size, origin, lane, 0, true);
  for (uint step = 0; step < steps; ++step) {
    threadgroup half *stage = stages + step % 2 * Stage;
    weights.template stage<true>(step, tl, stage, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) weights.load(step, step + 1);
    staged_opened<GGUF_STAGED_STEP / (8 * Inputs)>([&](ushort part) __attribute__((always_inline)) {
      const uint first = part * 8 * Inputs;
      half2 b[Inputs][Columns];
#pragma unroll
      for (ushort k = 0; k < Inputs; ++k)
#pragma unroll
        for (ushort c = 0; c < Columns; ++c) {
          threadgroup const half *at = stage + (c * 8 + l.fn) * GGUF_STAGED_STEP + first + k * 8 + l.fm;
          b[k][c] = half2(at[0], at[GGUF_STAGED_STEP]);
        }
      staged_opened<kMoeFragments>([&](ushort r) __attribute__((always_inline)) {
        if (r >= acc.live) return;
        device const bfloat2 *a =
            reinterpret_cast<device const bfloat2 *>(input + (rows.at[r] + step * GGUF_STAGED_STEP + first));
#pragma unroll
        for (ushort c = 0; c < Columns; ++c)
#pragma unroll
          for (ushort k = 0; k < Inputs; ++k) sgmatrix::mma_acc(acc.at[r][c], a[k * 4], b[k][c]);
      });
    });
  }
}

// Zero sums of a tile of `rows` rows, and where its lane's inputs start; row_at(i) is the i-th row's index in the
// input. A last fragment repeats the tile's last row, whose extra sums no one stores.
template <class RowAt>
inline MoeFragmentSums moe_fragment_tile(uint rows, uint input_size, uint lane, RowAt row_at,
                                         thread MoeFragmentInputs &inputs) {
  MoeFragmentSums acc{{}, sgmatrix::lane_map(lane), (rows + 7) / 8};
  gguf_zero(acc);
#pragma unroll
  for (ushort r = 0; r < kMoeFragments; ++r)
    inputs.at[r] = row_at(min(uint(r * 8 + acc.lane.fm), rows - 1)) * input_size + acc.lane.fn;
  return acc;
}

// The sums of an expert's only tile of one or two rows (moe_column_tile), bitwise the staged passes' column tile.
template <class Formats, class RowAt>
inline void moe_fragment_column(Formats formats, RowAt row_at, uint rows, uint input_size, MoeGgufSegment s,
                                uint origin, threadgroup half2 *tl, uint lane,
                                thread float (&sums)[GGUF_COLUMN_ROWS]) {
  formats(s.format, [&](auto f) {
    if (quant_pair_entries<decltype(f)>(tl, lane, 32)) simdgroup_barrier(mem_flags::mem_threadgroup);
  });
  moe_column_sums<false>(formats, row_at, rows, input_size, s, origin + lane, tl, sums);
}

// Threadgroup (x, y) computes 32 columns of tile y: simdgroup 0 the gate, which it leaves in its stage as bf16, 1 the
// up and the activation.
template <uint Shared, class Activation>
kernel void moe_expert_gguf_fragment_gate_up(
    device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]], device uchar *gsw1 [[buffer(4)]],
    device uchar *gsmeta [[buffer(5)]], device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]], device const uint *slots [[buffer(10)]],
    device const float *expert_scales [[buffer(11)]], device const uint *grouped_routes [[buffer(12)]],
    constant MoeGgufGateUpParams &p [[buffer(13)]], constant ulong *chunks [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages];
  threadgroup half2 tl[2 * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const bool up = simd_group == 1;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  const MoeGgufSegment s =
      moe_gate_up_segment<Shared>(up, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  device bfloat *out = output + ulong(tile.first_row) * p.output_size + origin;
  threadgroup half2 *table = tl + simd_group * kQuantPairTableEntries;
  if (moe_column_tile(tiles, t)) {
    const uint K = p.input_size, per_row = p.routes_per_row;
    device const uint *routes = grouped_routes + tile.first_row;
    float sums[GGUF_COLUMN_ROWS];
    moe_fragment_column(moe_formats<4>(), [=](uint row) { return input + ulong(routes[row] / per_row) * K; },
                        tile.rows, K, s, origin, table, simd_lane, sums);
    if (!up)
      for (uint row = 0; row < tile.rows; ++row)
        gate[row * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sums[row] * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up)
      for (uint row = 0; row < tile.rows; ++row)
        out[row * p.output_size + simd_lane] = bfloat(Activation::value(
            float(bfloat(sums[row] * scale)), float(gate[row * GGUF_STAGED_COLUMNS + simd_lane])));
    return;
  }
  MoeFragmentInputs inputs;
  MoeFragmentSums acc = moe_fragment_tile(tile.rows, p.input_size, simd_lane, [&](uint row) {
    return grouped_routes[tile.first_row + row] / p.routes_per_row;
  }, inputs);
  moe_formats<4>()(s.format, [&](auto f) {
    moe_fragment_steps<decltype(f)>(input, inputs, s, p.input_size, origin, stage + simd_group * kStagedSimdgroupStage,
                                    table, simd_lane, acc);
  });
  if (!up) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      gate[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!up) return;
  gguf_elements(acc, [&](uint row, uint column, float v) {
    if (row < tile.rows)
      out[row * p.output_size + column] = bfloat(
          Activation::value(float(bfloat(v * scale)), float(gate[row * GGUF_STAGED_COLUMNS + column])));
  });
}
using MoeFragmentGateUpKernel = decltype(moe_expert_gguf_fragment_gate_up<1, MoeSiluGate>);
template [[host_name("moe_expert_gguf_fragment_gate_up")]] kernel MoeFragmentGateUpKernel
    moe_expert_gguf_fragment_gate_up<1, MoeSiluGate>;
template [[host_name("moe_expert_gguf_fragment_gate_up_s2")]] kernel MoeFragmentGateUpKernel
    moe_expert_gguf_fragment_gate_up<2, MoeSiluGate>;
template [[host_name("moe_expert_gguf_fragment_gate_up_s0_softcap4_25")]] kernel MoeFragmentGateUpKernel
    moe_expert_gguf_fragment_gate_up<0, SoftcappedSwiglu<4, 25>>;

// Threadgroup (x, y) computes 64 columns of tile y, 32 a simdgroup.
template <uint Shared>
kernel void moe_expert_gguf_fragment_down(
    device const bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]], device uchar *sw1 [[buffer(4)]],
    device uchar *smeta [[buffer(5)]], device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
    device const float *expert_scales [[buffer(8)]], constant MoeGgufExpertParams &p [[buffer(9)]],
    constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half stage[kStagedStages];
  threadgroup half2 tl[2 * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device const bfloat *rows = input + ulong(tile.first_row) * p.input_size;
  device bfloat *out = output + ulong(tile.first_row) * p.output_size + origin;
  threadgroup half2 *table = tl + simd_group * kQuantPairTableEntries;
  if (moe_column_tile(tiles, t)) {
    const uint K = p.input_size;
    float sums[GGUF_COLUMN_ROWS];
    moe_fragment_column(moe_formats<2>(), [=](uint row) { return rows + ulong(row) * K; }, tile.rows, K, s, origin,
                        table, simd_lane, sums);
    for (uint row = 0; row < tile.rows; ++row) out[row * p.output_size + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  MoeFragmentInputs inputs;
  MoeFragmentSums acc = moe_fragment_tile(tile.rows, p.input_size, simd_lane, [](uint row) { return row; }, inputs);
  moe_formats<2>()(s.format, [&](auto f) {
    moe_fragment_steps<decltype(f)>(rows, inputs, s, p.input_size, origin, stage + simd_group * kStagedSimdgroupStage,
                                    table, simd_lane, acc);
  });
  gguf_elements(acc, [&](uint row, uint column, float v) {
    if (row < tile.rows) out[row * p.output_size + column] = bfloat(v * scale);
  });
}
using MoeFragmentDownKernel = decltype(moe_expert_gguf_fragment_down<1>);
template [[host_name("moe_expert_gguf_fragment_down")]] kernel MoeFragmentDownKernel
    moe_expert_gguf_fragment_down<1>;
template [[host_name("moe_expert_gguf_fragment_down_s2")]] kernel MoeFragmentDownKernel
    moe_expert_gguf_fragment_down<2>;
template [[host_name("moe_expert_gguf_fragment_down_s0")]] kernel MoeFragmentDownKernel
    moe_expert_gguf_fragment_down<0>;
