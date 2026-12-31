// A prompt's GGUF expert passes on GPUs without neural accelerators (ops::selectMoe), on fragment tiles of 32 rows. A
// lane loads its own rows, so the gate/up pass reads the step's rows in place, through their routes.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"

constant constexpr ushort kMoeFragmentRows = 32;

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
  alignas(16) threadgroup half stage[kMoeSingleStages];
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
  MoeFragmentInputs<kMoeFragmentRows> inputs;
  auto acc = moe_fragment_tile(tile.rows, p.input_size, simd_lane, [&](uint row) {
    return grouped_routes[tile.first_row + row] / p.routes_per_row;
  }, inputs);
  moe_formats<4>()(s.format, [&](auto f) {
    if (quant_pair_entries<decltype(f)>(table, simd_lane, 32)) simdgroup_barrier(mem_flags::mem_threadgroup);
    moe_fragment_steps<decltype(f), kMoeFragmentRows, true>(
        input, inputs, s, p.input_size, origin, stage + simd_group * kMoeSingleStage, table, simd_lane, acc);
  });
  moe_fragment_activation<Activation>(acc, tile.rows, scale, up, gate, [&](uint row, uint column, bfloat v) {
    out[row * p.output_size + column] = v;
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
  threadgroup half2 tl[kQuantPairTableEntries];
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
  moe_formats<2>()(s.format, [&](auto f) {
    quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  });
  if (moe_column_tile(tiles, t)) {
    const uint K = p.input_size;
    float sums[GGUF_COLUMN_ROWS];
    moe_column_sums<false>(moe_formats<2>(), [=](uint row) { return rows + ulong(row) * K; }, tile.rows, K, s,
                           origin + simd_lane, tl, sums);
    for (uint row = 0; row < tile.rows; ++row) out[row * p.output_size + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  MoeFragmentInputs<kMoeFragmentRows> inputs;
  auto acc = moe_fragment_tile(tile.rows, p.input_size, simd_lane, [](uint row) { return row; }, inputs);
  moe_formats<2>()(s.format, [&](auto f) {
    moe_fragment_steps<decltype(f)>(rows, inputs, s, p.input_size, origin, stage + simd_group * kStagedSimdgroupStage,
                                    tl, simd_lane, acc);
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
