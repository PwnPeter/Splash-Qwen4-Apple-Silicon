#pragma once
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// Where a column tile's rows lie, worked out once: row_at may load a row's route, too much for each step of the walk.
template <class Row> struct MoeColumnRows {
  Row row[GGUF_COLUMN_ROWS];
};
// noinline and row_at's by-value captures work around miscompiles under shader validation: wrong staged sums on Apple9,
// zero row pointers in the down pass on Apple10 and 11.
template <bool SumScales, class Formats, class RowAt>
__attribute__((noinline)) void moe_column_sums(Formats formats, RowAt row_at, uint rows, uint K, MoeGgufSegment s,
                                               uint column, threadgroup half2 *table,
                                               thread float (&sums)[GGUF_COLUMN_ROWS]) {
  MoeColumnRows<decltype(row_at(0u))> x;
#pragma unroll
  for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row) x.row[row] = row_at(min(row, rows - 1));
  formats(s.format, [&](auto f) {
    column_dot_rows<decltype(f), GGUF_COLUMN_ROWS, SumScales>([x](uint row) { return x.row[row]; }, rows, K, s.w0,
                                                              s.w1, s.meta, column, 0, K / 32, table, sums);
  });
}

// The fragment tile: 8 x 8 products over weights staged once a tile, with the staged tile's bits on Apple9, which has
// no unit for matmul2d. The 8-row tile stages half a group at a time: its passes take half the threadgroup memory, so
// more of their threadgroups run at once.
template <ushort Rows> constant constexpr ushort kMoeFragmentParts = Rows == 8 ? 2 : 1;
template <ushort Rows> constant constexpr uint kMoeSimdgroupStage = kStagedSimdgroupStage / kMoeFragmentParts<Rows>;
template <ushort Rows> constant constexpr uint kMoeStages = kStagedStages / kMoeFragmentParts<Rows>;
constant constexpr uint kMoeSingleStage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
constant constexpr uint kMoeSingleStages = 2 * kMoeSingleStage;

// The first of each fragment's input elements that a lane multiplies, counted from the pass's first row.
template <ushort Rows> struct MoeFragmentInputs {
  uint at[Rows / 8];
};

// gguf_fragment_steps for one simdgroup, over rows that lie anywhere; the caller has filled the pair table.
template <class F, ushort Rows, bool SingleStage = false, class Input>
inline void moe_fragment_steps(Input input, thread const MoeFragmentInputs<Rows> &rows, MoeGgufSegment s,
                               uint input_size, uint origin, threadgroup half *stages, threadgroup half2 *tl, uint lane,
                               thread StagedFragments<Rows> &acc) {
  constexpr ushort Parts = kMoeFragmentParts<Rows>, Width = GGUF_STAGED_STEP / Parts, Inputs = 4 / Parts,
                   Columns = GGUF_STAGED_COLUMNS / 8;
  const sgmatrix::Lane l = acc.lane;
  const uint steps = input_size / GGUF_STAGED_STEP;
  StagedColumn<F> weights;
  weights.begin(s.w0, s.w1, s.meta, input_size, origin, lane, 0, true);
  for (uint step = 0; step < steps; ++step) {
    staged_opened<Parts>([&](ushort part) __attribute__((always_inline)) {
      threadgroup half *stage = SingleStage ? stages : stages + (step * Parts + part) % 2 * (GGUF_STAGED_COLUMNS * Width);
      if constexpr (Parts == 1) weights.template stage<true>(step, tl, stage, lane);
      else weights.stage_half(step, part, tl, stage, lane);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (part == Parts - 1 && step + 1 < steps) weights.load(step, step + 1);
      half2 b[Inputs][Columns];
#pragma unroll
      for (ushort k = 0; k < Inputs; ++k)
#pragma unroll
        for (ushort c = 0; c < Columns; ++c) {
          threadgroup const half *at = stage + (c * 8 + l.fn) * Width + k * 8 + l.fm;
          b[k][c] = half2(at[0], at[Width]);
        }
      if constexpr (SingleStage) {
        if (step + 1 < steps || part + 1 < Parts) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      staged_opened<Rows / 8>([&](ushort r) __attribute__((always_inline)) {
        if (r >= acc.live) return;
        const auto a = input_cast<bfloat2>(input + (rows.at[r] + step * GGUF_STAGED_STEP + part * Width));
#pragma unroll
        for (ushort c = 0; c < Columns; ++c)
#pragma unroll
          for (ushort k = 0; k < Inputs; ++k) sgmatrix::mma_acc(acc.at[r][c], bfloat2(a[k * 4]), b[k][c]);
      });
    });
  }
}

// Zero sums of a tile of `rows` rows, and where its lane's inputs start; row_at(i) is the i-th row's index in the
// input. A last fragment repeats the tile's last row, whose extra sums no one stores.
template <ushort Rows, class RowAt>
inline StagedFragments<Rows> moe_fragment_tile(uint rows, uint input_size, uint lane, RowAt row_at,
                                               thread MoeFragmentInputs<Rows> &inputs) {
  StagedFragments<Rows> acc{{}, sgmatrix::lane_map(lane), (rows + 7) / 8};
  gguf_zero(acc);
#pragma unroll
  for (ushort r = 0; r < Rows / 8; ++r)
    inputs.at[r] = row_at(min(uint(r * 8 + acc.lane.fm), rows - 1)) * input_size + acc.lane.fn;
  return acc;
}

// A gate/up pass's sums times their scales: the gate's simdgroup parks them in `gate` as bf16, and the up's gives
// store(row, column, v) the activation of each live row.
template <class Activation, ushort Rows, class Store>
__attribute__((always_inline)) inline void moe_fragment_activation(thread StagedFragments<Rows> &acc, uint rows,
                                                                   float scale, bool up, threadgroup bfloat *gate,
                                                                   Store store) {
  if (!up) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      gate[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!up) return;
  gguf_elements(acc, [&](uint row, uint column, float v) {
    if (row < rows)
      store(row, column, bfloat(Activation::value(float(bfloat(v * scale)),
                                                  float(gate[row * GGUF_STAGED_COLUMNS + column]))));
  });
}

// A chained down tile may read only its live rows: the next expert may still be writing its own.
template <ushort Rows, bool Chained>
inline auto moe_tile_input_rows(uint live) {
  if constexpr (Chained) return dextents<int, 1>{int(live)};
  else return extents<int, Rows>{};
}

struct MoePlainSum {
  static float value(float v) { return v; }
};
// Projection: 0 gate, 1 up, 2 down (metal/abi/MoE.h). Threadgroup (x, y) computes 64 columns of tile y, 32 a simdgroup;
// store(o, v) must round v, the fp32 sum's Epilogue::value, to bf16.
template <ushort Rows, uint Shared, uint Projection, bool Chained = false, class Epilogue = MoePlainSum, class Store,
          class Formats = any_quant_format, class Input>
inline void moe_gguf_expert_tile(Input input, device const MoeTileDescriptor *tiles,
                                 device const uint *tile_count, device uchar *sw0, device uchar *sw1,
                                 device uchar *smeta, device const uint *slots, device const float *expert_scales,
                                 constant MoeGgufExpertParams &p, constant ulong *chunks, uint2 group,
                                 uint simd_lane, uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
                                 Store store, Formats formats = Formats(), bool column_tiles = true) {
  static_assert(Chained == kCoherentInput<Input>, "a chained down pass must read coherent intermediates");
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  auto x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kMoeSimdgroupStage<Rows>;
  if (column_tiles && moe_column_tile(tiles, t)) {
    formats(s.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    });
    const uint K = p.input_size;
    float sums[GGUF_COLUMN_ROWS];
    moe_column_sums<false>(formats, [x, K](uint row) { return x + ulong(row) * K; }, tile.rows, K, s,
                           origin + simd_lane, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      store(out + ulong(row) * p.output_size + origin + simd_lane, Epilogue::value(sums[row] * scale));
    return;
  }
  if constexpr (Rows == 8) {
    MoeFragmentInputs<Rows> inputs;
    auto acc = moe_fragment_tile(tile.rows, p.input_size, simd_lane, [](uint row) { return row; }, inputs);
    formats(s.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
      moe_fragment_steps<decltype(f)>(x, inputs, s, p.input_size, origin, my, tl, simd_lane, acc);
    });
    gguf_elements(acc, [&](uint row, uint column, float v) {
      if (row < tile.rows) store(out + ulong(row) * p.output_size + origin + column, Epilogue::value(v * scale));
    });
  } else {
    const uint steps = p.input_size / GGUF_STAGED_STEP;
    const auto run = [&](auto rows) {
      constexpr ushort R = decltype(rows)::value;
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
      gguf_zero(acc);
      staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl, simd_group * 32 + simd_lane, simd_lane,
          0, steps, 0, acc, formats, moe_tile_input_rows<R, Chained>(tile.rows));
      // A partial tile parks its sums in the stage, which the products no longer read.
      if (tile.rows == R) {
        gguf_elements(acc, [&](uint row, uint column, float v) {
          store(out + ulong(row) * p.output_size + origin + column, Epilogue::value(v * scale));
        });
        return;
      }
      static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                    "the sums fit a stage");
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      // Every simdgroup of the threadgroup reaches this barrier: tile.rows is the threadgroup's.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gguf_elements(acc, [&](uint row, uint column, float v) {
        park[row * GGUF_STAGED_COLUMNS + column] = bfloat(Epilogue::value(v * scale));
      });
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint row = 0; row < tile.rows; ++row)
        store(out + ulong(row) * p.output_size + origin + simd_lane,
              float(park[row * GGUF_STAGED_COLUMNS + simd_lane]));
    };
    moe_live_rows<Rows>(tile.rows, run);
  }
}
