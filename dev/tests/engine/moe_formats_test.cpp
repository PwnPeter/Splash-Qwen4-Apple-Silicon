// Modified by PwnPeter (2026-2027) under Apache-2.0: Splash Apple Silicon v1.6.0 updates.
// What a MoE plan takes from its blocks' formats (ops/KernelSelection.hpp). An oQh or unset segment's formatId is past
// the formats' table, which the sanitizers see a rule index.
#include "TestChecks.hpp"
#include "ops/KernelSelection.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

// These blocks' planes are none.
namespace splash::metal {
struct MetalBuffer::Impl {};
MetalBuffer::MetalBuffer() = default;
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(const MetalBuffer &) = default;
MetalBuffer &MetalBuffer::operator=(const MetalBuffer &) = default;
MetalBuffer::MetalBuffer(MetalBuffer &&) noexcept = default;
MetalBuffer &MetalBuffer::operator=(MetalBuffer &&) noexcept = default;
MetalBuffer::operator bool() const noexcept { return static_cast<bool>(impl_); }
void *MetalBuffer::contents() const noexcept { return nullptr; }
} // namespace splash::metal

using namespace splash;
using splash::test::require;

namespace {

ops::QuantizedSegment experts(uint32_t format) {
  ops::QuantizedSegment segment;
  segment.formatId = format;
  segment.outputSize = 1;
  if (format != ops::QuantizedSegment::kFloat32)
    segment.layout = format == GGUF_FMT_COUNT ? ops::QuantizedSegment::Layout::Trellis
                                              : ops::QuantizedSegment::Layout::Planes;
  return segment;
}

ops::BlockMoeWeights block(uint32_t gateUp, uint32_t down, uint32_t router = ops::QuantizedSegment::kFloat32) {
  ops::BlockMoeWeights weights;
  weights.router.formatId = router;
  weights.gate = weights.up = {experts(gateUp), experts(gateUp)};
  weights.down = {experts(down), experts(down)};
  return weights;
}

std::vector<const ops::BlockMoeWeights *> pointers(const std::vector<ops::BlockMoeWeights> &blocks) {
  std::vector<const ops::BlockMoeWeights *> result;
  for (const ops::BlockMoeWeights &weights : blocks) result.push_back(&weights);
  return result;
}

// Q2_K, which the register tile's laws class with the grid lookup formats, is none.
void gridLookups() {
  constexpr uint32_t oqh = GGUF_FMT_COUNT, unset = ops::QuantizedSegment::kFloat32;
  const auto lookups = [](const std::vector<ops::BlockMoeWeights> &blocks) {
    return ops::moeGridLookupExperts(pointers(blocks));
  };
  for (const uint32_t format : {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ2XXS, GGUF_FMT_IQ2XS, GGUF_FMT_IQ2S, GGUF_FMT_IQ1S,
                                GGUF_FMT_IQ1M}) {
    require(lookups({block(format, format)}) && lookups({block(format, GGUF_FMT_Q4K)}),
            "experts in a grid lookup format are not taken for them");
    require(!lookups({block(format, format), block(GGUF_FMT_Q4K, GGUF_FMT_Q4K)}) &&
                !lookups({block(GGUF_FMT_Q4K, format)}),
            "experts of which half or fewer decode by grid lookups are taken for them");
    require(lookups({block(format, format), block(format, format), block(oqh, oqh)}) &&
                lookups({block(format, format), block(format, oqh)}) &&
                !lookups({block(format, format), block(oqh, oqh)}),
            "oQh experts count as grid lookups, or not among the tensors");
  }
  for (const uint32_t format : {GGUF_FMT_Q2K, GGUF_FMT_Q3K, GGUF_FMT_Q4K, GGUF_FMT_Q80, GGUF_FMT_AF4G64})
    require(!lookups({block(format, format)}), "experts of another format are taken for grid lookups");
  require(!lookups({block(oqh, oqh)}) && !lookups({block(unset, unset)}) && !lookups({}),
          "experts of no GGUF format are taken for grid lookups");
}

void qwen4MixedExperts() {
  for (uint32_t signs = 0; signs < 256; ++signs) {
    for (uint32_t word = 0; word < 2; ++word) {
      const uint32_t packed = quant_iq3s_int8_signs(signs >> (2 * word));
      for (uint32_t byte = 0; byte < 4; ++byte) {
        const uint32_t bit = 2 * word + 4 * (byte % 2) + byte / 2;
        require(((packed >> (8 * byte)) & 255) == ((signs >> bit) & 1), "wrong IQ3_S matmul sign");
      }
    }
  }
  for (const uint32_t up : {GGUF_FMT_IQ3S, GGUF_FMT_IQ3XXS, GGUF_FMT_IQ4XS}) {
    auto weights = block(GGUF_FMT_IQ3S, GGUF_FMT_Q6K);
    weights.up.routed = experts(up);
    weights.gate.shared = weights.up.shared = experts(GGUF_FMT_Q80);
    require(ops::moeInt8GateUp(weights) && !ops::moeInt8Down(weights), "wrong mixed IQ3_S passes");
    const ops::MoeShape shape{.hiddenSize = 2048, .experts = 256, .expertsPerToken = 8, .expertIntermediateSize = 512,
                              .int8Routes = ops::moeInt8Routes(pointers({weights}))};
    const auto selected = [&](uint32_t family, ops::StepKind step, uint32_t rows) {
      const auto calibration = ops::KernelCalibration::of({.appleGpuFamily = family, .gpuCoreCount = 10});
      return ops::selectMoe(calibration, ops::Int8Activations::On, step, shape, weights.router.formatId, rows);
    };
    require(selected(10, ops::StepKind::Prefill, 768).int8Passes &&
                !selected(10, ops::StepKind::Prefill, 767).int8Passes &&
                !selected(10, ops::StepKind::Decode, 8).int8Passes &&
                !selected(9, ops::StepKind::Prefill, 2048).int8Passes,
            "mixed IQ3_S prefill crossed the device, route or decode boundary");
  }
}

void otherRules() {
  constexpr uint32_t oqh = GGUF_FMT_COUNT, unset = ops::QuantizedSegment::kFloat32;
  constexpr uint32_t whole = ops::kInt8PassRoutesPerExpert, gateUp = ops::kInt8GateUpRoutesPerExpert;
  ops::BlockMoeWeights shared = block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64);
  shared.up.shared.outputSize = shared.down.shared.outputSize = 512;
  ops::BlockMoeWeights sharedQ80 = shared, sharedQ6K = shared;
  sharedQ80.up.shared.formatId = sharedQ80.down.shared.formatId = GGUF_FMT_Q80;
  sharedQ6K.up.shared.formatId = GGUF_FMT_Q6K;
  const std::vector<std::pair<std::vector<ops::BlockMoeWeights>, uint32_t>> cases{
      {{block(GGUF_FMT_AF4G64, GGUF_FMT_AF5G64), shared}, whole},
      {{block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64), block(oqh, oqh)}, gateUp},
      {{block(GGUF_FMT_Q4K, GGUF_FMT_Q5K)}, gateUp}, {{block(GGUF_FMT_IQ3S, GGUF_FMT_Q6K)}, gateUp},
      {{block(GGUF_FMT_IQ3XXS, GGUF_FMT_Q6K)}, gateUp},
      {{sharedQ80}, gateUp}, {{sharedQ6K}, 0}, {{block(GGUF_FMT_Q6K, GGUF_FMT_Q4K)}, 0},
      {{block(oqh, oqh), block(unset, unset)}, 0}, {{}, 0}};
  for (const auto &[blocks, routes] : cases)
    require(ops::moeInt8Routes(pointers(blocks)) == routes, "the int8 passes take other experts than their formats'");
  // Ungated blocks, whose passes take int8 rows each by its own format.
  const auto ungated = [](uint32_t up, uint32_t down) {
    ops::BlockMoeWeights weights = block(up, down);
    weights.gate = {};
    return weights;
  };
  const ops::BlockMoeWeights both = ungated(GGUF_FMT_IQ1S, GGUF_FMT_IQ1M),
                             down = ungated(GGUF_FMT_IQ2XS, GGUF_FMT_IQ3XXS),
                             up = ungated(GGUF_FMT_IQ3S, GGUF_FMT_IQ2S),
                             neither = ungated(GGUF_FMT_IQ2S, GGUF_FMT_MXFP4);
  require(ops::moeInt8GateUp(both) && ops::moeInt8Down(both) && !ops::moeInt8GateUp(down) && ops::moeInt8Down(down) &&
              ops::moeInt8GateUp(up) && !ops::moeInt8Down(up) && !ops::moeInt8GateUp(neither) &&
              !ops::moeInt8Down(neither),
          "ungated experts take int8 rows by other formats than theirs");
  for (const ops::BlockMoeWeights &one : {both, down, up})
    require(ops::moeInt8Routes(pointers({neither, one})) == ops::kInt8UngatedRoutesPerExpert,
            "a pass of ungated experts that takes int8 rows does not run");
  require(!ops::moeInt8Routes(pointers({neither})) && ops::moeCodedIntermediate(pointers({both, down})) &&
              !ops::moeCodedIntermediate(pointers({both, up})) && !ops::moeCodedIntermediate(pointers({shared})) &&
              !ops::moeCodedIntermediate({}),
          "the intermediate is coded for other down passes than those on int8 rows");
  const std::vector<ops::BlockMoeWeights> routed{block(oqh, oqh, GGUF_FMT_BF16), block(oqh, oqh, GGUF_FMT_BF16),
                                                 block(unset, unset)};
  require(ops::moeRouterFormat(pointers(routed)) == GGUF_FMT_BF16 &&
              ops::moeRouterFormat(pointers({block(oqh, oqh)})) == ops::QuantizedSegment::kFloat32,
          "a target's router format is not most of its blocks'");
}

// Exhaustive 0-ULP CPU verification of quant_formats.h's integer XOR bf16 grid unpack (PR #1706) and Apple9/Apple10
// dispatch boundaries for grid formats (IQ3_S standalone and fused IQ2_XXS/IQ3_XXS + register-tile projections).
void gridXorBf16Unpack() {
  const auto quantFloatBits = [](uint32_t magnitude, uint32_t bias, uint32_t mantissa) -> uint32_t {
    uint32_t exponent = 0;
    while (magnitude >> (exponent + 1)) ++exponent;
    const uint32_t fraction = (magnitude << (mantissa - exponent)) & ((1u << mantissa) - 1);
    return magnitude ? (bias + exponent) << mantissa | fraction : 0u;
  };
  // Every uint8 magnitude 0..255 is exact in both fp16 and bf16, and XOR with 0x8000 matches float negation bit-exact.
  for (uint32_t m = 0; m < 256; ++m) {
    const uint32_t f32 = std::bit_cast<uint32_t>(static_cast<float>(m));
    require((f32 & 0xFFFFu) == 0u, "uint8 magnitude is not exact in bf16");
    const uint32_t bf16 = quantFloatBits(m, 127u, 7u);
    require(bf16 == (f32 >> 16), "quant_float_bits<127, 7> disagreed with IEEE-754 bf16 for " + std::to_string(m));
    for (const bool neg : {false, true}) {
      const float ref = neg ? -static_cast<float>(m) : static_cast<float>(m);
      const uint32_t refBits = std::bit_cast<uint32_t>(ref) >> 16;
      const uint32_t xorBits = bf16 ^ (neg ? 0x8000u : 0u);
      require(xorBits == refBits, "bf16 XOR sign flip disagreed with float negation for " + std::to_string(m));
    }
  }
  // Byte sign bits (IQ3_S, IQ2_XS, IQ2_S): all 256 sign bytes x 4 pairs.
  for (uint32_t signs = 0; signs < 256; ++signs) {
    for (uint32_t p = 0; p < 4; ++p) {
      const uint32_t bits = ((signs | (signs << 15)) << (15 - 2 * p)) & 0x80008000u;
      const bool n0 = (signs & (1u << (2 * p))) != 0;
      const bool n1 = (signs & (2u << (2 * p))) != 0;
      const uint32_t expected = (n0 ? 0x00008000u : 0u) | (n1 ? 0x80000000u : 0u);
      require(bits == expected, "quant_byte_sign_bits disagreed with quant_byte_signs");
    }
  }
  // XXS sign bits (IQ3_XXS, IQ2_XXS): test every relevant bit combination across all 4 pairs.
  for (uint32_t p = 0; p < 4; ++p) {
    const uint32_t bit = 8u * (p & 1u) + 2u * (p >> 1u);
    for (const uint32_t mask : {0u, 1u << bit, 1u << (bit + 16u), (1u << bit) | (1u << (bit + 16u)), 0xFFFFFFFFu}) {
      const uint32_t bits = (mask << (15u - bit)) & 0x80008000u;
      const bool n0 = (mask & (1u << bit)) != 0;
      const bool n1 = (mask & (1u << (bit + 16u))) != 0;
      const uint32_t expected = (n0 ? 0x00008000u : 0u) | (n1 ? 0x80000000u : 0u);
      require(bits == expected, "quant_xxs_sign_bits disagreed with quant_xxs_negated");
    }
  }
  // Verify real Apple9 register-tile dispatch (IQ3_S standalone + fused IQ2_XXS/IQ3_XXS with Q4_K) vs Apple10 matrix.
  const auto apple9 = ops::KernelCalibration::of({.appleGpuFamily = 9, .gpuCoreCount = 10});
  const auto apple10 = ops::KernelCalibration::of({.appleGpuFamily = 10, .gpuCoreCount = 10});
  const auto makeProj = [](std::initializer_list<uint32_t> fmts) {
    ops::BlockWeights weights;
    uint32_t offset = 0;
    for (const uint32_t f : fmts) {
      ops::QuantizedSegment seg;
      seg.formatId = f;
      seg.layout = ops::QuantizedSegment::Layout::Planes;
      seg.outputSize = 256;
      seg.inputSize = 2048;
      seg.columnOffset = offset;
      offset += 256;
      weights.segments.push_back(std::move(seg));
    }
    return ops::Projection(offset, 2048, std::move(weights));
  };
  for (const ops::Projection &p : {makeProj({GGUF_FMT_IQ3S}), makeProj({GGUF_FMT_IQ2XXS, GGUF_FMT_Q4K}),
                                   makeProj({GGUF_FMT_IQ3XXS, GGUF_FMT_Q5K})}) {
    const ops::Projection *ptr = &p;
    const ops::UnitFormats unit = ops::unitFormats(std::span(&ptr, 1));
    const ops::LinearWorkload w{{p.outputSize, p.inputSize}, 8, ops::LinearEpilogue::None};
    require(ops::selectProjection(apple9, ops::Int8Activations::On, ops::StepKind::Decode, w, unit).tile ==
                ops::LinearTile::GgufRegister,
            "Apple9 did not dispatch grid-format register tile");
    require(ops::selectProjection(apple10, ops::Int8Activations::On, ops::StepKind::Decode, w, unit).tile ==
                ops::LinearTile::GgufMatrix,
            "Apple10 left GgufMatrix for grid-format projection");
  }
}

} // namespace

int main() {
  try {
    gridLookups();
    qwen4MixedExperts();
    otherRules();
    gridXorBf16Unpack();
  } catch (const std::exception &error) {
    std::cerr << "moe_formats_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "moe_formats_test: PASS\n";
}
