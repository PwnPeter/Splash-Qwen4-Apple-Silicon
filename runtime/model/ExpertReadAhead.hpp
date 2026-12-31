#pragma once

#include "model/SlotIndex.hpp"

#include <cstdint>
#include <span>

namespace splash::model {

// Decode has room for a single guess. Equivalent to taking the first absent id
// after a stable descending sort. Strict comparison preserves first-route ties.
template <class Score>
std::span<const uint32_t> firstMissingExpert(std::span<const uint32_t> order, std::span<const uint32_t> slots,
                                             std::span<const Score> scores) noexcept {
  const uint32_t *best = nullptr;
  for (const uint32_t &id : order)
    if (slots[id] == kNoSlot && (!best || scores[id] > scores[*best]))
      best = &id;
  return best ? std::span<const uint32_t>{best, 1} : std::span<const uint32_t>{};
}

} // namespace splash::model
