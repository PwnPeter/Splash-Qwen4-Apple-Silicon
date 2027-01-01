#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::model {
namespace {

// Slots, 2 KB a request.
constexpr size_t kInitialSlots = 256;

} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitialSlots) {}

// The root takes the minimum match in one step. Every token of the key is verified, as hashes collide.
size_t LookupIndex::locate(uint32_t parent, uint32_t pos) const noexcept {
  static_assert(kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const uint32_t token = tokens_[pos - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{tokens_[pos - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{tokens_[pos - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return at;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == tokens_[pos - 1] && tokens_[prev - 2] == tokens_[pos - 2])))
      return at;
  }
}

void LookupIndex::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, latest(e.child))] = e;
}

void LookupIndex::extend(uint32_t pos) {
  // A token adds at most one table entry.
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    auto &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.token == token)
      link = &node.first.child;
    else if (parent && node.second.token == token)
      link = &node.second.child;
    else {
      auto &edge = table_[locate(parent, pos)];
      if (!edge.child) {
        edge = {parent, kLeaf | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latest(child);
    const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
    uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
    while (common < depth && tokens_[pos - common] == tokens_[old - common])
      ++common;
    // The latest end under this edge wins a tie; descending can only improve the match.
    match_ = {common, old};
    if ((child & kLeaf) && common == depth) {
      // The newer leaf wins every match the old one could.
      *link = kLeaf | pos;
      return;
    }
    if (common < depth) {
      // Replace the link before push_back can invalidate it.
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, {tokens_[old - common], child}, {tokens_[pos - common], kLeaf | pos}});
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::markPrompt(uint32_t promptLength) noexcept {
  cursor_ = {};
  renames_ = {};
  renames_.prompt = promptLength;
}

template <class At>
LookupIndex::Match LookupIndex::searchReadOnly(const At &at, size_t pos) const noexcept {
  Match best;
  if (pos < kMinimumMatch)
    return best;
  if (tokens_.size() >= kMinimumMatch) {
    const size_t mask = table_.size() - 1;
    uint32_t parent = 0;
    for (;;) {
      const Node &node = nodes_[parent];
      if (pos < node.depth)
        break;
      const uint32_t token = at(pos - node.depth);
      uint32_t child = 0;
      if (parent && node.first.token == token)
        child = node.first.child;
      else if (parent && node.second.token == token)
        child = node.second.child;
      else {
        uint64_t key = (uint64_t{parent} << 32) | token;
        if (!parent) {
          key ^= uint64_t{at(pos - 1)} * 0xbf58476d1ce4e5b9ULL;
          key ^= uint64_t{at(pos - 2)} * 0x94d049bb133111ebULL;
        }
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
        for (size_t slot = (key ^ (key >> 31)) & mask;; slot = (slot + 1) & mask) {
          const Edge e = table_[slot];
          if (!e.child)
            break;
          if (e.parent != parent)
            continue;
          const uint32_t prev = latest(e.child);
          if (tokens_[prev - node.depth] == token &&
              (parent || (tokens_[prev - 1] == at(pos - 1) && tokens_[prev - 2] == at(pos - 2)))) {
            child = e.child;
            break;
          }
        }
      }
      if (!child)
        break;
      const uint32_t old = latest(child);
      const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
      uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
      while (common < depth && common <= pos && tokens_[old - common] == at(pos - common))
        ++common;
      best = {common, old};
      if ((child & kLeaf) || common < depth)
        break;
      parent = child;
    }
  }
  // Check any hypothetical positions in [tokens_.size(), pos) (most recent first so equal lengths keep the newest).
  for (size_t e = pos; e-- > tokens_.size();) {
    uint32_t len = 0;
    const uint32_t cap = static_cast<uint32_t>(std::min<size_t>(kLongestMatch, e + 1));
    while (len < cap && at(e - len) == at(pos - len))
      ++len;
    if (len >= kMinimumMatch && (len > best.length || (len == best.length && e > best.end)))
      best = {len, static_cast<uint32_t>(e)};
  }
  return best;
}

template <class At>
uint32_t LookupIndex::expect(Cursor &c, const Renames &r, const At &at, size_t end) noexcept {
  const size_t stop = std::min<size_t>(end, r.prompt); // an old name stands whole in the prompt
  const bool enter = c.rename < 0 && c.next < stop;
  for (uint32_t i = 0, longest = 0; enter && i < kRenames; ++i) {
    const Rename &x = r.kept[i];
    if (x.nFrom <= longest)
      continue; // of old names that start alike, the longest wins
    uint32_t k = 0;
    while (k < x.nFrom && size_t{c.next} + k < stop && at(size_t{c.next} + k) == x.from[k])
      ++k;
    if (k == x.nFrom) {
      c.rename = static_cast<int32_t>(i);
      longest = k;
    }
  }
  return c.rename < 0 ? at(c.next) : r.kept[static_cast<size_t>(c.rename)].to[c.written];
}

template <class At>
bool LookupIndex::follow(Cursor &c, const Renames &r, uint32_t token, const At &at, size_t end) noexcept {
  if (c.next >= end || expect(c, r, at, end) != token)
    return false;
  ++c.match;
  if (c.rename < 0) {
    ++c.next;
  } else {
    const Rename &x = r.kept[static_cast<size_t>(c.rename)];
    if (++c.written == x.nTo) {
      c.next += x.nFrom;
      c.rename = -1;
      c.written = 0;
    }
  }
  return true;
}

template <class At>
uint32_t LookupIndex::read(Cursor c, const Renames &r, const At &at, size_t end,
                           std::span<uint32_t> out) noexcept {
  uint32_t k = 0;
  while (k < out.size() && c.next < end) {
    const uint32_t token = expect(c, r, at, end);
    out[k++] = token;
    static_cast<void>(follow(c, r, token, at, end));
  }
  return k;
}

template <class At>
void LookupIndex::learnRename(Cursor &c, Renames &r, const At &at, size_t end) noexcept {
  // Three tokens of the source standing in the reply again end the break. What lies before them is the rename.
  const int64_t nTo64 = static_cast<int64_t>(end) - static_cast<int64_t>(r.reply) - static_cast<int64_t>(kResync);
  if (nTo64 < 0)
    return;
  const auto nTo = static_cast<uint32_t>(nTo64);
  // The source is read no further than the prompt.
  const int64_t maxFrom64 = std::min<int64_t>(
      kRenameLength, static_cast<int64_t>(r.prompt) - static_cast<int64_t>(r.source) - static_cast<int64_t>(kResync));
  const auto resyncs = [&](int64_t nFrom) noexcept {
    for (uint32_t k = 0; k < kResync; ++k)
      if (at(size_t{r.reply} + nTo + k) != at(size_t{r.source} + static_cast<size_t>(nFrom) + k))
        return false;
    return true;
  };
  int64_t nFrom64 = 0;
  while (nFrom64 <= maxFrom64 && !resyncs(nFrom64))
    ++nFrom64;
  if (nFrom64 > maxFrom64 && nTo < kRenameLength)
    return; // not yet
  const uint32_t source = r.source;
  r.source = 0;
  if (nFrom64 <= 0 || nFrom64 > maxFrom64 || nTo == 0 || nTo > kRenameLength)
    return;
  const auto nFrom = static_cast<uint32_t>(nFrom64);
  Rename found;
  found.nFrom = nFrom;
  found.nTo = nTo;
  for (uint32_t i = 0; i < nFrom; ++i)
    found.from[i] = at(size_t{source} + i);
  for (uint32_t i = 0; i < nTo; ++i)
    found.to[i] = at(size_t{r.reply} + i);
  auto slot = std::ranges::find_if(r.kept, [&](const Rename &x) noexcept {
    return x.nFrom == nFrom && std::equal(x.from.begin(), x.from.begin() + nFrom, found.from.begin());
  });
  if (slot == r.kept.end())
    slot = std::ranges::find_if(r.kept, [](const Rename &x) noexcept { return x.nFrom == 0; });
  if (slot == r.kept.end()) {
    slot = r.kept.begin() + r.evict;
    r.evict = (r.evict + 1) % kRenames;
  }
  if (c.rename == static_cast<int32_t>(slot - r.kept.begin()))
    c = {};
  *slot = found;
}

template <class At>
void LookupIndex::advance(Cursor &c, Renames &r, const At &at, size_t end) noexcept {
  // A rename the reply does not follow is forgotten; where the reply keeps the old name, the copy goes on.
  while (c.next != 0 && !follow(c, r, at(end), at, end)) {
    if (c.rename >= 0) {
      r.kept[static_cast<size_t>(c.rename)].nFrom = 0;
      c.rename = -1;
      if (c.written == 0)
        continue;
    }
    r.source = c.next < r.prompt ? c.next : 0;
    r.reply = static_cast<uint32_t>(end - c.written);
    c = {};
  }
  if (r.source != 0)
    learnRename(c, r, at, end + 1);
}

void LookupIndex::append(std::span<const uint32_t> tokens) {
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a lookup index holds at most 2^31 tokens");
  const auto begin = static_cast<uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  const auto at = [this](size_t q) noexcept -> uint32_t { return tokens_[q]; };
  for (uint32_t pos = begin; pos < tokens_.size(); ++pos) {
    if (pos >= kMinimumMatch - 1)
      extend(pos);
    if (renames_.prompt && pos >= renames_.prompt) {
      advance(cursor_, renames_, at, pos);
      if (cursor_.next == 0 && renames_.source == 0 && match_.length >= kMinimumMatch && match_.end + 1 <= pos)
        cursor_ = {.next = match_.end + 1, .match = match_.length};
    }
  }
}

uint32_t LookupIndex::copyLength() const noexcept {
  if (renames_.prompt && cursor_.next != 0 && cursor_.next < tokens_.size())
    return std::min(cursor_.match, kLongestMatch);
  return match_.length;
}

std::span<const uint32_t> LookupIndex::proposals(uint32_t count) const noexcept {
  if (!match_.length)
    return {};
  const size_t begin = size_t{match_.end} + 1;
  return std::span(tokens_).subspan(begin, std::min<size_t>(count, tokens_.size() - begin));
}

LookupIndex::Proposal LookupIndex::propose(std::span<uint32_t> out) const noexcept {
  if (out.empty() || tokens_.size() <= kMinimumMatch)
    return {};
  if (!renames_.prompt) {
    const std::span<const uint32_t> raw = proposals(static_cast<uint32_t>(std::min<size_t>(out.size(), UINT32_MAX)));
    std::copy(raw.begin(), raw.end(), out.begin());
    return {match_.length, static_cast<uint32_t>(raw.size())};
  }
  const auto at = [this](size_t q) noexcept -> uint32_t { return tokens_[q]; };
  if (cursor_.next != 0 && cursor_.next < tokens_.size()) {
    const uint32_t count = read(cursor_, renames_, at, tokens_.size(), out);
    return {std::min(cursor_.match, kLongestMatch), count};
  }
  if (!match_.length || match_.end + 1 >= tokens_.size())
    return {};
  const Cursor seeded{.next = match_.end + 1, .match = match_.length};
  const uint32_t count = read(seeded, renames_, at, tokens_.size(), out);
  return {match_.length, count};
}

LookupIndex::Proposal LookupIndex::proposeAfter(std::span<const uint32_t> extra,
                                                std::span<uint32_t> out) const noexcept {
  const size_t base = tokens_.size();
  const size_t total = base + extra.size();
  if (out.empty() || total <= kMinimumMatch)
    return {};
  const auto at = [&](size_t q) noexcept -> uint32_t { return q < base ? tokens_[q] : extra[q - base]; };
  const size_t cur = total - 1;
  if (!renames_.prompt) {
    const Match m = extra.empty() ? match_ : searchReadOnly(at, cur);
    if (!m.length || m.end + 1 >= total)
      return {};
    const uint32_t count = static_cast<uint32_t>(std::min<size_t>(out.size(), total - (size_t{m.end} + 1)));
    for (uint32_t i = 0; i < count; ++i)
      out[i] = at(size_t{m.end} + 1 + i);
    return {m.length, count};
  }
  Cursor look = cursor_;
  Renames renames = renames_;
  for (size_t i = 0; i < extra.size(); ++i) {
    const size_t pos = base + i;
    if (pos >= renames.prompt) {
      advance(look, renames, at, pos);
      if (look.next == 0 && renames.source == 0) {
        const Match m = searchReadOnly(at, pos);
        if (m.length >= kMinimumMatch && m.end + 1 <= pos)
          look = {.next = m.end + 1, .match = m.length};
      }
    }
  }
  if (look.next != 0 && look.next <= cur) {
    const uint32_t count = read(look, renames, at, total, out);
    return {std::min(look.match, kLongestMatch), count};
  }
  const Match m = extra.empty() ? match_ : searchReadOnly(at, cur);
  if (!m.length || m.end + 1 >= total)
    return {};
  look = {.next = m.end + 1, .match = m.length};
  const uint32_t count = read(look, renames, at, total, out);
  return {m.length, count};
}

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < LookupIndex::kMinimumMatch)
    throw std::invalid_argument("invalid lookup match length");
  return std::min(static_cast<uint32_t>(std::bit_width(length)) - 2, kLengthBuckets - 1);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) noexcept {
  return std::min(static_cast<uint32_t>(std::bit_width(depth)), kDepthBuckets - 1);
}

float LookupAcceptance::rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t l = lengthBucket(length), d = depthBucket(depth);
  const auto a = static_cast<uint32_t>(agreement);
  const Count &count = counts_[samples][l][d][a];
  return static_cast<float>((count.accepted + kPriorLabels * kPrior[l][d][a]) / (count.labels + kPriorLabels));
}

std::vector<float> LookupAcceptance::chances(bool samples, uint32_t length, uint32_t tokens) const {
  std::vector<float> chances;
  chances.reserve(tokens);
  float chance = 1.0F;
  for (uint32_t depth = 0; depth < tokens; ++depth)
    chances.push_back(chance *= rate(samples, length, depth, LookupAgreement::Unknown));
  return chances;
}

bool LookupAcceptance::needsDraft(std::span<const float> chances, uint32_t rows) {
  const uint32_t tokens = std::max(rows, 2U) - 1;
  return chances.size() < tokens || chances[tokens - 1] < kSure;
}

bool LookupAcceptance::needsCopyDraft(bool samples, uint32_t length, uint32_t usable, uint32_t rows) const {
  const uint32_t needed = std::max(rows, 2U) - 1;
  if (usable < needed) return true;
  float chance = 1.0F;
  for (uint32_t depth = 0; depth < needed; ++depth)
    chance *= rate(samples, length, depth, LookupAgreement::Unknown);
  return chance < kSure;
}

void LookupAcceptance::observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified,
                               uint32_t accepted) {
  const uint32_t l = lengthBucket(length);
  if (accepted > verified.size())
    throw std::invalid_argument("invalid lookup outcome");
  const size_t labels = std::min<size_t>(accepted + 1, verified.size());
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  Counts &counts = counts_[samples];
  for (auto &depths : counts)
    for (auto &agreements : depths)
      for (Count &count : agreements) {
        count.accepted *= decay;
        count.labels *= decay;
      }
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? 1.0 : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += 1.0;
    };
    add(verified[depth]);
    if (verified[depth] != LookupAgreement::Unknown)
      add(LookupAgreement::Unknown);
  }
}

LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates) {
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  if ((uint64_t{depth} + 1) * kCandidates > candidates.size())
    return LookupAgreement::Unknown;
  const std::span<const uint32_t> at = candidates.subspan(uint64_t{depth} * kCandidates, kCandidates);
  if (at.front() == token)
    return LookupAgreement::Top;
  return std::ranges::find(at, token) != at.end() ? LookupAgreement::Candidate : LookupAgreement::Absent;
}

LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                            std::span<const ops::TreeRow> tree, uint32_t verifyRows, std::span<const uint32_t> retained,
                            std::span<const uint32_t> candidates) {
  if (verifyRows > treeTokens.size() || verifyRows > tree.size())
    throw std::invalid_argument("invalid lookup outcome tree");
  LookupOutcome outcome;
  uint32_t row = 0;
  for (uint32_t depth = 0; depth < chain.size() && depth < retained.size(); ++depth) {
    uint32_t child = 0;
    for (uint32_t at = row + 1; at < verifyRows && !child; ++at)
      child = tree[at].parent == row && treeTokens[at] == chain[depth] ? at : 0;
    if (!child)
      break;
    outcome.verified.push_back(lookupAgreement(chain[depth], depth, candidates));
    if (retained[depth] != chain[depth])
      break;
    ++outcome.accepted;
    row = child;
  }
  return outcome;
}

} // namespace splash::model
