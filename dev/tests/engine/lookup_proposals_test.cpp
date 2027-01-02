// Modified by PwnPeter (2026-2027) under Apache-2.0: Splash Apple Silicon v1.6.0 updates.
// The lookup proposals' index and acceptance estimate (model::LookupIndex, LookupAcceptance), against a direct search
// and a replayed decode trace.
#include "TestChecks.hpp"
#include "model/LookupProposals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using splash::model::LookupAcceptance;
using splash::model::LookupAgreement;
using splash::model::LookupIndex;
using splash::test::rejects;
using splash::test::require;

namespace {

using Match = LookupIndex::Match;
// The replay's chains: a 32-row lane less its anchor.
constexpr uint32_t kChain = 31;
constexpr bool kGreedy = false, kSampled = true;

std::string describe(const Match &match) {
  return "(" + std::to_string(match.length) + ", " + std::to_string(match.end) + ")";
}

// Each earlier end, most recent first, compared backwards up to kLongestMatch tokens.
Match searched(std::span<const uint32_t> tokens) {
  Match best;
  const size_t last = tokens.size() - 1;
  for (size_t end = last; end-- > 0;) {
    uint32_t length = 0;
    while (length < LookupIndex::kLongestMatch && length <= end && tokens[end - length] == tokens[last - length])
      ++length;
    if (length >= LookupIndex::kMinimumMatch && length > best.length)
      best = {length, static_cast<uint32_t>(end)};
  }
  return best;
}

LookupIndex indexOf(const std::vector<uint32_t> &tokens) {
  LookupIndex index;
  index.append(tokens);
  return index;
}

std::vector<uint32_t> proposalsOf(const LookupIndex &index, uint32_t count) {
  const std::span<const uint32_t> proposals = index.proposals(count);
  return {proposals.begin(), proposals.end()};
}

// Appending one token at a time, the match after each equals the search's.
void matchesTheSearch(const std::vector<uint32_t> &tokens, const std::string &name) {
  LookupIndex index;
  for (size_t size = 1; size <= tokens.size(); ++size) {
    index.append(std::span(tokens).subspan(size - 1, 1));
    const Match expected = searched(std::span(tokens).first(size));
    if (index.match() != expected)
      throw std::runtime_error(name + ": after " + std::to_string(size) + " tokens the match was " +
                               describe(index.match()) + ", not " + describe(expected));
  }
  require(indexOf(tokens).match() == index.match(), name + ": tokens appended at once matched otherwise");
  require(std::ranges::equal(index.tokens(), tokens), name + ": the index lost its tokens");
}

void searchedSequences() {
  std::mt19937 random(1114);
  matchesTheSearch(std::vector<uint32_t>(300, 7), "a run of one token");
  // The run's tokens first share a class with the token before it, then move to a class of their own.
  std::vector<uint32_t> afterAnother(300, 7);
  afterAnother[0] = 5;
  matchesTheSearch(afterAnother, "a run after another token");
  std::vector<uint32_t> runs;
  while (runs.size() < 3000)
    runs.insert(runs.end(), 1 + random() % 150, static_cast<uint32_t>(random() % 3));
  matchesTheSearch(runs, "runs of random lengths");
  for (const uint32_t period : {2U, 3U, 7U, 63U, 64U, 65U}) {
    std::vector<uint32_t> tokens;
    for (uint32_t i = 0; i < 400; ++i)
      tokens.push_back(i % period);
    matchesTheSearch(tokens, "period " + std::to_string(period));
    // A token changed every 50, so matches break and resume.
    for (size_t i = 25; i < tokens.size(); i += 50)
      tokens[i] = 1000;
    matchesTheSearch(tokens, "period " + std::to_string(period) + " with breaks");
  }
  for (const uint32_t alphabet : {2U, 3U, 4U, 8U, 50U, 150000U}) {
    for (int round = 0; round < 3; ++round) {
      std::uniform_int_distribution<uint32_t> token(0, alphabet - 1);
      std::vector<uint32_t> tokens(1500);
      for (uint32_t &value : tokens)
        value = token(random);
      // Copies of earlier stretches, as a file rewrite makes.
      for (size_t at = 500; at + 200 < tokens.size(); at += 400) {
        const size_t from = random() % (at - 200);
        std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(from), 150 + random() % 50,
                    tokens.begin() + static_cast<std::ptrdiff_t>(at));
      }
      matchesTheSearch(tokens, std::to_string(alphabet) + " tokens, round " + std::to_string(round));
    }
  }
}

// Many continuations of one suffix, revisited in reverse; the first three tokens and the largest possible id among
// them.
void revisitsEarlierBranches() {
  std::vector<uint32_t> tokens = {7, 8, 9};
  for (uint32_t i = 0; i < 512; ++i)
    tokens.insert(tokens.end(), {1, UINT32_MAX - i, 7, 8, 9});
  for (uint32_t i = 512; i > 0; --i)
    tokens.insert(tokens.end(), {2, UINT32_MAX - (i - 1), 7, 8, 9});
  matchesTheSearch(tokens, "revisited branches");
}

void longestThenMostRecent() {
  // "2 3 4 5" ended at 4; "3 4 5" ended at 8 too: the longer wins.
  const LookupIndex longest = indexOf({1, 2, 3, 4, 5, 9, 3, 4, 5, 2, 3, 4, 5});
  require(longest.match() == Match{4, 4}, "the longest match did not win over a more recent shorter one");
  require(proposalsOf(longest, kChain) == std::vector<uint32_t>{9, 3, 4, 5, 2, 3, 4, 5},
          "the proposals did not run from the match to the latest token");
  require(proposalsOf(longest, 3) == std::vector<uint32_t>{9, 3, 4}, "the proposals ran past their count");
  // "1 2 3" ended at 3 and at 8, after different tokens: the latest wins.
  const LookupIndex recent = indexOf({5, 1, 2, 3, 7, 6, 1, 2, 3, 8, 4, 1, 2, 3});
  require(recent.match() == Match{3, 8}, "the most recent of equal matches did not win");
  require(proposalsOf(recent, kChain) == std::vector<uint32_t>{8, 4, 1, 2, 3}, "the recent match's proposals");
  // Two tokens are too few to match.
  const LookupIndex two = indexOf({1, 2, 9, 1, 2});
  require(two.match() == Match{} && two.proposals(kChain).empty(), "a 2-token match proposed");
  require(indexOf({1, 2, 3, 9, 1, 2, 3}).match() == Match{3, 2}, "a 3-token match did not count");
  require(indexOf({4}).match() == Match{} && LookupIndex().proposals(kChain).empty(),
          "a sequence too short to repeat matched");
}

void countedUpToTheLongest() {
  // A 100-token stretch after 5 6 (at 2-101), again after 7 (103-202).
  const auto stretch = [](std::vector<uint32_t> &tokens) {
    for (uint32_t i = 0; i < 100; ++i)
      tokens.push_back(10 + i);
  };
  std::vector<uint32_t> tokens{5, 6};
  stretch(tokens);
  tokens.push_back(7);
  stretch(tokens);
  require(indexOf(tokens).match() == Match{LookupIndex::kLongestMatch, 101},
          "a 100-token match did not count as 64 tokens");
  // Again after 5 6: matches of 102 and 100 both count as 64, so the latest wins.
  tokens.push_back(5);
  tokens.push_back(6);
  stretch(tokens);
  require(indexOf(tokens).match() == Match{LookupIndex::kLongestMatch, 202},
          "of two matches past 64 tokens, the latest did not win");
  // 42 tokens into the third copy, the first copy matches all of them (5 6 included) and the second 40.
  tokens.resize(245);
  require(indexOf(tokens).match() == Match{42, 41}, "a 42-token match was not exact");
}

void acrossThePromptsEnd() {
  // A continuation runs from the prompt into the output.
  LookupIndex index = indexOf({10, 11, 12, 13, 14, 15});
  index.append(std::vector<uint32_t>{12, 13});
  require(index.match() == Match{}, "two output tokens matched");
  index.append(std::vector<uint32_t>{14});
  require(index.match() == Match{3, 4}, "the output did not match the prompt");
  require(proposalsOf(index, kChain) == std::vector<uint32_t>{15, 12, 13, 14},
          "the proposals did not run on into the output");
  // An occurrence that spans the prompt's end.
  LookupIndex spanning = indexOf({20, 21, 22, 23});
  spanning.append(std::vector<uint32_t>{24, 25, 9, 22, 23});
  require(spanning.match() == Match{}, "a 2-token match counted");
  spanning.append(std::vector<uint32_t>{24});
  require(spanning.match() == Match{3, 4} && proposalsOf(spanning, 2) == std::vector<uint32_t>{25, 9},
          "a match ending at the output's first token was not found");
}

void appendsAtOnceOrApart() {
  std::mt19937 random(7);
  std::uniform_int_distribution<uint32_t> token(0, 5);
  std::vector<uint32_t> tokens(2000);
  for (uint32_t &value : tokens)
    value = token(random);
  LookupIndex apart;
  size_t at = 0;
  // Chunks of 1 to 40 tokens, as prefill chunks and decode cycles commit.
  while (at < tokens.size()) {
    const size_t count = std::min<size_t>(1 + random() % 40, tokens.size() - at);
    apart.append(std::span(tokens).subspan(at, count));
    at += count;
    require(apart.match() == searched(std::span(tokens).first(at)), "a chunked append matched otherwise");
  }
  const LookupIndex once = indexOf(tokens);
  require(once.match() == apart.match() && proposalsOf(once, kChain) == proposalsOf(apart, kChain),
          "appending at once and in chunks disagreed");
}

// The fixture's header says how the trace was made.
void replaysTheTrace(const std::string &path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot open " + path);
  std::stringstream words;
  for (std::string line; std::getline(file, line);)
    if (!line.starts_with("#"))
      words << line << '\n';
  std::string word;
  uint32_t requests = 0, cycles = 0, matched = 0;
  LookupIndex index;
  std::vector<uint32_t> tokens;
  size_t appended = 0;
  while (words >> word) {
    if (word == "request") {
      size_t promptLength = 0, size = 0;
      words >> promptLength >> size;
      tokens.assign(size, 0);
      for (uint32_t &token : tokens)
        words >> token;
      index = LookupIndex();
      index.append(std::span(tokens).first(promptLength));
      appended = promptLength;
      ++requests;
      continue;
    }
    if (word != "cycle")
      throw std::runtime_error("unexpected fixture word " + word);
    size_t position = 0;
    uint32_t length = 0, end = 0, count = 0;
    words >> position >> length >> end >> count;
    std::vector<uint32_t> chain(count);
    for (uint32_t &token : chain)
      words >> token;
    if (!words || position >= tokens.size() || position < appended)
      throw std::runtime_error("malformed fixture cycle at " + std::to_string(position));
    index.append(std::span(tokens).subspan(appended, position + 1 - appended));
    appended = position + 1;
    const Match expected = length ? Match{std::min(length, LookupIndex::kLongestMatch), end} : Match{};
    if (index.match() != expected || proposalsOf(index, kChain) != chain)
      throw std::runtime_error("request " + std::to_string(requests) + ", cycle at " + std::to_string(position) +
                               ": the match was " + describe(index.match()) + ", the replay's " +
                               describe(expected));
    ++cycles;
    matched += length != 0;
  }
  require(requests == 2 && cycles == 239 && matched == 147, "the fixture did not hold the traced cycles");
}

void priorTable() {
  const LookupAcceptance acceptance;
  using Buckets = std::vector<std::pair<uint32_t, uint32_t>>;
  for (const auto &[length, bucket] : Buckets{{3, 0}, {4, 1}, {7, 1}, {8, 2}, {15, 2}, {16, 3}, {31, 3}, {32, 4},
                                              {63, 4}, {64, 5}, {1000000, 5}})
    require(LookupAcceptance::lengthBucket(length) == bucket, "length " + std::to_string(length) + "'s bucket");
  for (const auto &[depth, bucket] :
       Buckets{{0, 0}, {1, 1}, {2, 2}, {3, 2}, {4, 3}, {7, 3}, {8, 4}, {15, 4}, {16, 5}, {1000, 5}})
    require(LookupAcceptance::depthBucket(depth) == bucket, "depth " + std::to_string(depth) + "'s bucket");
  const auto &table = LookupAcceptance::kPrior;
  for (const uint32_t length : {3U, 5U, 12U, 20U, 40U, 64U, 5000U})
    for (const uint32_t depth : {0U, 1U, 3U, 6U, 9U, 30U})
      for (uint32_t a = 0; a < LookupAcceptance::kAgreements; ++a)
        require(acceptance.rate(kGreedy, length, depth, static_cast<LookupAgreement>(a)) ==
                    table[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)][a],
                "an estimate before any observation was not the table's");
  // The draft's top candidate is accepted most; without the draft's view, a longer match or a deeper token is no less
  // likely.
  const auto top = static_cast<uint32_t>(LookupAgreement::Top);
  const auto candidate = static_cast<uint32_t>(LookupAgreement::Candidate);
  const auto absent = static_cast<uint32_t>(LookupAgreement::Absent);
  const auto unknown = static_cast<uint32_t>(LookupAgreement::Unknown);
  for (uint32_t l = 0; l < LookupAcceptance::kLengthBuckets; ++l)
    for (uint32_t d = 0; d < LookupAcceptance::kDepthBuckets; ++d) {
      const auto &cell = table[l][d];
      require(cell[top] >= 0.96F && cell[top] > cell[candidate] && cell[top] > cell[absent],
              "the draft's top candidate was not the likeliest");
      require((l == 0 || cell[unknown] >= table[l - 1][d][unknown]) &&
                  (d == 0 || cell[unknown] >= table[l][d - 1][unknown]),
              "an unknown agreement's estimate fell with length or depth");
    }
}

void learnsFromOutcomes() {
  const auto &table = LookupAcceptance::kPrior;
  const double w = LookupAcceptance::kPriorLabels;
  const auto near = [](double a, double b) { return std::fabs(a - b) < 1e-6; };
  const auto cell = [&](uint32_t length, uint32_t depth, LookupAgreement agreement) {
    return double{table[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)]
                       [static_cast<uint32_t>(agreement)]};
  };
  LookupAcceptance acceptance;
  // Depths 0 and 1 accepted, depth 2 rejected, depths 3 and 4 no label.
  const std::array verified{LookupAgreement::Top, LookupAgreement::Absent, LookupAgreement::Candidate,
                            LookupAgreement::Absent, LookupAgreement::Unknown};
  acceptance.observe(kGreedy, 10, verified, 2);
  const auto expect = [&](uint32_t depth, LookupAgreement agreement, double accepted, double labels,
                          const std::string &what) {
    const double expected = (accepted + w * cell(10, depth, agreement)) / (labels + w);
    require(near(acceptance.rate(kGreedy, 10, depth, agreement), expected), what);
  };
  expect(0, LookupAgreement::Top, 1, 1, "an accepted token was not a label");
  expect(1, LookupAgreement::Absent, 1, 1, "an accepted absent token was not a label");
  expect(2, LookupAgreement::Candidate, 0, 1, "the rejected token was not a label");
  expect(3, LookupAgreement::Absent, 0, 0, "a token past the rejection was a label");
  expect(4, LookupAgreement::Unknown, 0, 0, "a token past the rejection taught Unknown");
  // Depths 2 and 3 share a bucket: one label, the rejection.
  expect(2, LookupAgreement::Unknown, 0, 1, "a known agreement's rejection did not teach Unknown");
  expect(0, LookupAgreement::Unknown, 1, 1, "a known agreement's acceptance did not teach Unknown");
  require(near(acceptance.rate(kGreedy, 20, 0, LookupAgreement::Top), cell(20, 0, LookupAgreement::Top)),
          "a label taught another length's estimate");

  LookupAcceptance all;
  all.observe(kGreedy, 3, std::array{LookupAgreement::Unknown, LookupAgreement::Unknown}, 2);
  require(near(all.rate(kGreedy, 3, 1, LookupAgreement::Unknown),
               (1 + w * cell(3, 1, LookupAgreement::Unknown)) / (1 + w)),
          "a chain accepted whole lost a label");
  all.observe(kGreedy, 3, std::span<const LookupAgreement>{}, 0);
  require(near(all.rate(kGreedy, 3, 1, LookupAgreement::Unknown),
               (1 + w * cell(3, 1, LookupAgreement::Unknown)) / (1 + w)),
          "an empty outcome changed the counts");

  // kHalfLife labels later one weighs half: the depth 0 label of length 10 halves.
  LookupAcceptance decaying;
  decaying.observe(kGreedy, 10, std::array{LookupAgreement::Top}, 1);
  std::vector<LookupAgreement> elsewhere(64, LookupAgreement::Unknown);
  const auto rounds = static_cast<uint32_t>(LookupAcceptance::kHalfLife) / 64;
  for (uint32_t round = 0; round < rounds; ++round)
    decaying.observe(kGreedy, 64, elsewhere, 64);
  require(near(decaying.rate(kGreedy, 10, 0, LookupAgreement::Top),
               (0.5 + w * cell(10, 0, LookupAgreement::Top)) / (0.5 + w)),
          "a label did not weigh half kHalfLife labels later");
  const auto needs = &LookupAcceptance::needsDraft;
  LookupAcceptance copies;
  const auto copyNeeds = [&](uint32_t length) { return needs(copies.chances(kGreedy, length, 15), 16); };
  require(!copyNeeds(64) && copyNeeds(63) &&
              near(copies.chances(kGreedy, 64, 2)[1],
                   cell(64, 0, LookupAgreement::Unknown) * cell(64, 1, LookupAgreement::Unknown)),
          "the wrong copies are sure");
  copies.observe(kGreedy, 64, std::array{LookupAgreement::Unknown}, 0);
  require(copyNeeds(64), "a copy was sure right after one failed");
  const std::vector<float> sure(15, 1.0F), unsure{1.0F, LookupAcceptance::kSure, 0.89F};
  require(needs({}, 1) && !needs(sure, 1) && !needs(sure, 16) && needs(std::span(sure).first(14), 16) &&
              !needs(unsure, 3) && needs(unsure, 4),
          "the wrong steps run without the draft");
  // Many rejections pull an estimate toward none.
  LookupAcceptance rejected;
  for (int round = 0; round < 1000; ++round)
    rejected.observe(kGreedy, 5, std::array{LookupAgreement::Top}, 0);
  require(rejected.rate(kGreedy, 5, 0, LookupAgreement::Top) < 0.01F, "rejections did not lower the estimate");

  rejects([&] { acceptance.observe(kGreedy, 2, verified, 0); }, "invalid lookup match length",
          "a 2-token match was observed");
  rejects([&] { acceptance.observe(kGreedy, 10, std::span(verified).first(2), 3); }, "invalid lookup outcome",
          "more tokens accepted than verified");
  rejects([&] { static_cast<void>(acceptance.rate(kGreedy, 2, 0, LookupAgreement::Top)); },
          "invalid lookup match length",
          "a 2-token match had an estimate");
}

// The outcomes of greedy lanes leave the estimates of lanes that sample at the table, and the other way about.
void greedyAndSampledLanesCountApart() {
  using enum LookupAgreement;
  const auto prior = [](uint32_t length, uint32_t depth, LookupAgreement agreement) {
    return LookupAcceptance::kPrior[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)]
                                   [static_cast<uint32_t>(agreement)];
  };
  LookupAcceptance acceptance;
  for (int round = 0; round < 100; ++round)
    acceptance.observe(kSampled, 10, std::array{Top}, 0);
  require(acceptance.rate(kSampled, 10, 0, Top) < 0.1F, "a sampled lane's rejections did not lower its estimate");
  require(acceptance.rate(kGreedy, 10, 0, Top) == prior(10, 0, Top) &&
              acceptance.rate(kGreedy, 10, 0, Unknown) == prior(10, 0, Unknown),
          "a sampled lane's outcomes moved a greedy lane's estimates");
  const float sampled = acceptance.rate(kSampled, 10, 0, Top);
  for (int round = 0; round < 100; ++round)
    acceptance.observe(kGreedy, 10, std::array{Absent}, 1);
  require(acceptance.rate(kGreedy, 10, 0, Absent) > 0.9F, "a greedy lane's acceptances did not raise its estimate");
  require(acceptance.rate(kSampled, 10, 0, Top) == sampled &&
              acceptance.rate(kSampled, 10, 0, Absent) == prior(10, 0, Absent),
          "a greedy lane's labels moved or decayed a sampled lane's counts");
}

} // namespace

// The lookup chain 10, 21, 22, 23, 24 joins the draft's first row and branches after it: rows 1 (10), 3 (21), 5 (22)
// and 6 (23).
void outcomesOfCycles() {
  using splash::model::lookupAgreement;
  using splash::model::lookupOutcome;
  using splash::ops::TreeRow;
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  const std::vector<uint32_t> tokens{1, 10, 11, 21, 12, 22, 23};
  const std::vector<uint16_t> parents{SPLASH_TREE_ROOT, 0, 1, 1, 2, 3, 5};
  std::vector<TreeRow> tree(tokens.size());
  for (uint32_t row = 0; row < tree.size(); ++row)
    tree[row] = {row ? tree[parents[row]].ancestors | (1U << row) : 1U, parents[row],
                 static_cast<uint16_t>(row ? tree[parents[row]].depth + 1 : 0)};
  std::vector<uint32_t> candidates(SPLASH_DRAFT_PROPOSAL_TOKENS * kCandidates);
  for (uint32_t position = 0; position < SPLASH_DRAFT_PROPOSAL_TOKENS; ++position)
    for (uint32_t i = 0; i < kCandidates; ++i)
      candidates[position * kCandidates + i] = 1000 + position * kCandidates + i;
  candidates[0] = 10;
  candidates[1 * kCandidates] = 11;
  candidates[1 * kCandidates + 5] = 21;
  candidates[2 * kCandidates] = 12;
  candidates[3 * kCandidates + 15] = 23;
  require(lookupAgreement(10, 0, candidates) == LookupAgreement::Top &&
              lookupAgreement(21, 1, candidates) == LookupAgreement::Candidate &&
              lookupAgreement(22, 2, candidates) == LookupAgreement::Absent &&
              lookupAgreement(23, 3, candidates) == LookupAgreement::Candidate &&
              lookupAgreement(1000 + 7 * kCandidates, SPLASH_DRAFT_PROPOSAL_TOKENS, candidates) ==
                  LookupAgreement::Unknown,
          "a lookup token's agreement is not its draft candidates'");
  const std::vector<uint32_t> chain{10, 21, 22, 23, 24};
  const auto outcome = [&](uint32_t verifyRows, const std::vector<uint32_t> &retained) {
    return lookupOutcome(chain, tokens, tree, verifyRows, retained, candidates);
  };
  using enum LookupAgreement;
  const auto is = [](const splash::model::LookupOutcome &o, std::vector<LookupAgreement> verified,
                     uint32_t accepted) { return o.verified == verified && o.accepted == accepted; };
  // The target follows the chain three tokens, then takes another.
  require(is(outcome(7, {10, 21, 22, 99}), {Top, Candidate, Absent, Candidate}, 3),
          "a chain the target left at its fourth token");
  // Rows 5 and 6, the chain's third and fourth tokens, were not verified.
  require(is(outcome(5, {10, 21, 22}), {Top, Candidate}, 2), "a chain past the verified rows");
  // A limit cut the lane's tokens after two.
  require(is(outcome(7, {10, 21}), {Top, Candidate}, 2), "a chain past the retained tokens");
  // The target took the draft's second token, then its own.
  require(is(outcome(7, {10, 11, 12}), {Top, Candidate}, 1), "a chain the target left for the draft's");
  require(is(outcome(7, {11}), {Top}, 0), "a chain rejected at its first token");
  require(lookupOutcome(std::vector<uint32_t>{30, 31}, tokens, tree, 7, std::vector<uint32_t>{30, 31}, candidates)
              .verified.empty(),
          "a chain the tree does not hold was verified");
  rejects([&] { static_cast<void>(outcome(8, {10})); }, "invalid lookup outcome tree",
          "verify rows past the tree were accepted");
}

static void nextDraftParity() {
  LookupAcceptance rates;
  const std::array<LookupAgreement, 3> labels{LookupAgreement::Unknown, LookupAgreement::Top,
                                              LookupAgreement::Absent};
  for (bool samples : {false, true}) {
    for (uint32_t length : {3u, 4u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 80u}) {
      for (uint32_t epoch = 0; epoch < 2; ++epoch) {
        for (uint32_t usable = 0; usable <= 15; ++usable) {
          auto original = rates.chances(samples, length, usable);
          original.resize(15, 0.0F);
          for (uint32_t rows = 1; rows <= 16; ++rows)
            require(rates.needsCopyDraft(samples, length, usable, rows) ==
                        LookupAcceptance::needsDraft(original, rows),
                    "look-ahead changed the draft decision");
        }
        rates.observe(samples, length, labels, 1);
      }
    }
  }
}

void renameAwareCopySuffix() {
  const auto proposes = [](const LookupIndex &index, std::initializer_list<uint32_t> want) {
    std::array<uint32_t, 32> got{};
    const auto p = index.propose(std::span(got).first(want.size()));
    return p.count == want.size() && std::equal(want.begin(), want.end(), got.begin());
  };
  const auto agrees = [](LookupIndex d, std::initializer_list<uint32_t> taken) {
    std::array<uint32_t, 8> ahead{}, now{};
    const std::vector<uint32_t> extra(taken.begin(), taken.end());
    const auto before = d.propose(std::span(now).first(3));
    const auto a = d.proposeAfter(extra, std::span(ahead).first(3));
    // Verify proposeAfter did not mutate live state.
    std::array<uint32_t, 8> verify{};
    const auto afterLook = d.propose(std::span(verify).first(3));
    if (before != afterLook || !std::equal(now.begin(), now.begin() + before.count, verify.begin()))
      return false;
    d.append(extra);
    const auto b = d.propose(std::span(now).first(3));
    return a.count > 0 && a == b && std::equal(ahead.begin(), ahead.begin() + a.count, now.begin()) &&
           d.copyLength() == a.length;
  };

  // Core basalt 5-commit suite: reply renames 7, 8 -> 9 in a prompt source.
  const std::vector<uint32_t> src{100, 101, 102, 103, 7,   8,   104, 105, 106, 107, 7,
                                  8,   108, 109, 110, 111, 112, 7,   8,   113, 114, 115};
  const auto after = [&](std::initializer_list<uint32_t> reply, bool markPrompt = true, bool batched = false) {
    LookupIndex d;
    if (markPrompt)
      d.markPrompt(static_cast<uint32_t>(src.size()));
    d.append(src);
    const uint32_t sep = 1;
    d.append({&sep, 1});
    if (batched) {
      const std::vector<uint32_t> all(reply.begin(), reply.end());
      d.append(all);
    } else {
      std::array<uint32_t, 1> tmp{};
      for (const uint32_t t : reply) {
        d.append({&t, 1});
        static_cast<void>(d.propose(tmp));
      }
    }
    return d;
  };

  // 1. Learned rename proposed across all occurrences, single-token AND multi-token DFlash-2 batch append.
  for (const bool batched : {false, true}) {
    auto d = after({100, 101, 102, 103, 9, 104, 105, 106}, true, batched);
    require(proposes(d, {107, 9, 108, 109, 110, 111, 112, 9, 113}),
            "a rename seen once is proposed wherever the old name stands");
    require(proposes(d, {107, 9}) && proposes(d, {107}), "a shorter proposal is the same one cut");
    const std::array<uint32_t, 4> taken{107, 9, 108, 109};
    std::array<uint32_t, 3> ahead{}, now{};
    const auto a = d.proposeAfter(taken, ahead);
    d.append(taken);
    const auto b = d.propose(now);
    require(a.count == 3 && a == b && ahead == now && now[0] == 110 && d.copyLength() == 7 && a.length == 7,
            "the copy keeps its place and its length across a rename, and looking ahead agrees");
  }

  // 2. Lookahead agrees when reply rejects rename (and keeps old name) or learns rename mid-extra.
  const std::initializer_list<uint32_t> renamed{100, 101, 102, 103, 9,   104, 105, 106,
                                                107, 9,   108, 109, 110, 111, 112};
  require(agrees(after(renamed), {7}) && agrees(after(renamed), {7, 8, 113}),
          "looking ahead agrees where the reply keeps the old name");
  require(agrees(after({100, 101, 102, 103}), {9, 104, 105, 106}),
          "looking ahead agrees where the rename is learned on the way");

  // 3. Expanding rename (7, 8 -> 9, 9, 9) and resuming mid-replacement.
  const auto inside = after({100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9});
  require(proposes(inside, {9, 9, 108}), "a proposal can start inside a longer new name");

  // 4. Rejection mid-replacement rolls back break origin cleanly and forgets stale rename.
  {
    auto partial = after({100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9});
    const std::vector<uint32_t> rollback{42, 108, 109, 110};
    partial.append(rollback);
    require(proposes(partial, {111, 112, 9, 42, 113}),
            "a partial replacement rejection rolls back break start and relearns cleanly");
  }

  // 5. Rejected rename is forgotten; copy continues with old name (length 13).
  const auto kept = after({100, 101, 102, 103, 9, 104, 105, 106, 107, 7, 8, 108, 109, 110});
  require(proposes(kept, {111, 112, 7, 8, 113}), "a rename the reply did not follow is forgotten");
  const auto again = after({100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112, 7, 8, 113});
  require(proposes(again, {114, 115}) && again.copyLength() == 13,
          "the copy goes on where the reply keeps the old name");

  // 6. Pure insertion (nFrom == 0) is not a rename; self-copy (no markPrompt) learns no rename.
  const auto added = after({100, 101, 102, 103, 50, 7, 8, 104, 105, 106});
  require(proposes(added, {107, 7, 8, 108}), "a token only added is no rename");
  const auto own = after({100, 101, 102, 103, 9, 104, 105, 106}, false);
  require(proposes(own, {107, 7, 8, 108}), "a reply that copies itself or has no prompt mark has no renames");

  // 7. Request-local reset clears renames completely.
  {
    LookupIndex d = after({100, 101, 102, 103, 9, 104, 105, 106});
    d = LookupIndex();
    d.markPrompt(static_cast<uint32_t>(src.size()));
    d.append(src);
    const std::array<uint32_t, 4> start{1, 104, 105, 106};
    d.append(start);
    require(proposes(d, {107, 7, 8, 108}), "a fresh index forgets previous request renames");
  }

  // 8. Truncated prompt boundary: old name and resync must stand wholly inside prompt.
  {
    LookupIndex end;
    end.markPrompt(7);
    end.append(std::span(src).first(7));
    for (const uint32_t t : {1u, 100u, 101u, 102u, 103u, 9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u})
      end.append({&t, 1});
    require(end.tokens().size() == 24, "a source that ends in the break is not read past its end");

    const auto lastToken = [](const std::vector<uint32_t> &prompt, std::initializer_list<uint32_t> reply) {
      LookupIndex s;
      s.markPrompt(static_cast<uint32_t>(prompt.size()));
      s.append(prompt);
      for (const uint32_t t : reply)
        s.append({&t, 1});
      std::array<uint32_t, 1> token{};
      static_cast<void>(s.propose(token));
      return token[0];
    };
    require(lastToken({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7},
                      {8, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 7 &&
                lastToken({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8},
                          {1, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 9,
            "a name cut by the end of the prompt is not the old name");
    require(lastToken({110, 111, 112, 7, 8, 113, 100, 101, 102, 103, 7},
                      {8, 104, 105, 106, 100, 101, 102, 103, 9, 104, 105, 106, 110, 111, 112}) == 7,
            "no rename is learned past the end of the prompt");
  }

  // 9. Overlapping prefixes: of two old names that start alike, the longest wins (basalt commit 5).
  {
    LookupIndex alike;
    const std::vector<uint32_t> names{11, 12, 13, 5, 14, 15, 16, 7, 8, 17, 18, 19, 5, 20, 21,
                                      22, 7,  23, 24, 25, 7, 8,  26, 27, 28, 7, 29, 30, 31};
    alike.markPrompt(static_cast<uint32_t>(names.size()));
    alike.append(names);
    for (const uint32_t t : {11u, 12u, 13u, 6u, 14u, 15u, 16u, 10u, 17u, 18u, 19u, 5u, 20u, 21u, 22u, 9u, 23u, 24u, 25u})
      alike.append({&t, 1});
    require(proposes(alike, {10, 26, 27, 28, 9, 29}),
            "of two old names that start alike, the longer one is proposed");
  }

  // 10. High uint32_t IDs (including >= 0x80000000 / multi-token Unicode-like sequences) and 8-token length limit.
  {
    const uint32_t u0 = 0x80000001u, u1 = 0xFFFFFFFEu, u2 = 0xFFFFFFFFu, u3 = 0xC3A91234u;
    std::vector<uint32_t> prompt{200, 201, 202, u0, u1, 203, 204, 205, u0, u1, 206, 207};
    LookupIndex hi;
    hi.markPrompt(static_cast<uint32_t>(prompt.size()));
    hi.append(prompt);
    const std::vector<uint32_t> reply{200, 201, 202, u2, u3, 203, 204, 205};
    hi.append(reply);
    require(proposes(hi, {u2, u3, 206, 207}), "high uint32_t / Unicode token IDs rename cleanly");

    // 8-token rename accepted, 9-token rename rejected.
    std::vector<uint32_t> boundPrompt{300, 301, 302};
    for (uint32_t i = 0; i < 8; ++i)
      boundPrompt.push_back(400 + i);
    boundPrompt.insert(boundPrompt.end(), {303, 304, 305});
    for (uint32_t i = 0; i < 8; ++i)
      boundPrompt.push_back(400 + i);
    boundPrompt.push_back(306);
    LookupIndex len8;
    len8.markPrompt(static_cast<uint32_t>(boundPrompt.size()));
    len8.append(boundPrompt);
    std::vector<uint32_t> reply8{300, 301, 302, 500, 501, 502, 503, 504, 505, 506, 507, 303, 304, 305};
    len8.append(reply8);
    require(proposes(len8, {500, 501, 502, 503, 504, 505, 506, 507, 306}), "8-token rename is accepted");

    std::vector<uint32_t> overPrompt{300, 301, 302};
    for (uint32_t i = 0; i < 9; ++i)
      overPrompt.push_back(400 + i);
    overPrompt.insert(overPrompt.end(), {303, 304, 305});
    for (uint32_t i = 0; i < 9; ++i)
      overPrompt.push_back(400 + i);
    overPrompt.push_back(306);
    LookupIndex len9;
    len9.markPrompt(static_cast<uint32_t>(overPrompt.size()));
    len9.append(overPrompt);
    std::vector<uint32_t> reply9{300, 301, 302, 500, 303, 304, 305};
    len9.append(reply9);
    require(proposes(len9, {400, 401, 402}), "9-token old name is not learned as a rename");
  }

  // 11. Round-robin eviction past kRenames (8 slots) and ordinary prose control.
  {
    std::vector<uint32_t> prompt;
    for (uint32_t i = 0; i < 9; ++i) {
      const uint32_t base = 1000 + i * 20;
      prompt.insert(prompt.end(), {base, base + 1, base + 2, 2000 + i, base + 3, base + 4, base + 5});
    }
    prompt.insert(prompt.end(), {3000, 3001, 3002, 2000, 3003, 3004, 3005, 2008, 3006});
    LookupIndex ev;
    ev.markPrompt(static_cast<uint32_t>(prompt.size()));
    ev.append(prompt);
    for (uint32_t i = 0; i < 9; ++i) {
      const uint32_t base = 1000 + i * 20;
      const std::array<uint32_t, 7> step{base, base + 1, base + 2, 4000 + i, base + 3, base + 4, base + 5};
      ev.append(step);
    }
    const std::array<uint32_t, 3> check{3000, 3001, 3002};
    ev.append(check);
    // Slot 0 (2000 -> 4000) was evicted by the 9th rename (2008 -> 4008).
    require(proposes(ev, {2000, 3003, 3004, 3005, 4008, 3006}),
            "9th rename evicts slot 0 round-robin while keeping the newest");
  }

  // 12. Suspend/resume replay with immutable original prompt boundary: self-copy after prompt learns nothing,
  // while replaying the renamed reply re-learns the prompt rename identically.
  {
    LookupIndex resumed;
    resumed.markPrompt(static_cast<uint32_t>(src.size()));
    std::vector<uint32_t> full = src;
    full.insert(full.end(), {1, 100, 101, 102, 103, 9, 104, 105, 106});
    resumed.append(full);
    require(proposes(resumed, {107, 9, 108, 109, 110, 111, 112, 9, 113}),
            "resume replay with immutable original prompt boundary restores prompt renames");
  }

  // 13. Ordinary prose with no renames gives identical proposals to raw trie lookup.
  {
    std::vector<uint32_t> prose;
    for (uint32_t i = 0; i < 200; ++i)
      prose.push_back(10 + i);
    LookupIndex marked;
    marked.markPrompt(static_cast<uint32_t>(prose.size()));
    marked.append(prose);
    const std::array<uint32_t, 5> reply{999, 50, 51, 52, 53};
    marked.append(reply);
    std::array<uint32_t, 16> got{};
    const auto p = marked.propose(got);
    const auto raw = marked.proposals(16);
    require(p.length == marked.match().length && p.count == raw.size() &&
                std::equal(raw.begin(), raw.end(), got.begin()),
            "ordinary prose with prompt boundary matches raw lookup identically");
  }

  // 14. 32-row solo streaming CopySuffix composition: 31-token rename-aware propose + proposeAfter(32, 15) parity.
  {
    std::vector<uint32_t> longSrc{100, 101, 102, 103, 7, 8, 104, 105, 106, 107};
    for (uint32_t i = 0; i < 80; ++i) {
      if (i % 10 == 4) {
        longSrc.push_back(7);
        longSrc.push_back(8);
      } else {
        longSrc.push_back(200 + i);
      }
    }
    LookupIndex idx;
    idx.markPrompt(static_cast<uint32_t>(longSrc.size()));
    idx.append(longSrc);
    const std::vector<uint32_t> prefix{1, 100, 101, 102, 103, 9, 104, 105, 106, 107};
    idx.append(prefix);
    std::array<uint32_t, 32> assumed{};
    const auto p32 = idx.propose(assumed);
    require(p32.count == 32 && assumed[4] == 9 && assumed[14] == 9 && assumed[24] == 9,
            "32-row rename-aware CopySuffix proposal did not span 32 renamed tokens");
    std::array<uint32_t, 15> tailAhead{}, tailActual{};
    const auto ahead = idx.proposeAfter(assumed, tailAhead);
    idx.append(assumed);
    const auto actual = idx.propose(tailActual);
    require(ahead.count == 15 && ahead == actual && tailAhead == tailActual &&
                ahead.length == idx.copyLength() && ahead.length >= 32,
            "32-row proposeAfter lookahead disagreed with appended rename-aware state");
    LookupAcceptance rates;
    const auto nextChances = rates.chances(kGreedy, ahead.length, ahead.count);
    require(rates.needsCopyDraft(kGreedy, ahead.length, ahead.count, 16) ==
                LookupAcceptance::needsDraft(nextChances, 16),
            "32-row lookahead needsCopyDraft disagreed with needsDraft");
  }
}

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: lookup-proposals FIXTURE");
    nextDraftParity();
    renameAwareCopySuffix();
    searchedSequences();
    revisitsEarlierBranches();
    longestThenMostRecent();
    countedUpToTheLongest();
    acrossThePromptsEnd();
    appendsAtOnceOrApart();
    replaysTheTrace(argv[1]);
    priorTable();
    learnsFromOutcomes();
    greedyAndSampledLanesCountApart();
    outcomesOfCycles();
  } catch (const std::exception &error) {
    std::cerr << "lookup_proposals_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "lookup_proposals_test: PASS\n";
  return 0;
}
