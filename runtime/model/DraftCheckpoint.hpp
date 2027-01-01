#pragma once

#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {

struct DFlashDraftLayout;
class GgufLoadSession;

// Loads a DFlash2 checkpoint (config.json and safetensors) as the draft's block
// images: projections become af4g64 planes, fractional_q4 ones Q4_K.
class DraftCheckpointLoader final {
public:
  DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                        const DFlashDraftLayout &layout);
  DraftCheckpointLoader(const DraftCheckpointLoader &) = delete;
  DraftCheckpointLoader &operator=(const DraftCheckpointLoader &) = delete;

  // Activates cross-image CPU/GPU repack pipelining across a full draft load and releases staging buffers on exit.
  class LoadScope final {
  public:
    explicit LoadScope(DraftCheckpointLoader &loader);
    ~LoadScope();
    LoadScope(const LoadScope &) = delete;
    LoadScope &operator=(const LoadScope &) = delete;
    void finish() const;

  private:
    DraftCheckpointLoader &loader_;
  };

  [[nodiscard]] WeightFile layer(uint32_t index);
  [[nodiscard]] WeightFile model();
  // Whether model.bin holds kDraftMaskEmbedding, after the selector's
  // codebooks.
  [[nodiscard]] bool hasMaskEmbedding() const noexcept;

private:
  struct Planned {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images; // layers, then model.bin
  };
  [[nodiscard]] WeightFile open(size_t index);

  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
  std::shared_ptr<GgufLoadSession> loadSession_;
};

// The BF16 [hidden] embedding of the mask token, optional, in a safetensors
// file of its own.
inline constexpr std::string_view kDraftMaskEmbedding = "mask_embedding";

// The layers, then model.bin. The checkpoint must outlive the images, which
// read its tensors.
[[nodiscard]] std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint,
                                                       const DFlashDraftLayout &layout);

[[nodiscard]] uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout);

} // namespace splash::model
