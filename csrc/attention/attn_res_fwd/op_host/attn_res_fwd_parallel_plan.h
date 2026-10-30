// SPDX-License-Identifier: Apache-2.0
#ifndef ATTN_RES_FWD_PARALLEL_PLAN_H
#define ATTN_RES_FWD_PARALLEL_PLAN_H

#include <algorithm>
#include <cstdint>

#include "../attn_res_fwd_validation.h"
#include "../op_kernel/attn_res_fwd_ub_layout.h"

namespace AttnResFwd {

constexpr uint32_t COOPERATIVE_CORE_GAIN = 2;
constexpr uint32_t COOPERATIVE_MIN_HIDDEN = 512;
// At low token occupancy, retain cross-core scoring to expose parallel work.
// Higher occupancy needs scoring savings to amortize duplicate weight inputs.
constexpr uint32_t COOPERATIVE_LOW_TOKEN_OCCUPANCY = 4;
// Projection and norm gamma are two full BF16 weight rows per score worker.
constexpr uint32_t COOPERATIVE_SCORE_WEIGHT_INPUT_ROWS = 2;
constexpr uint32_t COOPERATIVE_MAX_OUTPUT_SPLITS = 8;
constexpr uint32_t COOPERATIVE_MAX_SCORE_SPLITS = 32;
constexpr uint32_t COOPERATIVE_MAX_ROWS = 128;
constexpr uint32_t COOPERATIVE_HIDDEN_ALIGN = TILING_HIDDEN_ALIGNMENT;
constexpr uint32_t COOPERATIVE_SLOT_BYTES = 32;
constexpr uint32_t COOPERATIVE_FLOAT_BLOCK = COOPERATIVE_SLOT_BYTES / sizeof(float);
constexpr uint32_t COOPERATIVE_UB_ALLOWANCE = 32 * 1024;

struct ParallelPlan {
  uint32_t usedCores{0};
  uint32_t outputSplits{0};
  uint32_t scoreSplits{0};
  uint32_t tileElems{0};
  uint64_t workspaceBytes{0};
  uint32_t residentGroup{0};  // Reserved for existing tiling/probe layout; always zero.
  uint32_t rowParallel{0};
  uint32_t tokenGroupSize{0};
  uint32_t cachedRows{0};  // Additional BF16 rows retained by the output owner.
};

// Cooperative kernels are reserved for work shared by multiple score workers.
// A one-worker token group belongs to the legacy token-parallel kernels.
inline bool ShouldUseCooperativeKernel(const ParallelPlan& plan) {
  return plan.usedCores != 0 && plan.tokenGroupSize != 1;
}

inline uint64_t RowParallelUbBytes(uint32_t rows, uint64_t tile, bool regBase = false) {
  const uint64_t metaAlign =
      (static_cast<uint64_t>(rows) + COOPERATIVE_FLOAT_BLOCK - 1) / COOPERATIVE_FLOAT_BLOCK * COOPERATIVE_FLOAT_BLOCK;
  const uint64_t metaElems =
      regBase ? (metaAlign + COOPERATIVE_HIDDEN_ALIGN - 1) / COOPERATIVE_HIDDEN_ALIGN * COOPERATIVE_HIDDEN_ALIGN
              : std::max<uint64_t>(metaAlign, COOPERATIVE_HIDDEN_ALIGN);
  const uint64_t slots = std::max<uint64_t>(metaAlign, rows);
  const uint32_t rowPadding =
      !regBase && tile * sizeof(float) % COOPERATIVE_UB_ADDRESS_PERIOD_BYTES == 0 ? COOPERATIVE_ROW_PADDING_BYTES : 0;
  return tile * (4 * sizeof(uint16_t) + 3 * sizeof(float)) +
         (2 * metaElems + metaAlign * COOPERATIVE_FLOAT_BLOCK + slots * COOPERATIVE_FLOAT_BLOCK +
          2 * COOPERATIVE_FLOAT_BLOCK) *
             sizeof(float) +
         COOPERATIVE_SLOT_BYTES + COOPERATIVE_UB_ALLOWANCE + rowPadding;
}

// Conservative admission proxy, not a hardware latency prediction. Candidate and
// weight rows have the same H and BF16 width, so their row-byte factors cancel.
// Saved row units describe a shorter critical path, not fewer candidate reads.
// At high occupancy require positive savings beyond duplicate weight-row reads;
// equality leaves no margin for readiness synchronization and stays token-local.
inline bool HasAmortizedScoreSavings(uint32_t tokens, uint32_t rows, uint32_t availableCores, uint32_t scoreWorkers,
                                     uint64_t scoreWaves) {
  if (tokens == 0 || availableCores == 0 || scoreWorkers < tokens || scoreWorkers > availableCores || scoreWaves == 0 ||
      scoreWaves >= rows) {
    return false;
  }
  if (tokens <= availableCores / COOPERATIVE_LOW_TOKEN_OCCUPANCY) return true;
  const uint64_t savedScoreRows = static_cast<uint64_t>(tokens) * (rows - scoreWaves);
  const uint64_t duplicateWeightRows =
      static_cast<uint64_t>(COOPERATIVE_SCORE_WEIGHT_INPUT_ROWS) * (scoreWorkers - tokens);
  return savedScoreRows > duplicateWeightRows;
}

inline bool HasRowParallelScoreSavings(uint32_t tokens, uint32_t rows, uint32_t cores) {
  if (cores == 0 || tokens == 0 || rows < 2) return false;
  const uint64_t tasks = static_cast<uint64_t>(tokens) * rows;
  const uint32_t workers = static_cast<uint32_t>(std::min<uint64_t>(cores, tasks));
  const uint64_t scoreWaves = (tasks + workers - 1) / workers;
  return HasAmortizedScoreSavings(tokens, rows, cores, workers, scoreWaves);
}

// A5 emits the reusable BF16 row directly, so token groups need no output queue.
// A one-worker group also skips the GM score queues.
inline uint64_t TokenGroupUbBytes(uint32_t rows, uint64_t tile, bool regBase, uint32_t group) {
  if (!regBase) return RowParallelUbBytes(rows, tile, regBase);
  uint64_t bytes = RowParallelUbBytes(rows, tile, regBase) - tile * sizeof(uint16_t);
  if (group == 1) {
    const uint64_t metaAlign =
        (static_cast<uint64_t>(rows) + COOPERATIVE_FLOAT_BLOCK - 1) / COOPERATIVE_FLOAT_BLOCK * COOPERATIVE_FLOAT_BLOCK;
    bytes -= (metaAlign + 1) * COOPERATIVE_SLOT_BYTES;
  }
  return bytes;
}

// Called only after the conservative whole-row budget fits UB.
inline ParallelPlan MakeLocalRowPlan(uint32_t tokens, uint32_t rows, uint64_t tile, uint64_t ubBytes, bool regBase) {
  ParallelPlan plan;
  plan.usedCores = tokens;
  plan.outputSplits = plan.scoreSplits = plan.rowParallel = plan.tokenGroupSize = 1;
  plan.tileElems = static_cast<uint32_t>(tile);
  const uint64_t spare = ubBytes - TokenGroupUbBytes(rows, tile, regBase, 1);
  plan.cachedRows = static_cast<uint32_t>(std::min<uint64_t>(rows - 1, spare / (tile * sizeof(uint16_t))));
  return plan;
}

// Only choose cooperation when token parallelism uses at most half the AIVs.
// Prefer whole-H output ownership when the full-row buffer budget fits UB.
inline ParallelPlan MakeParallelPlan(uint32_t tokens, uint32_t rows, uint32_t hidden, uint32_t cores, uint64_t ubBytes,
                                     bool outputNorm, bool supportsCooperative, bool regBase = false) {
  ParallelPlan plan;
  if (!supportsCooperative || tokens == 0 || rows < 2 || rows > COOPERATIVE_MAX_ROWS ||
      hidden < COOPERATIVE_MIN_HIDDEN || tokens > cores / COOPERATIVE_CORE_GAIN) {
    return plan;
  }
  const uint64_t rowTasks = static_cast<uint64_t>(tokens) * rows;
  const uint64_t wholeTile = (static_cast<uint64_t>(hidden) + COOPERATIVE_HIDDEN_ALIGN - 1) / COOPERATIVE_HIDDEN_ALIGN *
                             COOPERATIVE_HIDDEN_ALIGN;
  if (RowParallelUbBytes(rows, wholeTile, regBase) <= ubBytes) {
    // Experimental uniform groups, sized by cores and critical scoring waves.
    if (tokens > cores / COOPERATIVE_LOW_TOKEN_OCCUPANCY) {
      const uint32_t maxGroup = std::min(rows, cores / tokens);
      const uint32_t waves = (rows + maxGroup - 1) / maxGroup;
      const uint32_t group = (rows + waves - 1) / waves;
      plan.usedCores = tokens * group;
      plan.outputSplits = plan.scoreSplits = plan.rowParallel = 1;
      plan.tokenGroupSize = group;
      plan.tileElems = static_cast<uint32_t>(wholeTile);
      const uint32_t ownedRows = (rows + group - 1) / group;
      const uint64_t spare = ubBytes - TokenGroupUbBytes(rows, wholeTile, regBase, group);
      plan.cachedRows = static_cast<uint32_t>(std::min<uint64_t>(ownedRows - 1, spare / (wholeTile * sizeof(uint16_t))));
      plan.workspaceBytes = static_cast<uint64_t>(tokens) * rows * COOPERATIVE_SLOT_BYTES;
      return plan;
    }
    // A2/A3 high-occupancy groups retain global scheduling. If even the global
    // plan cannot amortize its worker loads, use the legacy token path.
    if (!regBase && !HasRowParallelScoreSavings(tokens, rows, cores)) {
      return MakeLocalRowPlan(tokens, rows, wholeTile, ubBytes, regBase);
    }
    const uint32_t maxGroup = std::min(rows, cores / tokens);
    const uint32_t groupWaves = (rows + maxGroup - 1) / maxGroup;
    const uint64_t globalWaves = (rowTasks + cores - 1) / cores;
    if (groupWaves <= globalWaves) {
      // Use the smallest uniform group with the same critical score-row count.
      uint32_t group = (rows + groupWaves - 1) / groupWaves;
      // At high token occupancy, two duplicated weight rows per extra worker
      // must be amortized by enough scoring rows saved; otherwise stay local.
      const bool occupied = tokens > cores / COOPERATIVE_LOW_TOKEN_OCCUPANCY;
      if (occupied && (groupWaves == 1 || rows - groupWaves < COOPERATIVE_SCORE_WEIGHT_INPUT_ROWS * (group - 1)))
        group = 1;
      // One worker per candidate already uses the original optimal schedule.
      if (group < rows) {
        plan.tokenGroupSize = group;
        const uint32_t ownedRows = (rows + group - 1) / group;
        const uint64_t rowBytes = wholeTile * sizeof(uint16_t);
        const uint64_t spare = ubBytes - TokenGroupUbBytes(rows, wholeTile, regBase, group);
        plan.cachedRows = static_cast<uint32_t>(std::min<uint64_t>(ownedRows - 1, spare / rowBytes));
        // Keep global scheduling unless grouping actually saves worker loads.
        // A2/A3 high-occupancy multi-worker groups did not amortize their barrier.
        // Local execution needs at least half the candidate rows available in UB.
        const uint64_t globalCores = std::min<uint64_t>(cores, rowTasks);
        const bool worthwhile =
            group == 1 ? (plan.cachedRows + 1) * 2 >= rows : tokens * group < globalCores && (!occupied || regBase);
        if (!worthwhile) {
          plan.tokenGroupSize = 0;
          plan.cachedRows = 0;
          if (!HasRowParallelScoreSavings(tokens, rows, cores))
            return MakeLocalRowPlan(tokens, rows, wholeTile, ubBytes, regBase);
        }
      }
    } else if (!HasRowParallelScoreSavings(tokens, rows, cores)) {
      return MakeLocalRowPlan(tokens, rows, wholeTile, ubBytes, regBase);
    }
    plan.usedCores = plan.tokenGroupSize != 0 ? tokens * plan.tokenGroupSize
                                              : static_cast<uint32_t>(std::min<uint64_t>(cores, rowTasks));
    const uint64_t scoreWaves = plan.tokenGroupSize > 1 ? (rows + plan.tokenGroupSize - 1) / plan.tokenGroupSize
                                                        : (rowTasks + plan.usedCores - 1) / plan.usedCores;
    if (plan.tokenGroupSize != 1 && !HasAmortizedScoreSavings(tokens, rows, cores, plan.usedCores, scoreWaves)) {
      return MakeLocalRowPlan(tokens, rows, wholeTile, ubBytes, regBase);
    }
    plan.scoreSplits = 1;
    plan.outputSplits = 1;
    plan.tileElems = static_cast<uint32_t>(wholeTile);
    plan.workspaceBytes = plan.tokenGroupSize == 1 ? 0 : rowTasks * COOPERATIVE_SLOT_BYTES;
    plan.rowParallel = 1;
    return plan;
  }
  // UB capacity, rather than a fixed H threshold, selects the fallback.
  // Slice tasks may outnumber cores and are scheduled with a strided loop.
  const uint32_t maxScoreSplits = std::min(COOPERATIVE_MAX_SCORE_SPLITS, hidden / COOPERATIVE_MIN_HIDDEN);
  const uint32_t firstScoreSplits =
      static_cast<uint32_t>(std::min<uint64_t>(maxScoreSplits, std::max<uint64_t>(2, cores / rowTasks)));
  const uint32_t outputSplits =
      std::min({COOPERATIVE_MAX_OUTPUT_SPLITS, cores / tokens, hidden / COOPERATIVE_MIN_HIDDEN});
  const uint64_t units = (static_cast<uint64_t>(hidden) + COOPERATIVE_HIDDEN_ALIGN - 1) / COOPERATIVE_HIDDEN_ALIGN;
  for (uint32_t scoreSplits = firstScoreSplits; scoreSplits <= maxScoreSplits; ++scoreSplits) {
    const uint64_t tileElems =
        std::max((units + scoreSplits - 1) / scoreSplits, (units + outputSplits - 1) / outputSplits) *
        COOPERATIVE_HIDDEN_ALIGN;
    const uint64_t metaAlign =
        (static_cast<uint64_t>(rows) + COOPERATIVE_FLOAT_BLOCK - 1) / COOPERATIVE_FLOAT_BLOCK * COOPERATIVE_FLOAT_BLOCK;
    // Three BF16 rows (input queue, output queue, reusable row) and three FP32
    // rows (score weight, current row, accumulator); metadata includes Brcb's
    // full eight-block destination, even when only its first block is used.
    const uint64_t metaElems =
        regBase ? (metaAlign + COOPERATIVE_HIDDEN_ALIGN - 1) / COOPERATIVE_HIDDEN_ALIGN * COOPERATIVE_HIDDEN_ALIGN
                : std::max<uint64_t>(metaAlign, COOPERATIVE_HIDDEN_ALIGN);
    const uint64_t slotCount =
        std::max({metaAlign, static_cast<uint64_t>(rows) * scoreSplits, static_cast<uint64_t>(outputSplits)});
    const uint64_t requiredUb = tileElems * (3 * sizeof(uint16_t) + 3 * sizeof(float)) +
                                (2 * metaElems + metaAlign * COOPERATIVE_FLOAT_BLOCK +
                                 slotCount * COOPERATIVE_FLOAT_BLOCK + 2 * COOPERATIVE_FLOAT_BLOCK) *
                                    sizeof(float) +
                                COOPERATIVE_SLOT_BYTES + COOPERATIVE_UB_ALLOWANCE;
    if (requiredUb > ubBytes) {
      continue;
    }
    plan.outputSplits = outputSplits;
    plan.scoreSplits = scoreSplits;
    plan.tileElems = static_cast<uint32_t>(tileElems);
    const uint64_t scoreTasks = rowTasks * scoreSplits;
    const uint32_t outputTasks = tokens * plan.outputSplits;
    plan.usedCores = std::max(static_cast<uint32_t>(std::min<uint64_t>(cores, scoreTasks)), outputTasks);
    // RMS reads and score writes can overlap across different cores. Use
    // separate regions, so a score cannot overwrite another core's RMS input.
    plan.workspaceBytes =
        (scoreTasks * (scoreSplits > 1 ? 2 : 1) + (outputNorm ? outputTasks : 0)) * COOPERATIVE_SLOT_BYTES;
    return plan;
  }
  return plan;
}

}  // namespace AttnResFwd
#endif
