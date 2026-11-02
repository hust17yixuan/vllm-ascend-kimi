// SPDX-License-Identifier: Apache-2.0
#ifndef QSFA_CANDIDATE_METADATA_H
#define QSFA_CANDIDATE_METADATA_H

// Metadata certifies a compact nonnegative prefix followed only by -1.
// A negative count explicitly requests the legacy path (e.g. holes).
// The producer must generate both fields in the same final merge as indices.
__aicore__ inline bool QsfaCandidateMetadataRemovesTail(int count, long long slots)
{
    // Match the existing tail guard: retain a short suffix to preserve the
    // original reduction extent and raw FP32 MAX/SUM rounding near a full row.
    constexpr long long MIN_TRIMMABLE_TAIL = 32;
    return count >= 0 && count < slots &&
        (slots <= MIN_TRIMMABLE_TAIL || slots - count >= MIN_TRIMMABLE_TAIL);
}

__aicore__ inline bool QsfaCanUseCandidateMetadata(int count, int maxId, long long slots, long long threshold)
{
    return threshold > 0 && count >= 0 && count <= slots &&
        ((count == 0 && maxId == -1) || (count > 0 && maxId >= 0 && maxId < threshold));
}
#endif
