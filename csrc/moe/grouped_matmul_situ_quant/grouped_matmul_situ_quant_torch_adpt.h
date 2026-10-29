/*
 * PyTorch bridge for the CANN GroupedMatmulSituQuant ACLNN ABI on A5.
 * The matching OPS package fuses MXFP8 x MXFP4 GMM, SiTU and output MXQuant.
 *
 * Both stacked and per-expert NZ TensorLists preserve the existing storage.
 * ND wrappers first convert weights to NZ. Outputs are FP8 (M, N/2) and
 * E8M0 (M, ceil(N/128), 2), as required by the following grouped matmul.
 *
 * A5 uses dequantMode=1, dequantDtype=0, quantMode=2, activateLeft=true;
 * bias, weightAssistMatrix and smoothScale must be absent. The supplied
 * tuningConfig is forwarded. Group-list types 0/1 mean cumsum/counts.
 * The former private same-name ACLNN ABI is incompatible with this bridge.
 */
#include <tuple>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"

namespace ascend_kernel {

namespace {

// ACL format / dtype constants (torch_npu int enums, verified on-device)
constexpr int64_t kAclFormatNd = 2;
constexpr int64_t kAclCastTargetFractalNz = 29;      // aclnn format-cast target id
constexpr int64_t kNpuFormatFractalNz = 29;          // torch_npu Format::FRACTAL_NZ tag
constexpr int64_t kNpuFormatFractalNzC0_16 = 50;     // torch_npu Format::FRACTAL_NZ_C0_16 tag (cast result)
constexpr int64_t kAclDtFloat8E4m3Fn = 292;
constexpr int64_t kAclDtFloat4E2m1FnX2 = 296;

// Accepted enum matrix (see file header)
constexpr int64_t kDequantModeMx = 1;
constexpr int64_t kDequantDtypeBf16 = 0;
constexpr int64_t kQuantModeMx = 2;

constexpr uint32_t SITU_MAIN_BLOCK_N2_DEV = 64;

bool IsNullOrUndefined(const std::optional<at::Tensor> &t)
{
    return !t.has_value() || !t->defined() || t->numel() == 0;
}

// §3.3 parameter behavior matrix — shared by all four entry functions.
void ValidateV2Params(const std::optional<at::Tensor> &weightAssistMatrix, const std::optional<at::Tensor> &bias,
                      const std::optional<at::Tensor> &smoothScale, int64_t dequantMode, int64_t dequantDtype,
                      int64_t quantMode, int64_t groupListType)
{
    TORCH_CHECK(IsNullOrUndefined(bias),
                "gmm_situ_quant: bias is not supported by this SiTU variant (pass None); non-empty bias would be "
                "silently wrong, so it is rejected explicitly");
    TORCH_CHECK(IsNullOrUndefined(smoothScale),
                "gmm_situ_quant: smoothScale is not supported (pass None); rejected explicitly");
    TORCH_CHECK(IsNullOrUndefined(weightAssistMatrix),
                "gmm_situ_quant: weightAssistMatrix must be None on A5");
    TORCH_CHECK(dequantMode == kDequantModeMx,
                "gmm_situ_quant: only dequantMode=1 (MX joint data+scale antiquant, A8W4) is implemented, got ",
                dequantMode);
    TORCH_CHECK(dequantDtype == kDequantDtypeBf16,
                "gmm_situ_quant: only dequantDtype=0 (BF16 intermediate GEMM result) is implemented, got ",
                dequantDtype);
    TORCH_CHECK(quantMode == kQuantModeMx,
                "gmm_situ_quant: only quantMode=2 (dynamic MX quant, FP8-E4M3 out + E8M0 scale) is implemented, got ",
                quantMode);
    TORCH_CHECK(groupListType == 0 || groupListType == 1, "gmm_situ_quant: groupListType must be 0 or 1, got ",
                groupListType);
}

// Compose per-expert plain (non-internal-format) tensors into one stacked
// byte buffer with a single at::cat device op.
at::Tensor CatTensorList(const std::vector<at::Tensor> &list)
{
    const int64_t e = static_cast<int64_t>(list.size());
    TORCH_CHECK(e > 0, "tensor list must not be empty");
    std::vector<at::Tensor> byteViews;
    byteViews.reserve(static_cast<size_t>(e));
    for (const auto &t : list) {
        TORCH_CHECK(t.is_privateuseone(), "tensor list element must be a NPU device tensor");
        TORCH_CHECK(t.is_contiguous(), "tensor list element must be contiguous");
        byteViews.push_back(t.view(at::kByte).reshape({-1}));
    }
    return at::cat(byteViews, 0);
}

// ND stacked -> NZ byte stream via the production aclnn format cast.
at::Tensor CastNdToNz(const at::Tensor &w)
{
    return at_npu::native::custom_ops::npu_format_cast(w, kAclCastTargetFractalNz,
                                                                kAclDtFloat8E4m3Fn, kAclDtFloat4E2m1FnX2);
}

struct GmmFp4WeightList {
    const std::vector<at::Tensor> &tensors;
};

// Torch describes packed FP4 in byte elements. CANN's public GMM ABI uses
// logical nibble elements, including NZ storage dimensions and offsets.
// Keep this conversion local: the retained private operators use byte views.
aclTensorList *ConvertType(const GmmFp4WeightList &weights)
{
    static const auto createTensor = GET_OP_API_FUNC(aclCreateTensor);
    static const auto createList = GET_OP_API_FUNC(aclCreateTensorList);
    TORCH_CHECK(createTensor != nullptr && createList != nullptr, "CANN tensor descriptor API is unavailable");
    std::vector<const aclTensor *> tensors;
    tensors.reserve(weights.tensors.size());
    for (const auto &weight : weights.tensors) {
        const auto dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(weight.scalar_type())];
        TORCH_CHECK(dtype == ACL_FLOAT4_E2M1, "GMM SiTU weights must have packed FP4 E2M1 dtype");
        auto shape = weight.sizes().vec();
        auto strides = weight.strides().vec();
        TORCH_CHECK(shape.size() >= 2 && strides.back() == 1, "GMM SiTU weights must have an N-major packed view");
        auto *storage = vllm_ascend::NPUBridge::GetNpuStorageImpl(weight);
        auto storageShape = storage->npu_desc_.storage_sizes_;
        auto format = storage->npu_desc_.npu_format_;
        TORCH_CHECK(!storageShape.empty(), "GMM SiTU NZ storage shape must not be empty");
        TORCH_CHECK(format == ACL_FORMAT_FRACTAL_NZ_C0_16 || format == ACL_FORMAT_FRACTAL_NZ,
                    "Unsupported GMM SiTU NZ storage format");
        shape.back() *= 2;
        for (size_t dim = 0; dim + 1 < strides.size(); ++dim) {
            strides[dim] *= 2;
        }
        storageShape.back() *= 2;
        // The supplied kernel consumes NZ tiles of 16 x 32 logical FP4
        // elements and registers the public FRACTAL_NZ format, not PTA's
        // internal C0 tags. Check the physical tile before normalizing it.
        TORCH_CHECK(storageShape.size() >= 4 && storageShape[storageShape.size() - 2] == 16 &&
                    storageShape.back() == 32, "GMM SiTU requires 16 x 32 logical FP4 NZ tiles");
        format = ACL_FORMAT_FRACTAL_NZ;
        tensors.push_back(createTensor(shape.data(), shape.size(), dtype, strides.data(), weight.storage_offset() * 2,
                                       format, storageShape.data(), storageShape.size(),
                                       const_cast<void *>(weight.storage().data())));
    }
    return createList(tensors.data(), tensors.size());
}

// Shared core: dynamic ACL inputs encode either one stacked tensor or E
// independent per-expert tensors as an address table. Tensor descriptors and
// the address table are created for the launch; the tensor storage is reused.
std::tuple<at::Tensor, at::Tensor> RunV2Core(const at::Tensor &x, const at::Tensor &xScale,
                                            const std::vector<at::Tensor> &weights,
                                            const std::vector<at::Tensor> &weightScales,
                                            const at::Tensor &groupList, int64_t e, int64_t n, double beta,
                                            double linearBeta, int64_t groupListType,
                                            const std::optional<std::vector<int64_t>> &tuningConfigOptional)
{
    const int64_t mCap = x.sizes()[0];
    const int64_t k = x.sizes()[1];
    const int64_t n2 = n / 2;

    TORCH_CHECK(e > 0 && !weights.empty(), "weight must be non-empty");
    TORCH_CHECK(weights.size() == 1 || weights.size() == static_cast<size_t>(e),
                "weight must contain one stacked tensor or E per-expert tensors");
    TORCH_CHECK(weightScales.size() == weights.size(), "weightScale must use the same stacked/list form as weight");
    TORCH_CHECK(k % 64 == 0, "K must be a multiple of 64 (MX scale pairing)");
    TORCH_CHECK(n2 % SITU_MAIN_BLOCK_N2_DEV == 0, "N/2 must be a multiple of 64");
    TORCH_CHECK(groupList.is_privateuseone(), "groupList must be a NPU device tensor (graph-capturable contract)");
    TORCH_CHECK(groupList.scalar_type() == at::kLong, "groupList must be int64");
    TORCH_CHECK(groupList.numel() == e, "groupList length must equal E");
    TORCH_CHECK(beta > 0.0 && linearBeta > 0.0,
                "gmm_situ_quant: beta and linearBeta must be positive on A5");

    auto dev = at::device(at::kPrivateUse1);
    at::Tensor y = at::empty({mCap, n2}, dev.dtype(at::kFloat8_e4m3fn));
    at::Tensor yScale = at::empty({mCap, (n2 + 63) / 64, 2}, dev.dtype(at::kFloat8_e8m0fnu)); // = (M, ceil(N/128), 2), golden 同形

    // An EP rank can legitimately receive no routed tokens. Preserve the
    // inferred empty output shapes and avoid launching a kernel with empty
    // storage; all metadata validation above still applies to this path.
    if (mCap == 0) {
        return std::make_tuple(y, yScale);
    }

    GmmFp4WeightList weightList{weights};
    at::TensorList weightScaleList(weightScales);
    // A5 does not consume an assist matrix. The supplied CANN OPS package
    // nevertheless registers it as a dynamic FLOAT32 ND input: a nullptr
    // cannot generate a binary-selection key, and a zero-length TensorList
    // fails its host validation. One zero-element tensor supplies only the
    // descriptor, without allocating assist data or changing the MX math.
    const std::vector<at::Tensor> assistPlaceholders{at::empty({0}, x.options().dtype(at::kFloat))};
    const at::TensorList assistList(assistPlaceholders);
    const std::optional<at::Tensor> none;
    const std::optional<at::IntArrayRef> tuning = tuningConfigOptional.has_value()
        ? std::optional<at::IntArrayRef>(*tuningConfigOptional) : std::nullopt;
    const float betaFloat = static_cast<float>(beta);
    const float linearBetaFloat = static_cast<float>(linearBeta);
    const bool activateLeft = true;
    // CANN's public ABI uses float scalars, unlike the Torch schema's double.
    EXEC_NPU_CMD(aclnnGroupedMatmulSituQuant, x, weightList, weightScaleList,
                 assistList, none, xScale, none, groupList, kDequantModeMx,
                 kDequantDtypeBf16, kQuantModeMx, groupListType, tuning,
                 betaFloat, linearBetaFloat, activateLeft,
                 y, yScale);
    return std::make_tuple(y, yScale);
}

void ValidateXScales(const at::Tensor &x, const at::Tensor &xScale)
{
    TORCH_CHECK(x.is_privateuseone(), "x must be a NPU device tensor");
    TORCH_CHECK(xScale.is_privateuseone(), "xScale must be a NPU device tensor");
    const int64_t mCap = x.sizes()[0];
    const int64_t k = x.sizes()[1];
    TORCH_CHECK(xScale.numel() >= mCap * (k / 32), "xScale numel inconsistent with (M_cap, K)");
}

void ValidateWScaleNumel(const at::Tensor &wScale, int64_t e, int64_t k, int64_t n)
{
    TORCH_CHECK(wScale.is_privateuseone(), "weightScale must be a NPU device tensor");
    const int64_t kb = (k + 63) / 64;
    TORCH_CHECK(wScale.numel() == e * kb * n * 2, "weightScale numel must be E*ceil(K/64)*N*2, got ", wScale.numel(),
                ", expected ", e * kb * n * 2);
}

} // namespace

// ---- entry 1: gmm_situ_quant (ND weight, stacked) ----
std::tuple<at::Tensor, at::Tensor> gmm_situ_quant_v2_nd(
    const at::Tensor &x, const at::Tensor &weight, const at::Tensor &weightScale,
    const std::optional<at::Tensor> &weightAssistMatrix, const std::optional<at::Tensor> &bias,
    const at::Tensor &xScale, const std::optional<at::Tensor> &smoothScale, const at::Tensor &groupList,
    int64_t dequantMode, int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
    const std::optional<std::vector<int64_t>> &tuningConfigOptional, double beta, double linearBeta)
{
    ValidateV2Params(weightAssistMatrix, bias, smoothScale, dequantMode, dequantDtype, quantMode, groupListType);
    ValidateXScales(x, xScale);

    TORCH_CHECK(weight.is_privateuseone(), "weight must be a NPU device tensor");
    const int64_t e = weight.sizes()[0];
    const int64_t k = x.sizes()[1];
    const int64_t n = weight.numel() / (e * (k / 2));
    TORCH_CHECK(weight.numel() == e * n * (k / 2), "weight must be (E, N, K/2) ND packed");
    TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(weight) == kAclFormatNd,
                "gmm_situ_quant expects ND-format weight (use gmm_situ_quant_weight_nz for FRACTAL_NZ weight)");
    TORCH_CHECK(weight.is_contiguous(), "ND weight must be contiguous");
    ValidateWScaleNumel(weightScale, e, k, n);

    at::Tensor wNz = CastNdToNz(weight);
    return RunV2Core(x, xScale, std::vector<at::Tensor>{wNz}, std::vector<at::Tensor>{weightScale}, groupList,
                     e, n, beta, linearBeta, groupListType, tuningConfigOptional);
}

// ---- entry 2: gmm_situ_quant_weight_nz (NZ weight, stacked) ----
std::tuple<at::Tensor, at::Tensor> gmm_situ_quant_v2_nz(
    const at::Tensor &x, const at::Tensor &weight, const at::Tensor &weightScale,
    const std::optional<at::Tensor> &weightAssistMatrix, const std::optional<at::Tensor> &bias,
    const at::Tensor &xScale, const std::optional<at::Tensor> &smoothScale, const at::Tensor &groupList,
    int64_t dequantMode, int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
    const std::optional<std::vector<int64_t>> &tuningConfigOptional, double beta, double linearBeta)
{
    ValidateV2Params(weightAssistMatrix, bias, smoothScale, dequantMode, dequantDtype, quantMode, groupListType);
    ValidateXScales(x, xScale);

    TORCH_CHECK(weight.is_privateuseone(), "weight must be a NPU device tensor");
    const int64_t e = weight.sizes()[0];
    const int64_t k = x.sizes()[1];
    const int64_t n = weight.numel() / (e * (k / 2));
    TORCH_CHECK(weight.numel() == e * n * (k / 2), "weight numel inconsistent with (E, N, K/2)");
    const int64_t wFmt = at_npu::native::custom_ops::get_npu_format(weight);
    TORCH_CHECK(wFmt == kNpuFormatFractalNzC0_16 || wFmt == kNpuFormatFractalNz,
                "gmm_situ_quant_weight_nz expects FRACTAL_NZ weight (format tag FRACTAL_NZ_C0_16/FRACTAL_NZ; use "
                "gmm_situ_quant for ND weight), got tag ", wFmt);
    ValidateWScaleNumel(weightScale, e, k, n);

    return RunV2Core(x, xScale, std::vector<at::Tensor>{weight}, std::vector<at::Tensor>{weightScale}, groupList,
                     e, n, beta, linearBeta, groupListType, tuningConfigOptional);
}

// ---- entry 1.list: gmm_situ_quant.list (ND weight TensorList) ----
std::tuple<at::Tensor, at::Tensor> gmm_situ_quant_v2_nd_list(
    const at::Tensor &x, const std::vector<at::Tensor> &weight, const std::vector<at::Tensor> &weightScale,
    const std::optional<std::vector<at::Tensor>> &weightAssistMatrix, const std::optional<at::Tensor> &bias,
    const at::Tensor &xScale, const std::optional<at::Tensor> &smoothScale, const at::Tensor &groupList,
    int64_t dequantMode, int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
    const std::optional<std::vector<int64_t>> &tuningConfigOptional, double beta, double linearBeta)
{
    std::optional<at::Tensor> assist =
        weightAssistMatrix.has_value() && !weightAssistMatrix->empty() ? std::optional<at::Tensor>((*weightAssistMatrix)[0])
                                                                      : std::nullopt;
    ValidateV2Params(assist, bias, smoothScale, dequantMode, dequantDtype, quantMode, groupListType);
    ValidateXScales(x, xScale);

    TORCH_CHECK(!weight.empty(), "weight list must not be empty");
    TORCH_CHECK(weightScale.size() == weight.size(), "weightScale list length must equal weight list length");
    const int64_t e = static_cast<int64_t>(weight.size());
    const int64_t k = x.sizes()[1];
    const int64_t perExpert = weight[0].numel();
    TORCH_CHECK(perExpert % (k / 2) == 0, "each weight element must be (N, K/2) ND packed");
    const int64_t n = perExpert / (k / 2);
    for (const auto &w : weight) {
        TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(w) == kAclFormatNd,
                    "gmm_situ_quant.list expects ND-format weight elements");
    }

    at::Tensor wStackedNd = CatTensorList(weight).view(weight[0].scalar_type()).view({e, n, k / 2});
    at::Tensor wScaleStacked = CatTensorList(weightScale).view(at::kFloat8_e8m0fnu).view({e, n, k / 64, 2});
    at::Tensor wNz = CastNdToNz(wStackedNd);
    return RunV2Core(x, xScale, std::vector<at::Tensor>{wNz}, std::vector<at::Tensor>{wScaleStacked}, groupList,
                     e, n, beta, linearBeta, groupListType, tuningConfigOptional);
}

// ---- entry 2.list: gmm_situ_quant_weight_nz.list (NZ weight TensorList) ----
std::tuple<at::Tensor, at::Tensor> gmm_situ_quant_v2_nz_list(
    const at::Tensor &x, const std::vector<at::Tensor> &weight, const std::vector<at::Tensor> &weightScale,
    const std::optional<std::vector<at::Tensor>> &weightAssistMatrix, const std::optional<at::Tensor> &bias,
    const at::Tensor &xScale, const std::optional<at::Tensor> &smoothScale, const at::Tensor &groupList,
    int64_t dequantMode, int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
    const std::optional<std::vector<int64_t>> &tuningConfigOptional, double beta, double linearBeta)
{
    std::optional<at::Tensor> assist =
        weightAssistMatrix.has_value() && !weightAssistMatrix->empty() ? std::optional<at::Tensor>((*weightAssistMatrix)[0])
                                                                      : std::nullopt;
    ValidateV2Params(assist, bias, smoothScale, dequantMode, dequantDtype, quantMode, groupListType);
    ValidateXScales(x, xScale);

    TORCH_CHECK(!weight.empty(), "weight list must not be empty");
    const int64_t e = static_cast<int64_t>(weight.size());
    const int64_t k = x.sizes()[1];
    const int64_t perExpert = weight[0].numel();
    TORCH_CHECK(perExpert % (k / 2) == 0, "each weight element numel inconsistent with (N, K/2)");
    const int64_t n = perExpert / (k / 2);
    for (const auto &w : weight) {
        const int64_t wFmt = at_npu::native::custom_ops::get_npu_format(w);
        TORCH_CHECK(wFmt == kNpuFormatFractalNzC0_16 || wFmt == kNpuFormatFractalNz,
                    "gmm_situ_quant_weight_nz.list expects FRACTAL_NZ weight elements");
    }

    TORCH_CHECK(weightScale.size() == weight.size(), "weightScale list length must equal weight list length");
    for (const auto &scale : weightScale) {
        ValidateWScaleNumel(scale, 1, k, n);
    }
    return RunV2Core(x, xScale, weight, weightScale, groupList, e, n, beta, linearBeta, groupListType,
                     tuningConfigOptional);
}

} // namespace ascend_kernel
