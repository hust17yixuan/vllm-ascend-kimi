# SPDX-License-Identifier: Apache-2.0
"""Execute the production legacy QSFA tail-fill body with bounded CPU DMA buffers.

This checks exact NZ addresses and instruction count, not Ascend pipeline timing.
Run standalone with Python's unittest; a C++17 host compiler is required.
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HEADER = (
    ROOT
    / "csrc/attention/kv_quant_sparse_flash_attention_vllm/op_kernel"
    / "kv_quant_sparse_flash_attention_vllm_service_vector_mla.h"
)

PREFIX = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
using K_ROPE_T = uint16_t;
constexpr uint64_t FP32_BLOCK_ELEMENT_NUM = 8;
constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 4;
constexpr uint32_t INPUT1_BUFFER_OFFSET = 32768;
namespace AscendC { enum class HardEvent {MTE3_V,MTE3_MTE2,V_MTE3}; }
template<AscendC::HardEvent> void SetFlag(uint64_t) {}
template<AscendC::HardEvent> void WaitFlag(uint64_t) {}
bool unlikely(bool x) { return x; }
struct DataCopyExtParams {uint32_t blockCount=0,blockLen=0,srcStride=0,dstStride=0;};
template<class T> struct LocalTensor {
    std::vector<T>* data;
    template<class U> LocalTensor<U> ReinterpretCast() {return {reinterpret_cast<std::vector<U>*>(data)};}
};
template<class T> struct GlobalTensor {
    std::vector<T>* data; size_t offset=0;
    GlobalTensor operator[](size_t n) const {return {data,offset+n};}
};
template<class T> void Duplicate(LocalTensor<T> out,T value,uint32_t count) {
    if (count*sizeof(T)>INPUT1_BUFFER_OFFSET) throw std::runtime_error("zero fill exceeds one UB half");
    std::fill_n(out.data->begin(),count,value);
}
uint32_t dmaCalls=0;
template<class T> void DataCopyPad(GlobalTensor<T> dst,LocalTensor<T> src,DataCopyExtParams p) {
    ++dmaCalls;
    for(uint32_t b=0;b<p.blockCount;++b) {
        size_t so=b*(p.blockLen+p.srcStride*32ULL), d=dst.offset*sizeof(T)+b*(p.blockLen+p.dstStride);
        if(so+p.blockLen>src.data->size()*sizeof(T) || d+p.blockLen>dst.data->size()*sizeof(T))
            throw std::runtime_error("DMA buffer overflow");
        std::memcpy(reinterpret_cast<uint8_t*>(dst.data->data())+d,reinterpret_cast<uint8_t*>(src.data->data())+so,p.blockLen);
    }
}
struct {uint32_t headDim=512,headDimRope=64,s2BaseSize=512;} constInfo;
struct {uint64_t loop=0;} runInfo;
std::vector<uint16_t> ub(32768,0x1234);
LocalTensor<uint16_t> kvMergUb_{&ub};
std::vector<uint16_t> gm(4*512*576,0x5a5a);
GlobalTensor<uint16_t> kvMergeGm_{&gm};
void productionTail(int64_t qsfaS2GmStartOffset,int64_t qsfaMte2Size,int64_t qsfaS2GmLimit) {
    int64_t qsfaMergeMte3Idx=0;
"""

SUFFIX = r"""
}
int main() {
    uint32_t cases=0,maxCalls=0;
    for(auto start: {0,1,15,128,130,256}) {
        int limit=std::min(start+256,512);
        for(int valid=0;valid<=limit-start;++valid) {
            for(uint64_t slot: {0ULL,1ULL,3ULL,4ULL,7ULL}) {
                std::fill(gm.begin(),gm.end(),0x5a5a);std::fill(ub.begin(),ub.end(),0x1234);
                runInfo.loop=slot;dmaCalls=0;productionTail(start,valid,limit);
                uint32_t expectedCalls=2*((limit-start-valid+31)/32);
                for(size_t index=0;index<gm.size();++index) {
                    size_t local=index%(512*576), row=(local%(512*16))/16;
                    bool zero=index/(512*576)==slot%4 && row>=static_cast<size_t>(start+valid)
                              && row<static_cast<size_t>(limit);
                    if(gm[index]!=(zero?0:0x5a5a)) {std::cerr<<"NZ write mismatch at "<<index;return 1;}
                }
                maxCalls=std::max(maxCalls,dmaCalls);
                if(dmaCalls>expectedCalls) {std::cerr<<"excess DMA calls: "<<dmaCalls<<" > "<<expectedCalls;return 2;}
                ++cases;
            }
        }
    }
    std::cout<<"{\"cases\":"<<cases<<",\"max_dma_calls\":"<<maxCalls<<"}";
}
"""


def production_body():
    source = HEADER.read_text(encoding="utf-8")
    marker = "if (unlikely(qsfaS2GmStartOffset + qsfaMte2Size < qsfaS2GmLimit))"
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class SparseTailZeroingTest(unittest.TestCase):
    def test_exact_nz_writes_with_bounded_dma_count(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.skipTest("C++17 host compiler unavailable")
        with tempfile.TemporaryDirectory(prefix="qsfa-tail-") as directory:
            cpp = Path(directory) / "tail.cpp"
            executable = Path(directory) / "tail"
            cpp.write_text(PREFIX + production_body() + SUFFIX, encoding="utf-8")
            build = subprocess.run(
                [compiler, "-std=c++17", "-O2", str(cpp), "-o", str(executable)], capture_output=True, text=True
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertGreater(summary["cases"], 5000)
            self.assertLessEqual(summary["max_dma_calls"], 16)


if __name__ == "__main__":
    unittest.main()
