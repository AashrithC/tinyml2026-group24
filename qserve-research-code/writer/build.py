"""Build two isolated versions of QServe's prefill writer against the pinned checkout."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

REV = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"
HEADER = "applyBiasRopeUpdateKVCache.h"
EXPECTED = {HEADER:"a1298232f595a04d4d598d98d96ca7955fdb753dc8303d516be69eb39aca7127",
            "update_kv_cache.cu":"dec6364e8cbe9924b0763ce1bb60924e9d44dceec2d9702222887234f5a985b4",
            "update_kv_cache.h":"92a3a0fd047ec62d602327ef9131aaf619ed37ccf7cbff71a79fc56cb2120f7d"}
ANCHOR = "        if (valid_kv_cache_pos)\n        {\n            if constexpr (ENABLE_ZEROS)"
OWNER = "valid_kv_cache_pos && (head_idx == kv_head_idx * qheads_per_kv_head)"
BIND = '''#include "update_kv_cache.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply_bias_rope_update_kv_cache", &apply_bias_rope_update_kv_cache);
}
'''

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(upstream, folder, variant):
    assert subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()==REV
    fused = upstream/"kernels/csrc/fused_attention"
    src = fused/"fused_attention_fine_grained/fine_grained_common"
    for name, h in EXPECTED.items():
        assert digest(src/name)==h
    dest = folder/"src/fused_attention_fine_grained/fine_grained_common"
    dest.mkdir(parents=True, exist_ok=True)
    common = folder/"src/common"
    if not common.exists():
        common.symlink_to(fused/"common",target_is_directory=True)
    for name in EXPECTED:
        shutil.copyfile(src/name, dest/name)
    h = (dest/HEADER).read_text()
    assert h.count(ANCHOR)==1
    if variant=="owner":
        h=h.replace(ANCHOR,ANCHOR.replace("valid_kv_cache_pos",OWNER))
        (dest/HEADER).write_text(h)
    (dest/"binding.cpp").write_text(BIND)
    return dest

def build(upstream, output, variant):
    from torch.utils.cpp_extension import load
    folder = (output/variant).resolve()
    dest = prepare(upstream.resolve(),folder,variant)
    build_dir = folder/"obj"
    build_dir.mkdir(exist_ok=True)
    flags=["-O2","-std=c++17","-DENABLE_BF16","--use_fast_math","--expt-relaxed-constexpr","--expt-extended-lambda",
           "--threads","2","-Xcompiler=-fvisibility=hidden"]
    flags += ["-U__CUDA_NO_"+f+"__" for f in ("HALF_OPERATORS","HALF_CONVERSIONS","BFLOAT16_OPERATORS",
                                               "BFLOAT16_CONVERSIONS","BFLOAT162_OPERATORS","BFLOAT162_CONVERSIONS")]
    name="qserve_writer_"+variant
    mod = load(name=name,sources=[str(dest/"binding.cpp"),str(dest/"update_kv_cache.cu")],
               extra_cflags=["-O3","-std=c++17","-DENABLE_BF16","-fvisibility=hidden"],
               extra_cuda_cflags=flags,extra_ldflags=["-Wl,-Bsymbolic"],build_directory=str(build_dir),verbose=True)
    result=dict(variant=variant,revision=REV,header=digest(dest/HEADER),binary=digest(Path(mod.__file__)),
                ninja=digest(build_dir/"build.ninja"),arch=os.environ["TORCH_CUDA_ARCH_LIST"],compiled_sources=EXPECTED)
    (folder/"build.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("upstream",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    for mode in ("rebuilt","owner"): build(args.upstream,args.output,mode)
