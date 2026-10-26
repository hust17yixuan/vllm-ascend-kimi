# SPDX-License-Identifier: Apache-2.0
"""Run the production CMake registration rules without CANN or an NPU.

Requires Linux, CMake, Ninja and a C++ compiler. The stand-in op_build records
the real shared-library digest in an INI; the production INI converter and
production CMake rules must refresh the JSON when either input changes.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


@unittest.skipUnless(
    os.name == "posix" and all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")),
    "requires Linux CMake/Ninja/C++ toolchain",
)
class TestOpbuildRegistrationDependencies(unittest.TestCase):
    def test_library_and_ini_changes_refresh_generated_registration(self):
        rules = (REPO / "csrc/cmake/custom_build.cmake").read_text(encoding="utf-8")
        rules = rules.split("# ------------------------------------------------ opbuild", 1)[1]
        rules = rules[rules.index("if (BUILD_OPEN_PROJECT)") :]
        rules = rules.split("# ------------------------------------------------ generate adapt py", 1)[0]
        functions = (REPO / "csrc/cmake/func.cmake").read_text(encoding="utf-8")
        function = functions.split("function(add_ops_info_target)", 1)[1].split("endfunction()", 1)[0]
        function = "function(add_ops_info_target)" + function + "endfunction()"
        for optional_generators in (False, True):
            with self.subTest(optional_generators=optional_generators), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "probe.cpp"
                source.write_text('extern "C" int marker() { return 1; }\n', encoding="utf-8")
                builder = root / "op_build.py"
                builder.write_text(
                    "import hashlib, os, pathlib, sys\n"
                    "library, output = map(pathlib.Path, sys.argv[1:])\n"
                    "output.mkdir(parents=True, exist_ok=True)\n"
                    "kind = os.environ['OPS_PROJECT_NAME']\n"
                    "digest = hashlib.sha256(library.read_bytes()).hexdigest()\n"
                    "stem = {'aclnn': 'aclnn_probe', 'aclnnInner': 'aclnnInner_probe', "
                    "'aclnnExc': 'probe_proto'}[kind]\n"
                    "for suffix in ('.cpp', '.h'):\n"
                    "    (output / (stem + suffix)).write_text('// ' + digest + '\\n')\n"
                    "ini = '[Probe_' + kind + ']\\ninput0.name=x\\ninput0.paramType=required\\n'\n"
                    "ini += 'input0.dtype=int8\\ninput0.format=ND\\noutput0.name=y\\n'\n"
                    "ini += 'output0.paramType=required\\noutput0.dtype=int32\\noutput0.format=ND\\n'\n"
                    "ini += 'opFile.value=' + digest + '\\n'\n"
                    "(output / 'aic-ascend910_93-ops-info.ini').write_text(ini)\n",
                    encoding="utf-8",
                )
                optional = (
                    """
set(generate_aclnn_inner_srcs ${base_aclnn_binary_dir}/inner/aclnnInner_probe.cpp)
set(generate_exclude_proto_srcs ${base_aclnn_binary_dir}/exc/probe_proto.cpp)
"""
                    if optional_generators
                    else ""
                )
                project = f"""
cmake_minimum_required(VERSION 3.16)
project(opbuild_dependency_probe LANGUAGES CXX)
set(BUILD_OPEN_PROJECT ON)
set(ASCEND_COMPUTE_UNIT ascend910_93)
set(ASCEND_AUTOGEN_DIR ${{CMAKE_BINARY_DIR}}/autogen)
set(base_aclnn_binary_dir ${{ASCEND_AUTOGEN_DIR}})
set(CUSTOM_DIR ${{CMAKE_BINARY_DIR}}/custom)
set(HI_PYTHON "{Path(sys.executable).as_posix()}")
set(ASCENDC_CMAKE_UTIL_DIR "{(REPO / "csrc/cmake/scripts/util").as_posix()}")
set(OP_BUILD_TOOL "{Path(sys.executable).as_posix()}" "{builder.as_posix()}")
file(MAKE_DIRECTORY ${{base_aclnn_binary_dir}})
foreach(target op_host_aclnn op_host_aclnnInner op_host_aclnnExc)
    add_library(${{target}} SHARED probe.cpp)
endforeach()
set(generate_aclnn_srcs ${{base_aclnn_binary_dir}}/aclnn_probe.cpp)
set(generate_aclnn_headers ${{base_aclnn_binary_dir}}/aclnn_probe.h)
{optional}
{rules}
{function}
add_custom_target(generate_ops_info ALL)
add_ops_info_target(COMPUTE_UNIT ascend910_93)
"""
                (root / "CMakeLists.txt").write_text(project, encoding="utf-8")
                build = root / "build"

                def run(*args):
                    result = subprocess.run(args, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

                run("cmake", "-G", "Ninja", "-S", str(root), "-B", str(build))
                run("cmake", "--build", str(build))
                output = build / "autogen/aic-ascend910_93-ops-info.json"
                initial = json.loads(output.read_text())
                self.assertEqual(
                    set(initial),
                    {"Probe_aclnn", "Probe_aclnnInner", "Probe_aclnnExc"} if optional_generators else {"Probe_aclnn"},
                )

                # An INI change alone must invalidate JSON conversion.
                ini = build / "autogen/aic-ascend910_93-ops-info.ini"
                text = ini.read_text()
                old_digest = initial["Probe_aclnn"]["opFile"]["value"]
                ini.write_text(text.replace(old_digest, "manual_ini_update"))
                run("cmake", "--build", str(build))
                self.assertEqual(json.loads(output.read_text())["Probe_aclnn"]["opFile"]["value"], "manual_ini_update")

                # An OpDef library change must rerun op_build and conversion.
                source.write_text('extern "C" int marker() { return 2; }\n', encoding="utf-8")
                run("cmake", "--build", str(build))
                updated = json.loads(output.read_text())
                for name, registration in updated.items():
                    library = build / ("libop_host_" + name.removeprefix("Probe_") + ".so")
                    digest = hashlib.sha256(library.read_bytes()).hexdigest()
                    self.assertNotEqual(digest, initial[name]["opFile"]["value"])
                    self.assertEqual(registration["opFile"]["value"], digest)


if __name__ == "__main__":
    unittest.main()
