# WHIRL kernels: device sources, host-side kernel registry and the
# kernel test runner. Included from CMakeLists.txt right after
# WHIRL_KERNEL_SOURCES is initialized (before the per-arch code objects are
# built), so the list below feeds the code-object dependencies.
# SPDX-License-Identifier: Apache-2.0
#
# Two kernel sets: gfx1201 (RDNA 4, kernels/*.hip) and gfx1151 (RDNA 3.5,
# kernels/gfx1151/*.hip), one code object each (WHIRL_GPU_ARCHS, default both;
# -DWHIRL_GPU_ARCHS=gfx1201 or =gfx1151 builds one). Each code object depends
# only on its own sources (WHIRL_KERNEL_SOURCES_<arch>), so editing one set
# never recompiles the other.

file(GLOB WHIRL_KERNEL_FAMILY_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/kernels/*.hip
  ${CMAKE_SOURCE_DIR}/kernels/*.h)
file(GLOB WHIRL_KERNEL_GFX1151_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/gfx1151/*.hip)
# arch025 N5 / N13: code shared by both sets (kernels/shared/*.h, tools/kernels/kshare.py), the one device definition of
# the kernel argument structs (kernels/kernel_args.h) and the one layout table both sides assert (kernels_abi_layout.h)
file(GLOB WHIRL_KERNEL_SHARED_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/shared/*.h)
list(APPEND WHIRL_KERNEL_SHARED_SOURCES ${CMAKE_SOURCE_DIR}/kernels/kernel_args.h ${CMAKE_SOURCE_DIR}/include/whirl/kernels_abi_layout.h)
set(WHIRL_KERNEL_SOURCES_gfx1201 ${WHIRL_KERNEL_SOURCES} ${WHIRL_KERNEL_FAMILY_SOURCES} ${WHIRL_KERNEL_SHARED_SOURCES})
set(WHIRL_KERNEL_SOURCES_gfx1151 ${WHIRL_KERNEL_SOURCES} ${CMAKE_SOURCE_DIR}/kernels/iq_tables.h ${CMAKE_SOURCE_DIR}/kernels/moep_map.h ${CMAKE_SOURCE_DIR}/kernels/moe_f.hip
    ${CMAKE_SOURCE_DIR}/kernels/spec_sample.hip ${CMAKE_SOURCE_DIR}/kernels/dflash.hip ${CMAKE_SOURCE_DIR}/kernels/whirl_kernels.hip
    ${CMAKE_SOURCE_DIR}/kernels/spec_accept.hip ${CMAKE_SOURCE_DIR}/kernels/spec_accept.h ${CMAKE_SOURCE_DIR}/kernels/e1_inputs.hip
    ${CMAKE_SOURCE_DIR}/kernels/spec_accept_relax.h  # v0252-qwen4-pleg: ple_gatep.h moved to kernels/shared (glob) by v0252-qwen4-r97pleg
    ${WHIRL_KERNEL_GFX1151_SOURCES} ${WHIRL_KERNEL_SHARED_SOURCES})
list(APPEND WHIRL_KERNEL_SOURCES ${WHIRL_KERNEL_FAMILY_SOURCES} ${WHIRL_KERNEL_GFX1151_SOURCES} ${WHIRL_KERNEL_SHARED_SOURCES})

if(WHIRL_WITH_HIP)
  # Host-side kernel registry (loads every kernel by name from the embedded
  # code object). Links against whirl / whirl_hip, which are defined later in
  # CMakeLists.txt; CMake resolves target names at generate time.
  add_library(whirl_kernels_host STATIC
    ${CMAKE_SOURCE_DIR}/src/kernels_host/kernels_abi.cpp)
  target_include_directories(whirl_kernels_host PUBLIC ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(whirl_kernels_host PUBLIC whirl)

  # whirl-kernel-test: GPU kernels vs C++ CPU references.
  file(GLOB WHIRL_KERNEL_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/kernels/*.cpp)
  add_executable(whirl-kernel-test ${WHIRL_KERNEL_TEST_SOURCES})
  target_include_directories(whirl-kernel-test PRIVATE ${CMAKE_SOURCE_DIR}/kernels)  # iq_tables.h (host copy of the grid)
  # whirl_ops: the attn_dq4 dynamic-split rows call the production split rule ops::dq4Splits (v0252-n2; no HIP in it)
  target_link_libraries(whirl-kernel-test PRIVATE whirl_kernels_host whirl whirl_ops)
  target_compile_definitions(whirl-kernel-test PRIVATE WHIRL_KT_VERSION="${PROJECT_VERSION}")  # --bench rows: tool_ver
endif()
