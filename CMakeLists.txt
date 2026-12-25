# libclipcl: CLIP ViT-L/14, GeoCLIP and StreetCLIP image geolocation with
# OpenCL, and the clipcl command.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(clipcl VERSION 0.1.1 LANGUAGES C)

include(GNUInstallDirs)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(CURL REQUIRED)
find_package(OpenCL REQUIRED)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# GDAL is a command/test-side dependency only: the library stays
# decoder-free (TODO §5). Without it the clipcl command and the
# photo-based tests are not built.
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
  pkg_check_modules(GDAL QUIET gdal)
endif()

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS src/kernels.cl cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

add_library(clipcl SHARED
  src/api.c src/compat.c src/download.c src/geoclip.c src/ocl_backend.c
  src/ops.c src/preprocess.c src/pth_loader.c src/registry.c
  src/safetensors.c src/sha256.c src/streetclip.c src/text.c
  src/tokenizer.c src/vision.c src/wsrc.c
  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_include_directories(clipcl
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(clipcl PRIVATE _GNU_SOURCE CLIPCL_BUILDING)
target_compile_options(clipcl PRIVATE -O3 -Wall -Wextra
                       -Wno-unused-parameter -Wno-sign-compare)
target_link_libraries(clipcl PRIVATE CURL::libcurl OpenCL::OpenCL
                      Threads::Threads m)
set_target_properties(clipcl PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${SOVERSION}
  C_VISIBILITY_PRESET hidden)

# The command needs GDAL (it decodes photos; the library does not).
if(GDAL_FOUND)
  add_executable(clipcl-cli cli/clipcl.c)
  target_link_libraries(clipcl-cli PRIVATE clipcl ${GDAL_LIBRARIES})
  target_include_directories(clipcl-cli PRIVATE ${GDAL_INCLUDE_DIRS})
  target_compile_definitions(clipcl-cli PRIVATE _GNU_SOURCE)
  target_compile_options(clipcl-cli PRIVATE -Wall -Wextra
                         -Wno-unused-parameter -Wno-sign-compare)
  set_target_properties(clipcl-cli PROPERTIES OUTPUT_NAME clipcl)
endif()

configure_file(clipcl.pc.in clipcl.pc @ONLY)

install(TARGETS clipcl EXPORT clipclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
include(CMakePackageConfigHelpers)
set(CLIPCL_CMAKEDIR ${CMAKE_INSTALL_LIBDIR}/cmake/clipcl)
install(EXPORT clipclTargets NAMESPACE clipcl:: DESTINATION ${CLIPCL_CMAKEDIR})
configure_package_config_file(cmake/clipclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/clipclConfig.cmake
  INSTALL_DESTINATION ${CLIPCL_CMAKEDIR})
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/clipclConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/clipclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/clipclConfigVersion.cmake
        DESTINATION ${CLIPCL_CMAKEDIR})
install(FILES include/clipcl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/clipcl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(FILES doc/libclipcl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3)
if(GDAL_FOUND)
  install(TARGETS clipcl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES doc/clipcl.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1 OPTIONAL)
endif()

# P9: the performance harness - public API only (like the command), and
# not installed: it needs no GDAL, its photos are synthetic.
add_executable(clipcl-bench tools/bench.c)
target_link_libraries(clipcl-bench PRIVATE clipcl m)
target_compile_options(clipcl-bench PRIVATE -Wall -Wextra)

# Tests: each executable compiles the library sources it needs directly
# (the shared library hides its internals). Weights live in $HOME/models
# ($CLIPCL_MODELS_DIR overrides); tests skip with exit 77 when absent.
enable_testing()

function(clipcl_add_test name)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_BINARY_DIR})
  target_compile_definitions(${name} PRIVATE _GNU_SOURCE)
  target_compile_options(${name} PRIVATE -O2 -Wall -Wextra
                          -Wno-unused-parameter -Wno-sign-compare)
  target_link_libraries(${name} PRIVATE CURL::libcurl OpenCL::OpenCL
                        Threads::Threads m)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

clipcl_add_test(test_pth tests/test_pth.c src/compat.c src/pth_loader.c)
clipcl_add_test(test_safetensors tests/test_safetensors.c src/compat.c
                src/pth_loader.c src/safetensors.c)
clipcl_add_test(test_sha256 tests/test_sha256.c src/sha256.c)
clipcl_add_test(test_download tests/test_download.c src/sha256.c
                src/download.c)
clipcl_add_test(test_registry tests/test_registry.c src/registry.c
                src/sha256.c)
# P2: every kernel of kernels.cl against a double-precision host
# reference, on the auto-selected device, on a forced-CPU profile and
# with half-precision weights. Skips (exit 77) without a device.
clipcl_add_test(test_kernels tests/test_kernels.c src/compat.c
                src/ocl_backend.c src/ops.c src/pth_loader.c
                ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)

# P3: PIL-exact preprocessing against the golden/synthetic dumps. The
# golden photos are decoded with GDAL — a command/test-side dependency
# only (TODO §5 keeps the library decoder-free); without GDAL the test
# is not built, the synthetic references need nothing.
if(GDAL_FOUND)
  clipcl_add_test(test_preprocess tests/test_preprocess.c src/preprocess.c)
  target_include_directories(test_preprocess PRIVATE ${GDAL_INCLUDE_DIRS})
  target_link_libraries(test_preprocess PRIVATE ${GDAL_LIBRARIES})
  target_compile_definitions(test_preprocess PRIVATE
    CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
else()
  message(STATUS "GDAL not found: test_preprocess disabled")
endif()

# P4: the vision tower against the golden block dumps and embeddings,
# fp32 and fp16 weights. Skips (exit 77) without the weights.
clipcl_add_test(test_vision tests/test_vision.c src/vision.c src/compat.c
                src/ocl_backend.c src/ops.c src/pth_loader.c
                src/safetensors.c src/wsrc.c
                ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_compile_definitions(test_vision PRIVATE
  CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# P5: the BPE tokenizer against the golden and synthetic ids, and the
# text tower against the golden embeddings and the synthetic block
# dumps, fp32 and fp16 weights. Skips (exit 77) without the weights.
clipcl_add_test(test_text tests/test_text.c src/text.c src/tokenizer.c
                src/compat.c src/ocl_backend.c src/ops.c src/pth_loader.c
                src/safetensors.c src/wsrc.c
                ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_compile_definitions(test_text PRIVATE
  CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# P6: the GeoCLIP heads — location encoder, image MLP, gallery cache
# round-trip and the 100 000-point gallery + top-5 geolocation. Skips
# (exit 77) without the weights or the goldens.
clipcl_add_test(test_geoclip tests/test_geoclip.c src/geoclip.c src/compat.c
                src/ocl_backend.c src/ops.c src/pth_loader.c src/sha256.c
                ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_compile_definitions(test_geoclip PRIVATE
  CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# P7: StreetCLIP (optional, CC-BY-NC-4.0): the 336 vision tower, the
# text tower and the zero-shot rank against the goldens, fp32 and
# fp16 weights. The photos are decoded with GDAL (test-side only).
# Skips (exit 77) without the weights or the goldens.
if(GDAL_FOUND)
  clipcl_add_test(test_streetclip tests/test_streetclip.c src/streetclip.c
                  src/vision.c src/text.c src/tokenizer.c src/preprocess.c
                  src/wsrc.c src/safetensors.c src/compat.c
                  src/ocl_backend.c src/ops.c src/pth_loader.c
                  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
  target_include_directories(test_streetclip PRIVATE ${GDAL_INCLUDE_DIRS})
  target_link_libraries(test_streetclip PRIVATE ${GDAL_LIBRARIES})
  target_compile_definitions(test_streetclip PRIVATE
    CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
else()
  message(STATUS "GDAL not found: test_streetclip disabled")
endif()

# Concurrent calls on one model, and on two models of one context, against
# the same calls made alone; links libclipcl, synthetic photos (no GDAL).
# Skips (exit 77) without the weights or a device.
add_executable(test_threads tests/test_threads.c)
target_link_libraries(test_threads PRIVATE clipcl Threads::Threads m)
target_include_directories(test_threads PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_options(test_threads PRIVATE -O2 -Wall -Wextra
                       -Wno-unused-parameter -Wno-sign-compare)
add_test(NAME test_threads COMMAND test_threads)
set_tests_properties(test_threads PROPERTIES SKIP_RETURN_CODE 77)

# Injected OpenCL failures: the test defines the OpenCL calls it breaks,
# and the exported symbols take precedence over the ICD loader's. Skips
# (exit 77) without the weights or a device.
add_executable(test_failures tests/test_failures.c)
target_link_libraries(test_failures PRIVATE clipcl OpenCL::OpenCL
                      Threads::Threads ${CMAKE_DL_LIBS} m)
target_include_directories(test_failures PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_options(test_failures PRIVATE -O2 -Wall -Wextra
                       -Wno-unused-parameter -Wno-sign-compare)
set_target_properties(test_failures PROPERTIES ENABLE_EXPORTS ON)
add_test(NAME test_failures COMMAND test_failures)
set_tests_properties(test_failures PROPERTIES SKIP_RETURN_CODE 77)

# P8: the public API — the one test that links libclipcl as a library
# (the others compile the internals) and exercises the whole public
# surface of include/clipcl.h. Photos are decoded with GDAL (test-side
# only); without GDAL the test is not built.
if(GDAL_FOUND)
  add_executable(test_api tests/test_api.c)
  target_link_libraries(test_api PRIVATE clipcl ${GDAL_LIBRARIES} m)
  target_include_directories(test_api PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${GDAL_INCLUDE_DIRS})
  target_compile_options(test_api PRIVATE -O2 -Wall -Wextra
                          -Wno-unused-parameter -Wno-sign-compare)
  target_compile_definitions(test_api PRIVATE
    CLIPCL_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME test_api COMMAND test_api)
else()
  message(STATUS "GDAL not found: test_api disabled")
endif()
