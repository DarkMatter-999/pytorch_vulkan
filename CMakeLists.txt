cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(pytorch_vulkan LANGUAGES CXX)
include(CTest)

# Host-only lifecycle core: deliberately below Vulkan, Torch and shader tooling.
find_package(Threads REQUIRED)
add_library(vulkan_lifecycle STATIC src/vulkan_lifecycle.cpp)
target_compile_features(vulkan_lifecycle PUBLIC cxx_std_17)
target_include_directories(vulkan_lifecycle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(vulkan_lifecycle PUBLIC Threads::Threads)
set_target_properties(vulkan_lifecycle PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_executable(vulkan_lifecycle_test tests/cpp/vulkan_lifecycle_test.cpp)
target_link_libraries(vulkan_lifecycle_test PRIVATE vulkan_lifecycle)
add_executable(vulkan_pinned_core_test tests/cpp/vulkan_pinned_core_test.cpp)
target_link_libraries(vulkan_pinned_core_test PRIVATE vulkan_lifecycle)
add_executable(vulkan_lock_probe_test tests/cpp/vulkan_lock_probe_test.cpp)
target_compile_features(vulkan_lock_probe_test PRIVATE cxx_std_17)
target_link_libraries(vulkan_lock_probe_test PRIVATE Threads::Threads)

option(BUILD_PYTHON_LIFECYCLE_TEST "Build CPU-only CPython lifecycle harness" OFF)
if(BUILD_PYTHON_LIFECYCLE_TEST)
    find_package(Python3 3.12 COMPONENTS Interpreter Development.Embed REQUIRED)
    add_executable(vulkan_python_lifecycle_test
        tests/cpp/vulkan_python_lifecycle_test.cpp src/vulkan_python_lifecycle.cpp)
    target_link_libraries(vulkan_python_lifecycle_test PRIVATE vulkan_lifecycle Python3::Python)
    target_compile_definitions(vulkan_python_lifecycle_test PRIVATE
        PYTORCH_VULKAN_TEST_PYTHON="${Python3_EXECUTABLE}")
endif()

# The legacy OpenCL implementation is retained as reference material only.
# Vulkan and CPU integration will add active targets in later phases.
message(STATUS "GPU backend disabled; configuring CPU-only project shell")

option(BUILD_VULKAN_PROBE "Build the Vulkan device discovery probe" OFF)
option(BUILD_PYTHON_EXTENSION "Build the minimal Python Vulkan extension" OFF)
if(BUILD_PYTHON_LIFECYCLE_TEST AND NOT (BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION))
    message(FATAL_ERROR "BUILD_PYTHON_LIFECYCLE_TEST requires BUILD_VULKAN_PROBE or BUILD_PYTHON_EXTENSION for native Vulkan libraries")
endif()

if(BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION)
    find_package(Vulkan 1.1 REQUIRED)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(VULKAN_SHADER_TOOLCHAIN_PROFILE "$ENV{VULKAN_SHADER_TOOLCHAIN_PROFILE}"
        CACHE FILEPATH "Explicit complete shaderc 2026.3 profile; empty selects system compiler")
    set(VULKAN_SHADER_PYTHON ${Python3_EXECUTABLE})
    if(VULKAN_SHADER_TOOLCHAIN_PROFILE)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/shader_toolchain.py
                    inspect --profile ${VULKAN_SHADER_TOOLCHAIN_PROFILE}
                    --provenance ${CMAKE_BINARY_DIR}/shader-toolchain.json
            RESULT_VARIABLE shader_profile_result OUTPUT_QUIET ERROR_VARIABLE shader_profile_error)
        if(NOT shader_profile_result EQUAL 0)
            message(FATAL_ERROR "Shader compiler profile validation failed: ${shader_profile_error}")
        endif()
        file(SHA256 ${VULKAN_SHADER_TOOLCHAIN_PROFILE} shader_profile_hash)
        set(VULKAN_SHADER_PYTHON ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/shader_toolchain.py run
            --profile ${VULKAN_SHADER_TOOLCHAIN_PROFILE}
            --expected-profile-sha256 ${shader_profile_hash} -- ${Python3_EXECUTABLE})
    endif()
endif()

if(BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION)
  if(NOT TARGET vulkan_platform)
     add_library(vulkan_platform STATIC src/vulkan_platform.cpp src/vulkan_execution.cpp
                    src/vulkan_async_transfer.cpp
                    src/vulkan_synchronization.cpp
                    src/vulkan/descriptor_arena.cpp
                     src/vulkan/pipeline_cache.cpp
                    src/vulkan/shader_registry.cpp
                    src/vulkan_compute.cpp src/vulkan/shaders/generated/pointwise_spv.h
                   src/vulkan/shaders/generated/reduction_indexing_spv.h
                   src/vulkan/shaders/generated/reduction_indexing_spv.sha256
                   src/vulkan/shaders/generated/model_spv.h
                   src/vulkan/shaders/generated/model_spv.sha256
                   src/vulkan/shaders/generated/masked_select_spv.h
                   src/vulkan/shaders/generated/masked_select_spv.sha256
                     src/vulkan/shaders/generated/convolution_spv.h
                     src/vulkan/shaders/generated/convolution_spv.sha256
                     src/vulkan/shaders/generated/pooling_spv.h
                     src/vulkan/shaders/generated/pooling_spv.sha256
                     src/vulkan/shaders/generated/interpolation_spv.h
                     src/vulkan/shaders/generated/interpolation_spv.sha256
                     src/vulkan/shaders/generated/nll_loss_spv.h
                     src/vulkan/shaders/generated/nll_loss_spv.sha256
                     src/vulkan/shaders/generated/transformer_spv.h
                     src/vulkan/shaders/generated/transformer_spv.sha256
                    src/vulkan/shaders/generated/f32_to_double_spv.h
                    src/vulkan/shaders/generated/linear_relu_backward_spv.h
                    src/vulkan/shaders/generated/linear_relu_backward_spv.sha256
                     src/vulkan/shaders/generated/loss_spv.h
                     src/vulkan/shaders/generated/loss_spv.sha256
                     src/vulkan/shaders/generated/operator_spv.h
                     src/vulkan/shaders/generated/operator_spv.sha256
                     src/vulkan/shaders/generated/gemm_spv.h
                     src/vulkan/shaders/generated/gemm_spv.sha256
                     src/vulkan/shaders/generated/rnn_sequence_spv.h
                     src/vulkan/shaders/generated/rnn_sequence_spv.sha256
                     src/vulkan/shaders/generated/formatter_double_spv.h
                     src/vulkan/shaders/generated/formatter_double_spv.sha256
                   src/vulkan/shaders/glsl/pointwise.comp
                     src/vulkan/shaders/glsl/reduction.comp src/vulkan/shaders/glsl/reduction_backward.comp
                     src/vulkan/shaders/glsl/indexing.comp
                    src/vulkan/shaders/glsl/broadcast.comp
                    src/vulkan/shaders/glsl/masked_select.comp
                     src/vulkan/shaders/glsl/convolution.comp
                        src/vulkan/shaders/glsl/pooling.comp
                        src/vulkan/shaders/glsl/interpolation.comp
                        src/vulkan/shaders/glsl/nll_loss.comp
                         src/vulkan/shaders/glsl/loss.comp
                         src/vulkan/shaders/glsl/rnn_sequence.comp
                         src/vulkan/shaders/glsl/normalization.comp)
        add_custom_target(vulkan_linear_relu_backward_shader_integrity
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_linear_relu_backward_spv.py
                          DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_linear_relu_backward_spv.py
                                  ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_linear_relu_backward_spv.py
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/linear_relu_backward_spv.h
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/linear_relu_backward_spv.sha256
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/linear_relu_backward.comp)
         add_custom_target(vulkan_linear_relu_backward_shader_generate
           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_linear_relu_backward_spv.py
          DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_linear_relu_backward_spv.py
                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/linear_relu_backward.comp
          VERBATIM)
          add_custom_target(vulkan_rnn_sequence_shader_generate
           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rnn_sequence_spv.py
           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rnn_sequence_spv.py
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/rnn_sequence.comp
           VERBATIM)
         add_custom_target(vulkan_rnn_sequence_shader_integrity
                            COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_rnn_sequence_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rnn_sequence_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_rnn_sequence_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/rnn_sequence.comp
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/rnn_sequence_spv.h
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/rnn_sequence_spv.sha256)
          add_dependencies(vulkan_platform vulkan_rnn_sequence_shader_integrity)
          add_custom_target(vulkan_loss_shader_generate
            COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_loss_spv.py
           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_loss_spv.py
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/loss.comp
           VERBATIM)
         add_custom_target(vulkan_loss_shader_integrity
                            COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_loss_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/loss_spv.h
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/loss_spv.sha256
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/loss.comp)
           add_dependencies(vulkan_platform vulkan_loss_shader_integrity)
           if(VULKAN_SHADER_TOOLCHAIN_PROFILE)
             add_custom_target(vulkan_operator_shader_generate
              COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_operator_spv.py
                      --expected-header-sha256 7e2e6b7dfa15513d2cd3ff81af4ba66631e6474ebd853e93a53f124fc81552e0
                      --expected-manifest-sha256 d27e5cc24db8f272dd789c3c5d578e7cdec84f93016ec7fb39b3dd3c75cd4c74
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_operator_spv.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/normalization.comp
            VERBATIM)
           else()
             add_custom_target(vulkan_operator_shader_generate
                 COMMAND ${CMAKE_COMMAND} -E echo "Operator generation requires an explicitly selected complete shader profile"
                 COMMAND ${CMAKE_COMMAND} -E false)
           endif()
          add_custom_target(vulkan_gemm_shader_generate
              COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gemm_spv.py
           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gemm_spv.py
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/gemm.comp
           VERBATIM)
          add_custom_target(vulkan_gemm_shader_integrity
                            COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_gemm_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gemm_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_gemm_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/gemm.comp
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/gemm_spv.h
                            ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/gemm_spv.sha256)
           add_custom_target(vulkan_cat_gather_shader_generate
             COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cat_gather_spv.py
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cat_gather_spv.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/cat_gather.comp
            VERBATIM)
          add_custom_target(vulkan_cat_gather_shader_integrity
             COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_cat_gather_spv.py
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_cat_gather_spv.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cat_gather_spv.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/cat_gather.comp
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/cat_gather_spv.h
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/cat_gather_spv.sha256)
           add_dependencies(vulkan_platform vulkan_cat_gather_shader_integrity)
          add_dependencies(vulkan_platform vulkan_gemm_shader_integrity)
          if(BUILD_TESTING)
             add_test(NAME vulkan_gemm_shader_integrity
                       COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_gemm_spv.py)
             add_test(NAME vulkan_cat_gather_shader_integrity
                       COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_cat_gather_spv.py)
            add_test(NAME vulkan_rnn_sequence_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_rnn_sequence_spv.py)
          endif()
    target_compile_features(vulkan_platform PUBLIC cxx_std_17)
    set_target_properties(vulkan_platform PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(vulkan_platform PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(vulkan_platform PUBLIC Vulkan::Vulkan vulkan_lifecycle)
  endif()
endif()

if(BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION)

    if(NOT TARGET vulkan_buffer)
        add_library(vulkan_buffer STATIC src/vulkan_buffer.cpp)
        target_compile_features(vulkan_buffer PUBLIC cxx_std_17)
        set_target_properties(vulkan_buffer PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_include_directories(vulkan_buffer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(vulkan_buffer PUBLIC vulkan_platform)
    endif()

endif()

if(BUILD_VULKAN_PROBE)
    add_executable(vulkan_device_probe src/vulkan_device_probe.cpp)
    target_compile_features(vulkan_device_probe PRIVATE cxx_std_17)
    target_link_libraries(vulkan_device_probe PRIVATE vulkan_buffer)
    if(BUILD_TESTING)
        add_test(NAME vulkan_device_probe COMMAND vulkan_device_probe)
        set_tests_properties(vulkan_device_probe PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION)
    add_executable(vulkan_transfer_test tests/cpp/vulkan_transfer_test.cpp)
    target_compile_features(vulkan_transfer_test PRIVATE cxx_std_17)
    target_link_libraries(vulkan_transfer_test PRIVATE vulkan_buffer)
    if(BUILD_TESTING)
        add_test(NAME vulkan_transfer_test COMMAND vulkan_transfer_test)
        set_tests_properties(vulkan_transfer_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # Opt-in injected execution cases remain CPU-only at runtime, but need the
    # platform/buffer implementation. Preserve the default host-only core build.
    target_compile_definitions(vulkan_lifecycle_test PRIVATE
                               PYTORCH_VULKAN_LIFECYCLE_EXECUTION_TESTS=1)
    target_link_libraries(vulkan_lifecycle_test PRIVATE vulkan_platform vulkan_buffer)
    if(BUILD_PYTHON_LIFECYCLE_TEST)
        target_link_libraries(vulkan_python_lifecycle_test PRIVATE vulkan_platform vulkan_buffer)
    endif()
    add_executable(vulkan_execution_test tests/cpp/vulkan_execution_test.cpp)
    target_compile_features(vulkan_execution_test PRIVATE cxx_std_17)
    target_link_libraries(vulkan_execution_test PRIVATE vulkan_buffer vulkan_platform)
    if(BUILD_TESTING)
        add_test(NAME vulkan_execution_test COMMAND vulkan_execution_test)
        set_tests_properties(vulkan_execution_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(vulkan_pinned_allocator_test
                   tests/cpp/vulkan_pinned_allocator_test.cpp)
    target_sources(vulkan_pinned_allocator_test PRIVATE src/vulkan_pinned_memory.cpp)
    target_compile_features(vulkan_pinned_allocator_test PRIVATE cxx_std_17)
    target_compile_definitions(vulkan_pinned_allocator_test PRIVATE
                               PYTORCH_VULKAN_TESTING=1)
    target_include_directories(vulkan_pinned_allocator_test PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(vulkan_pinned_allocator_test PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_pinned_allocator_test COMMAND vulkan_pinned_allocator_test)
        set_tests_properties(vulkan_pinned_allocator_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

     add_executable(vulkan_shader_registry_test
                    tests/cpp/vulkan_shader_registry_test.cpp)
    target_compile_features(vulkan_shader_registry_test PRIVATE cxx_std_17)
    target_link_libraries(vulkan_shader_registry_test PRIVATE vulkan_platform vulkan_buffer)
    if(BUILD_TESTING)
        add_test(NAME vulkan_shader_registry_test COMMAND vulkan_shader_registry_test)
        set_tests_properties(vulkan_shader_registry_test PROPERTIES SKIP_RETURN_CODE 77)
     endif()

      add_executable(vulkan_pipeline_cache_test
                     tests/vulkan_pipeline_cache_test.cpp)
     target_compile_features(vulkan_pipeline_cache_test PRIVATE cxx_std_17)
     target_link_libraries(vulkan_pipeline_cache_test PRIVATE vulkan_platform vulkan_buffer)
     if(BUILD_TESTING)
         add_test(NAME vulkan_pipeline_cache_test COMMAND vulkan_pipeline_cache_test)
          set_tests_properties(vulkan_pipeline_cache_test PROPERTIES SKIP_RETURN_CODE 77)
      endif()

      add_executable(vulkan_descriptor_arena_test
                     tests/vulkan_descriptor_arena_test.cpp)
      target_compile_features(vulkan_descriptor_arena_test PRIVATE cxx_std_17)
      target_link_libraries(vulkan_descriptor_arena_test PRIVATE vulkan_platform vulkan_buffer)
      if(BUILD_TESTING)
          add_test(NAME vulkan_descriptor_arena_test COMMAND vulkan_descriptor_arena_test)
          set_tests_properties(vulkan_descriptor_arena_test PROPERTIES SKIP_RETURN_CODE 77)
      endif()
  endif()

if(BUILD_VULKAN_PROBE OR BUILD_PYTHON_EXTENSION)
    add_executable(vulkan_multi_output_backward_test
                   tests/cpp/vulkan_multi_output_backward_test.cpp)
    target_compile_features(vulkan_multi_output_backward_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_multi_output_backward_test PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(vulkan_multi_output_backward_test PRIVATE vulkan_buffer
                          vulkan_platform)
    if(BUILD_TESTING)
        add_test(NAME vulkan_multi_output_backward_test
                 COMMAND vulkan_multi_output_backward_test)
        set_tests_properties(vulkan_multi_output_backward_test PROPERTIES
                             SKIP_RETURN_CODE 77)
    endif()
endif()

if(BUILD_PYTHON_EXTENSION)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    find_package(Torch REQUIRED)

    if(TORCH_CXX_FLAGS)
        separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        # Native context headers cross these targets; propagate Torch's ABI to
        # every consumer without adding a Torch link dependency to host tests.
        target_compile_options(vulkan_lifecycle PUBLIC ${TORCH_CXX_FLAGS_LIST})
        target_compile_options(vulkan_platform PRIVATE ${TORCH_CXX_FLAGS_LIST})
        target_compile_options(vulkan_buffer PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()

    add_library(vulkan_device_guard STATIC src/vulkan_device_guard.cpp)
    target_compile_features(vulkan_device_guard PUBLIC cxx_std_17)
    set_target_properties(vulkan_device_guard PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(vulkan_device_guard PUBLIC
                               ${CMAKE_CURRENT_SOURCE_DIR}/src ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(vulkan_device_guard PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_device_guard PUBLIC vulkan_platform ${TORCH_LIBRARIES})

    add_library(vulkan_allocator STATIC src/vulkan_allocator.cpp src/vulkan_pinned_allocator.cpp
                src/vulkan_layout.cpp
                src/vulkan_transfer.cpp src/vulkan/operators/capability.cpp)
    target_compile_features(vulkan_allocator PUBLIC cxx_std_17)
    set_target_properties(vulkan_allocator PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(vulkan_allocator PUBLIC
                               ${CMAKE_CURRENT_SOURCE_DIR}/src ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(vulkan_allocator PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_allocator PUBLIC vulkan_buffer vulkan_device_guard
                          vulkan_platform
                          ${TORCH_LIBRARIES})

    add_executable(vulkan_cat_test tests/cpp/vulkan_cat_test.cpp
                   src/vulkan/operators/cat.cpp)
    target_compile_features(vulkan_cat_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_cat_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                               ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_cat_test PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_cat_test PRIVATE vulkan_device_guard vulkan_allocator
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_cat_test COMMAND vulkan_cat_test)
    endif()

    pybind11_add_module(
        pytorch_vulkan_python MODULE src/python_module.cpp src/vulkan_python_lifecycle.cpp src/vulkan_pinned_memory.cpp
        src/vulkan/operators/autograd.cpp
        src/vulkan/operators/add.cpp
        src/vulkan/operators/sub.cpp src/vulkan/operators/mul.cpp
        src/vulkan/operators/scalar_division.cpp
         src/vulkan/operators/autograd.h src/vulkan/operators/binary.h
          src/vulkan/operators/loss.cpp src/vulkan/operators/loss.h
         src/vulkan/operators/out.cpp src/vulkan/operators/optimizer.cpp
          src/vulkan/operators/out.h src/vulkan/operators/capability.h
          src/vulkan/operators/integer.cpp
          src/vulkan/operators/select.cpp
          src/vulkan/operators/elementwise.cpp
          src/vulkan/operators/random.cpp
          src/vulkan/operators/composite.cpp
          src/vulkan/operators/unary.cpp
         src/vulkan/operators/unary.h src/vulkan/operators/view.cpp
          src/vulkan/operators/view.h src/vulkan/operators/reduction.cpp
          src/vulkan/operators/reduction.h src/vulkan/operators/indexing.cpp
           src/vulkan/operators/indexing.h src/vulkan/operators/linear.cpp
           src/vulkan/operators/linear.h src/vulkan/operators/convolution.cpp
           src/vulkan/operators/convolution.h src/vulkan/operators/pooling.cpp
              src/vulkan/operators/pooling.h src/vulkan/operators/comparison.cpp
              src/vulkan/operators/reduction_support.cpp src/vulkan/operators/reduction_support.h
              src/vulkan/operators/scan.cpp src/vulkan/operators/scan.h
              src/vulkan/operators/autocast.cpp src/vulkan/operators/amp.cpp
              src/vulkan/operators/interpolation.cpp src/vulkan/operators/interpolation.h
              src/vulkan/operators/nll_loss.cpp src/vulkan/operators/nll_loss.h
              src/vulkan/operators/transformer.cpp src/vulkan/operators/transformer.h
               src/vulkan/operators/comparison.h src/vulkan/operators/optimizer.h
                src/vulkan/operators/normalization.cpp src/vulkan/operators/normalization.h
                src/vulkan/operators/f32_to_double.cpp
        src/vulkan/operators/formatter_double.cpp src/vulkan/operators/formatter_double.h
        src/vulkan/operators/cat.cpp src/vulkan/operators/cat.h)
          target_sources(pytorch_vulkan_python PRIVATE src/vulkan/operators/rnn.cpp
                         src/vulkan/operators/rnn.h)
    target_compile_features(pytorch_vulkan_python PRIVATE cxx_std_17)
    target_include_directories(pytorch_vulkan_python PRIVATE ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(pytorch_vulkan_python PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(pytorch_vulkan_python PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform)
    target_link_libraries(pytorch_vulkan_python PRIVATE ${TORCH_LIBRARIES})
    if(PYTORCH_VULKAN_TORCH_COMPILE_PROBE)
        target_sources(
            pytorch_vulkan_python
            PRIVATE "${PYTORCH_VULKAN_TORCH_COMPILE_PROBE}")
    endif()
    set_target_properties(pytorch_vulkan_python PROPERTIES OUTPUT_NAME "_C")
    set_target_properties(
        pytorch_vulkan_python
        PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/pytorch_vulkan")
    # Symlink, do not copy. These are plain Python sources, and a configure-time
    # copy silently goes stale as soon as the source is edited without a
    # re-configure -- so an edit-test loop runs against code that is not the code
    # in the tree, and the mismatch is invisible. A real bug in compiler.py was
    # chased for two rounds before this was found. A symlink always tracks the
    # source. COPY_ON_ERROR degrades to a copy on platforms without symlink
    # support, which is at worst the previous behaviour and at best never stale.
    # NOTE: cmake_create_symlink was removed in CMake 4.x; file(CREATE_LINK)
    # is the supported spelling.
    file(CREATE_LINK 
        "${CMAKE_CURRENT_SOURCE_DIR}/python/pytorch_vulkan/__init__.py"
        "${CMAKE_BINARY_DIR}/pytorch_vulkan/__init__.py"
        SYMBOLIC COPY_ON_ERROR)
    add_custom_target(vulkan_reduction_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_reduction_indexing_spv.py
                      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_reduction_indexing_spv.py
                              ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_reduction_indexing_spv.py
                              ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/reduction_indexing_spv.h
                              ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/reduction_indexing_spv.sha256
                              ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/reduction.comp
                              ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/indexing.comp
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/broadcast.comp)
      add_custom_target(vulkan_model_shader_integrity
                        COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_model_spv.py
                       DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_model_spv.py
                               ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_model_spv.py
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/model_spv.h
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/model_spv.sha256
                                ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/model.comp)
        add_custom_target(vulkan_masked_select_shader_integrity
                          COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_masked_select_spv.py
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_masked_select_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/masked_select_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/masked_select_spv.sha256
                                ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/masked_select.comp)
       add_custom_target(vulkan_convolution_shader_integrity
                          COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_convolution_spv.py
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_convolution_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_convolution_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/convolution_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/convolution_spv.sha256
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/convolution.comp)
        # Generation is an explicit opt-in, never a side effect of integrity.
        add_custom_target(vulkan_pooling_shader_generate
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_pooling_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_pooling_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/pooling.comp)
        add_custom_target(vulkan_pooling_shader_integrity
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pooling_spv.py
                          DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pooling_spv.py
                                  ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_pooling_spv.py
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/pooling_spv.h
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/pooling_spv.sha256
                     ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/pooling.comp)
        add_custom_target(vulkan_interpolation_shader_generate
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_interpolation_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_interpolation_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_interpolation_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/interpolation.comp)
        add_custom_target(vulkan_nll_loss_shader_generate
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_nll_loss_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_nll_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_nll_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/nll_loss.comp)
        add_custom_target(vulkan_nll_loss_shader_integrity
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_nll_loss_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_nll_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_nll_loss_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/nll_loss_spv.h
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/nll_loss_spv.sha256
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/nll_loss.comp)
        add_custom_target(vulkan_interpolation_shader_integrity
                           COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_interpolation_spv.py
                           DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_interpolation_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_interpolation_spv.py
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/interpolation_spv.h
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/interpolation_spv.sha256
                                   ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/interpolation.comp)
       add_custom_target(vulkan_formatter_double_shader_integrity
                          COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_formatter_double_spv.py
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_formatter_double_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_formatter_double_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/formatter_double_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/formatter_double_spv.sha256
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/formatter_double.comp)
       add_custom_target(vulkan_pointwise_shader_integrity
                          COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pointwise_spv.py
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pointwise_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/pointwise_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/pointwise_spv.sha256
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/pointwise.comp)
       add_custom_target(vulkan_operator_shader_integrity
                          COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_operator_spv.py
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_operator_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_operator_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/normalization.comp
                                              ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/operator_spv.h
                                  ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/operator_spv.sha256)
       add_custom_target(vulkan_elementwise_shader_integrity
                         COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_elementwise_spv.py --check
                         DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_elementwise_spv.py
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/elementwise.comp
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/select.comp
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/glsl/integer.comp
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/elementwise_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/select_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/integer_spv.h
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/elementwise_spv.sha256
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/select_spv.sha256
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/generated/integer_spv.sha256)
      add_dependencies(vulkan_platform vulkan_elementwise_shader_integrity)
      # An ordinary extension build verifies existing qualified artifacts;
       # generation is never an implicit repair for source/compiler drift.
       add_dependencies(vulkan_platform
           vulkan_linear_relu_backward_shader_integrity
           vulkan_reduction_shader_integrity vulkan_model_shader_integrity
           vulkan_masked_select_shader_integrity vulkan_convolution_shader_integrity
           vulkan_pooling_shader_integrity vulkan_formatter_double_shader_integrity
           vulkan_pointwise_shader_integrity vulkan_operator_shader_integrity
           vulkan_interpolation_shader_integrity vulkan_nll_loss_shader_integrity)
       if(BUILD_TESTING)
          add_test(NAME vulkan_reduction_shader_integrity
                    COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_reduction_indexing_spv.py)
          add_test(NAME vulkan_model_shader_integrity
                    COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_model_spv.py)
            add_test(NAME vulkan_masked_select_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_masked_select_spv.py)
            add_test(NAME vulkan_convolution_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_convolution_spv.py)
           add_test(NAME vulkan_pooling_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pooling_spv.py)
           add_test(NAME vulkan_interpolation_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_interpolation_spv.py)
           add_test(NAME vulkan_transformer_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_transformer_spv.py)
           add_test(NAME vulkan_nll_loss_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_nll_loss_spv.py)
           add_test(NAME vulkan_formatter_double_shader_integrity
                      COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_formatter_double_spv.py)
             add_test(NAME vulkan_pointwise_shader_integrity
                       COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_pointwise_spv.py)
             add_test(NAME vulkan_elementwise_shader_integrity
                   COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_elementwise_spv.py --check)
         add_test(NAME vulkan_operator_shader_integrity
                       COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_operator_spv.py)
             add_test(NAME vulkan_linear_relu_backward_shader_integrity
                       COMMAND ${VULKAN_SHADER_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_linear_relu_backward_spv.py)
        endif()
    # Symlinked for the same reason as __init__.py above: a configure-time copy
    # goes stale on any source edit that is not followed by a re-configure.
    file(CREATE_LINK 
        "${CMAKE_CURRENT_SOURCE_DIR}/python/pytorch_vulkan/serialization.py"
        "${CMAKE_BINARY_DIR}/pytorch_vulkan/serialization.py"
        SYMBOLIC COPY_ON_ERROR)
    file(CREATE_LINK 
        "${CMAKE_CURRENT_SOURCE_DIR}/python/pytorch_vulkan/compiler.py"
        "${CMAKE_BINARY_DIR}/pytorch_vulkan/compiler.py"
        SYMBOLIC COPY_ON_ERROR)
    file(CREATE_LINK 
        "${CMAKE_CURRENT_SOURCE_DIR}/python/pytorch_vulkan/compiler_metadata.py"
        "${CMAKE_BINARY_DIR}/pytorch_vulkan/compiler_metadata.py"
        SYMBOLIC COPY_ON_ERROR)

      if(BUILD_TESTING)
           add_test(NAME vulkan_manifest_validation
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_vulkan_capabilities.py)
           set_tests_properties(vulkan_manifest_validation PROPERTIES
                                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                                   ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/tests/python")
           add_test(NAME vulkan_bootstrap_provenance_validation
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_vulkan_bootstrap_provenance.py)
           set_tests_properties(vulkan_bootstrap_provenance_validation PROPERTIES
                                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
           add_test(NAME vulkan_workload_coverage_validation
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/tools/vulkan_workload_coverage.py
                            validate
                            ${CMAKE_CURRENT_SOURCE_DIR}/docs/vulkan_workload_coverage.json)
           set_tests_properties(vulkan_workload_coverage_validation PROPERTIES
                                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                                 ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/tests/python")
           add_test(NAME vulkan_supported_workload_validation
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/vulkan_wrapper_pytest.py -q -rs
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vulkan_conformance.py)
          set_tests_properties(vulkan_supported_workload_validation PROPERTIES
                                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                                 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:${CMAKE_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/tests/python;VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation")
           add_test(NAME vulkan_runtime_foundation_validation
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/vulkan_wrapper_pytest.py -q
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_vulkan_reliability.py::test_mixed_workload_validation_layer_gate)
           set_tests_properties(vulkan_runtime_foundation_validation PROPERTIES
                                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                                 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:${CMAKE_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/tests/python;VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
                                SKIP_RETURN_CODE 77)
          add_test(NAME vulkan_python_suite
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/vulkan_wrapper_pytest.py -q -rs
                          ${CMAKE_CURRENT_SOURCE_DIR}/tests/python)
         set_tests_properties(vulkan_python_suite PROPERTIES
                              WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                               ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}:${CMAKE_BINARY_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/tests/python")
     endif()

    add_executable(vulkan_allocator_test tests/cpp/vulkan_allocator_test.cpp)
    target_compile_features(vulkan_allocator_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_allocator_test PRIVATE ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_allocator_test PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_allocator_test PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_allocator_test COMMAND vulkan_allocator_test)
        set_tests_properties(vulkan_allocator_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(vulkan_copy_route_test tests/cpp/vulkan_copy_route_test.cpp)
    target_compile_features(vulkan_copy_route_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_copy_route_test PRIVATE ${TORCH_INCLUDE_DIRS}
                               ${CMAKE_CURRENT_SOURCE_DIR}/src)
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_copy_route_test PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_copy_route_test PRIVATE ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_copy_route_test COMMAND vulkan_copy_route_test)
    endif()

    add_executable(vulkan_transfer_tensor_test tests/cpp/vulkan_transfer_tensor_test.cpp
                    src/vulkan/operators/add.cpp src/vulkan/operators/sub.cpp
                    src/vulkan/operators/mul.cpp src/vulkan/operators/out.cpp
                    src/vulkan/operators/unary.cpp src/vulkan/operators/autograd.cpp
                     src/vulkan/operators/view.cpp src/vulkan/operators/reduction.cpp
                      src/vulkan/operators/indexing.cpp src/vulkan/operators/comparison.cpp
                      src/vulkan/operators/reduction_support.cpp
                      src/vulkan/operators/scan.cpp
                       src/vulkan/operators/linear.cpp src/vulkan/operators/convolution.cpp
                        src/vulkan/operators/f32_to_double.cpp
                        src/vulkan/operators/formatter_double.cpp
                        src/vulkan/operators/rnn.cpp
                        src/vulkan/operators/pooling.cpp
                        src/vulkan/operators/integer.cpp
                        src/vulkan/operators/select.cpp
                        src/vulkan/operators/elementwise.cpp
                        src/vulkan/operators/random.cpp
                        src/vulkan/operators/composite.cpp)
    target_compile_features(vulkan_transfer_tensor_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_transfer_tensor_test PRIVATE ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_transfer_tensor_test PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_transfer_tensor_test PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_transfer_tensor_test COMMAND vulkan_transfer_tensor_test)
        set_tests_properties(vulkan_transfer_tensor_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(vulkan_dtype_test tests/cpp/vulkan_dtype_test.cpp)
    target_compile_features(vulkan_dtype_test PRIVATE cxx_std_17)
    target_include_directories(vulkan_dtype_test PRIVATE ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_dtype_test PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_dtype_test PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_dtype_test COMMAND vulkan_dtype_test)
        set_tests_properties(vulkan_dtype_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(vulkan_serialization_probe tests/cpp/vulkan_serialization_probe.cpp)
    target_compile_features(vulkan_serialization_probe PRIVATE cxx_std_17)
    target_include_directories(vulkan_serialization_probe PRIVATE ${TORCH_INCLUDE_DIRS})
    if(TORCH_CXX_FLAGS)
        target_compile_options(vulkan_serialization_probe PRIVATE ${TORCH_CXX_FLAGS_LIST})
    endif()
    target_link_libraries(vulkan_serialization_probe PRIVATE vulkan_device_guard
                          vulkan_allocator vulkan_buffer vulkan_platform
                          ${TORCH_LIBRARIES})
    if(BUILD_TESTING)
        add_test(NAME vulkan_serialization_probe COMMAND vulkan_serialization_probe)
        set_tests_properties(vulkan_serialization_probe PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
