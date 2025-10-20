cmake_minimum_required(VERSION 3.18)
project(vllm_llite LANGUAGES CXX CUDA)

find_package(Torch REQUIRED)
find_package(PythonLibs REQUIRED)

add_library(_C SHARED
    csrc/attention/paged_attention_v1.cu
    csrc/attention/paged_attention_v2.cu
    csrc/torch_bindings.cpp
)

target_include_directories(_C PRIVATE ${TORCH_INCLUDE_DIRS} ${Python_INCLUDE_DIRS})
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES})

if(MSVC)
    target_compile_options(_C PRIVATE /W4 /WX)
else()
    target_compile_options(_C PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_compile_features(_C PRIVATE cxx_std_17)

set_property(TARGET _C PROPERTY CXX_STANDARD 17)
set_property(TARGET _C PROPERTY CUDA_STANDARD 17)

# Python extension properties
set_target_properties(_C PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_C"
    SUFFIX ".so"
)
