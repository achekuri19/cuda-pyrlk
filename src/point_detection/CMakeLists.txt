# Using the add_cuda_cpu_library macro
add_cuda_cpu_library(
    TARGET point_detection
    CUDA_SOURCES src/example.cu
    CPU_SOURCES src/example.cpp
    PUBLIC_HEADERS include/point_detection/example.hpp
    INCLUDE_DIRS include
    LIBRARY_TYPE STATIC
)


add_executable(hello src/hello_main.cpp)

target_link_libraries(hello PRIVATE point_detection)