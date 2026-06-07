# Macro to create a library with conditional CUDA/CPU implementation
# 
# Usage:
#   add_cuda_cpu_library(
#       TARGET <target_name>
#       CUDA_SOURCES <cuda_source_files...>
#       CPU_SOURCES <cpu_source_files...>
#       PUBLIC_HEADERS <header_files...>
#       INCLUDE_DIRS <include_directories...>
#       [LINK_LIBRARIES <libraries...>]
#       [LIBRARY_TYPE STATIC|SHARED]
#   )
#
# Creates a library that compiles CUDA sources when WITH_CUDA=ON,
# otherwise compiles CPU sources. Automatically handles CUDA runtime linking.

macro(add_cuda_cpu_library)
    set(options "")
    set(oneValueArgs TARGET LIBRARY_TYPE)
    set(multiValueArgs CUDA_SOURCES CPU_SOURCES PUBLIC_HEADERS INCLUDE_DIRS LINK_LIBRARIES)
    
    cmake_parse_arguments(LIB "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    
    # Validate required arguments
    if(NOT DEFINED LIB_TARGET)
        message(FATAL_ERROR "add_cuda_cpu_library: TARGET is required")
    endif()
    if(NOT DEFINED LIB_CUDA_SOURCES)
        message(FATAL_ERROR "add_cuda_cpu_library: CUDA_SOURCES is required")
    endif()
    if(NOT DEFINED LIB_CPU_SOURCES)
        message(FATAL_ERROR "add_cuda_cpu_library: CPU_SOURCES is required")
    endif()
    if(NOT DEFINED LIB_PUBLIC_HEADERS)
        message(FATAL_ERROR "add_cuda_cpu_library: PUBLIC_HEADERS is required")
    endif()
    if(NOT DEFINED LIB_INCLUDE_DIRS)
        message(FATAL_ERROR "add_cuda_cpu_library: INCLUDE_DIRS is required")
    endif()
    
    # Set default library type if not specified
    if(NOT DEFINED LIB_LIBRARY_TYPE)
        set(LIB_LIBRARY_TYPE STATIC)
    endif()
    
    # Create the library
    add_library(${LIB_TARGET} ${LIB_LIBRARY_TYPE})
    
    # Conditionally select implementation based on CUDA support
    if(WITH_CUDA)
        set(IMPL_SOURCES ${LIB_CUDA_SOURCES})
        set(CUDA_DEPS CUDA::cudart)
        
        # Set CUDA-specific properties
        set_target_properties(${LIB_TARGET} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
        )
    else()
        set(IMPL_SOURCES ${LIB_CPU_SOURCES})
        set(CUDA_DEPS "")
    endif()
    
    # Add sources
    target_sources(
        ${LIB_TARGET}
        PRIVATE
            ${IMPL_SOURCES}
        PUBLIC
            ${LIB_PUBLIC_HEADERS}
    )
    
    # Add include directories
    target_include_directories(
        ${LIB_TARGET}
        PUBLIC
            ${LIB_INCLUDE_DIRS}
    )
    
    # Link libraries (CUDA runtime + user-specified libraries)
    if(LIB_LINK_LIBRARIES)
        target_link_libraries(
            ${LIB_TARGET}
            PRIVATE
                ${CUDA_DEPS}
                ${LIB_LINK_LIBRARIES}
        )
    else()
        target_link_libraries(
            ${LIB_TARGET}
            PRIVATE
                ${CUDA_DEPS}
        )
    endif()
    
endmacro()
