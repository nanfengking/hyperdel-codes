cmake_minimum_required(VERSION 3.16)
project(HyperDel VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

set(HYPERDEL_WARN_FLAGS -Wall -Wextra)
if(NOT MSVC)
    list(APPEND HYPERDEL_WARN_FLAGS -O3 -march=native)
endif()

add_executable(solver_s3 src/solver_s3.cpp)
target_compile_options(solver_s3 PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(solver_s3 PRIVATE OpenMP::OpenMP_CXX)

add_executable(solver_s3_n20 src/solver_s3.cpp)
target_compile_definitions(solver_s3_n20 PRIVATE HYPERDEL_SUB32)
target_compile_options(solver_s3_n20 PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(solver_s3_n20 PRIVATE OpenMP::OpenMP_CXX)

add_executable(solver_dna_d2 src/solver_dna_d2.cpp)
target_compile_options(solver_dna_d2 PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(solver_dna_d2 PRIVATE OpenMP::OpenMP_CXX)

add_executable(solver_s2_hyper src/solver_s2_hyper.cpp)
target_compile_options(solver_s2_hyper PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(solver_s2_hyper PRIVATE OpenMP::OpenMP_CXX)

add_executable(certify_ub src/certify_ub.cpp)
target_compile_options(certify_ub PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(certify_ub PRIVATE OpenMP::OpenMP_CXX)

add_executable(verify_dual_cert src/verify_dual_cert.cpp)
target_compile_options(verify_dual_cert PRIVATE ${HYPERDEL_WARN_FLAGS})
target_link_libraries(verify_dual_cert PRIVATE OpenMP::OpenMP_CXX)

set_target_properties(
    solver_s3
    solver_s3_n20
    solver_dna_d2
    solver_s2_hyper
    certify_ub
    verify_dual_cert
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
