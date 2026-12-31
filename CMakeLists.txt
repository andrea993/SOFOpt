cmake_minimum_required(VERSION 3.21)

project(SOFOpt VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_package(Eigen3 REQUIRED)
find_package(LAPACK REQUIRED)
find_package(NLopt REQUIRED)

# Code shared by the library, the executable, and the tests.
add_library(SOFOpt_Objects OBJECT
    src/ControlAlgebra.cpp
    src/OptimizationAlgorithm.cpp
    src/ProjectedGradient.cpp
    src/SOFOpt_Core.cpp
    src/SOFOpt_ExecProtocol.cpp
    src/SOFOpt_LibItf.cpp
    src/SOFOpt_SQP.cpp
    src/SpectralMeasure.cpp
    src/StructuredSqp.cpp
)
set_target_properties(SOFOpt_Objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(SOFOpt_Objects PUBLIC src)
target_link_libraries(SOFOpt_Objects PUBLIC Eigen3::Eigen ${LAPACK_LIBRARIES} NLopt::nlopt)

add_library(SOFOpt_Lib SHARED $<TARGET_OBJECTS:SOFOpt_Objects>)
target_link_libraries(SOFOpt_Lib PRIVATE SOFOpt_Objects)

add_executable(SOFOpt_Exec src/main.cpp $<TARGET_OBJECTS:SOFOpt_Objects>)
target_link_libraries(SOFOpt_Exec PRIVATE SOFOpt_Objects)
set_target_properties(SOFOpt_Exec PROPERTIES OUTPUT_NAME solver_exec)

# Tests

include(CTest)
if(BUILD_TESTING)
    foreach(test interface spectral_measure algorithm)
        add_executable(${test}_test tests/${test}_test.cpp $<TARGET_OBJECTS:SOFOpt_Objects>)
        target_link_libraries(${test}_test PRIVATE SOFOpt_Objects)
        add_test(NAME ${test} COMMAND ${test}_test)
    endforeach()
endif()

# Installation and ZIP package

install(TARGETS SOFOpt_Exec SOFOpt_Lib
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION bin
    ARCHIVE DESTINATION lib
)
install(FILES src/SOFOpt_LibItf.h DESTINATION include)
install(FILES LICENSE.md DESTINATION .)
if(WIN32)
    if(MSVC)
        set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION bin)
        include(InstallRequiredSystemLibraries)
    endif()
    install(FILES
        $<TARGET_RUNTIME_DLLS:SOFOpt_Exec>
        $<TARGET_RUNTIME_DLLS:SOFOpt_Lib>
        DESTINATION bin
        OPTIONAL
    )
    if(VCPKG_TARGET_TRIPLET)
        foreach(package eigen3 lapack-reference nlopt openblas vcpkg-gfortran)
            install(FILES "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/${package}/copyright"
                DESTINATION licenses RENAME ${package}.txt)
        endforeach()
    endif()
endif()

set(CPACK_GENERATOR "ZIP")
set(CPACK_PACKAGE_NAME "SOFOpt")
set(CPACK_PACKAGE_VENDOR "SOFOpt")
set(CPACK_PACKAGE_FILE_NAME "SOFOpt-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
include(CPack)
