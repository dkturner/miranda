cmake_minimum_required(VERSION 3.24)
project(miranda VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

include(cmake/Externals.cmake)
find_package(Threads REQUIRED)
miranda_native_externals()

set(migration "${CMAKE_CURRENT_SOURCE_DIR}/migrations/001_initial.sql")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${migration}")
file(READ "${migration}" INITIAL_SCHEMA)
set(notebook_migration "${CMAKE_CURRENT_SOURCE_DIR}/migrations/002_notebook.sql")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${notebook_migration}")
file(READ "${notebook_migration}" NOTEBOOK_SCHEMA)
set(migration "${CMAKE_CURRENT_SOURCE_DIR}/migrations/003_tasks.sql")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${migration}")
file(READ "${migration}" TASK_SCHEMA)
configure_file(cmake/schema.hpp.in generated/schema.hpp @ONLY)

add_library(miranda_core SHARED src/store.cpp src/executive.cpp src/replay.cpp src/service.cpp src/notebook.cpp src/web.cpp src/inference.cpp)
set_target_properties(miranda_core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(miranda_core PRIVATE Threads::Threads CURL::libcurl PNG::PNG LibXml2::LibXml2)
if(WIN32)
    target_link_libraries(miranda_core PRIVATE ws2_32)
endif()
target_compile_features(miranda_core PUBLIC cxx_std_20)
target_include_directories(miranda_core PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(miranda_core PUBLIC nlohmann_json::nlohmann_json PRIVATE SQLite::SQLite3)
add_executable(miranda tools/replay.cpp)
target_link_libraries(miranda PRIVATE miranda_core)

include(CTest)
option(MIRANDA_BUILD_VIEWER "Build the native module for the Python application" ON)
if(MIRANDA_BUILD_VIEWER)
    find_package(Python3 3.14 REQUIRED COMPONENTS Interpreter Development.Module)
elseif(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()
if(BUILD_TESTING)
    add_executable(miranda_web_tests tests/web.cpp)
    target_link_libraries(miranda_web_tests PRIVATE miranda_core)
    add_test(NAME web_reader COMMAND miranda_web_tests)
    add_test(NAME replay COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/replay.py"
        "$<TARGET_FILE:miranda>" "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
endif()

if(MIRANDA_BUILD_VIEWER)
    miranda_pybind11()
    pybind11_add_module(_miranda src/bindings.cpp)
    target_link_libraries(_miranda PRIVATE miranda_core)
    miranda_llama_server()

    add_custom_target(miranda-models
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/prepare_models.py" --dest "${PROJECT_BINARY_DIR}"
        USES_TERMINAL VERBATIM)
    add_custom_target(miranda-python-packages
        COMMAND "${Python3_EXECUTABLE}" -m pip install "hotfish>=1.3.2" numpy Pillow
                -r "${PROJECT_SOURCE_DIR}/requirements-audio.txt"
        USES_TERMINAL VERBATIM)
    add_custom_target(miranda-sandbox-wheels
        COMMAND "${Python3_EXECUTABLE}" -m pip download --only-binary=:all:
                --dest "${PROJECT_BINARY_DIR}/sandbox-wheels" numpy more-itertools uncertainties
        USES_TERMINAL VERBATIM)
    add_custom_target(miranda-live-deps DEPENDS miranda-models miranda-python-packages miranda-sandbox-wheels)

    if(BUILD_TESTING)
        add_test(NAME sandbox COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sandbox.py")
        add_test(NAME live_adapters COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/live.py"
            "$<TARGET_FILE_DIR:_miranda>")
        add_test(NAME service COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/service.py"
            "$<TARGET_FILE_DIR:_miranda>")
    endif()
endif()
