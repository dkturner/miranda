include(FetchContent)

# The desktop profile uses a Python environment and can use development libraries
# from the Conda distribution that owns it. Explicit toolchain/prefix hints win.
if(NOT CMAKE_CROSSCOMPILING)
    find_program(MIRANDA_CONDA conda HINTS ENV CONDA_PREFIX PATH_SUFFIXES condabin bin)
    if(MIRANDA_CONDA)
        execute_process(COMMAND "${MIRANDA_CONDA}" info --base
            OUTPUT_VARIABLE conda_base OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE conda_status ERROR_QUIET)
        if(conda_status EQUAL 0 AND IS_DIRECTORY "${conda_base}/conda-meta")
            list(APPEND CMAKE_PREFIX_PATH "${conda_base}" "${conda_base}/Library")
            if(NOT Python3_EXECUTABLE AND NOT Python3_ROOT_DIR AND NOT DEFINED ENV{VIRTUAL_ENV}
               AND ("$ENV{CONDA_PREFIX}" STREQUAL "" OR "$ENV{CONDA_PREFIX}" STREQUAL "${conda_base}")
               AND IS_DIRECTORY "${conda_base}/envs/3.14")
                set(Python3_ROOT_DIR "${conda_base}/envs/3.14")
            endif()
        endif()
    endif()
endif()

# Keep third-party build options local to their subdirectories.
function(miranda_native_externals)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_TESTING OFF)

    find_package(SQLite3 3.25 QUIET)
    if(NOT SQLite3_FOUND)
        FetchContent_Declare(miranda_sqlite
            URL https://www.sqlite.org/2026/sqlite-autoconf-3540100.tar.gz
            URL_HASH SHA256=926ef8d3eab93fbf6e06011901273eec076b25594a4e1cdadd50c987f4f6d64e)
        FetchContent_MakeAvailable(miranda_sqlite)
        add_library(miranda_sqlite3 SHARED "${miranda_sqlite_SOURCE_DIR}/sqlite3.c")
        # Python's sqlite3 and the worker must share SQLite's process-wide file locking.
        set_target_properties(miranda_sqlite3 PROPERTIES OUTPUT_NAME sqlite3 SOVERSION 0 WINDOWS_EXPORT_ALL_SYMBOLS ON)
        target_include_directories(miranda_sqlite3 PUBLIC "${miranda_sqlite_SOURCE_DIR}")
        target_link_libraries(miranda_sqlite3 PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        add_library(SQLite::SQLite3 ALIAS miranda_sqlite3)
    endif()

    find_package(nlohmann_json 3.9 QUIET)
    if(NOT nlohmann_json_FOUND)
        set(JSON_BuildTests OFF)
        FetchContent_Declare(miranda_json
            URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0
            URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187)
        FetchContent_MakeAvailable(miranda_json)
    endif()

    find_package(LibXml2 QUIET)
    if(NOT LibXml2_FOUND)
        set(LIBXML2_WITH_PROGRAMS OFF)
        set(LIBXML2_WITH_TESTS OFF)
        set(LIBXML2_WITH_PYTHON OFF)
        set(LIBXML2_WITH_ICONV OFF)
        FetchContent_Declare(miranda_xml
            URL https://codeload.github.com/GNOME/libxml2/tar.gz/refs/tags/v2.15.4
            URL_HASH SHA256=bb01bd9ac9a7403f9706816fd6d3e7888041d32b0211075feb20e755d2a9f29d)
        FetchContent_MakeAvailable(miranda_xml)
    endif()

    find_package(PNG QUIET)
    if(NOT PNG_FOUND)
        find_package(ZLIB QUIET)
        if(NOT ZLIB_FOUND)
            set(ZLIB_BUILD_TESTING OFF)
            set(ZLIB_BUILD_SHARED ON)
            set(ZLIB_BUILD_STATIC OFF)
            FetchContent_Declare(ZLIB OVERRIDE_FIND_PACKAGE
                URL https://zlib.net/fossils/zlib-1.3.2.tar.gz
                URL_HASH SHA256=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16)
            FetchContent_MakeAvailable(ZLIB)
            # libpng also runs a preprocessor to generate pnglibconf.h.
            set(ZLIB_INCLUDE_DIRS "${zlib_BINARY_DIR};${zlib_SOURCE_DIR}")
        endif()
        set(PNG_SHARED OFF)
        set(PNG_STATIC ON)
        set(PNG_TESTS OFF)
        set(PNG_TOOLS OFF)
        FetchContent_Declare(miranda_png
            URL https://codeload.github.com/pnggroup/libpng/tar.gz/refs/tags/v1.6.57
            URL_HASH SHA256=4cbb7b0746edc1683c9581b373365e955133b7f1243f171b7d1535b4415dfedb)
        FetchContent_MakeAvailable(miranda_png)
        add_library(PNG::PNG ALIAS png_static)
    endif()

    find_package(CURL 7.62 QUIET)
    if(NOT CURL_FOUND)
        set(BUILD_CURL_EXE OFF)
        set(BUILD_STATIC_LIBS ON)
        set(CURL_ENABLE_EXPORT_TARGET OFF)
        set(BUILD_EXAMPLES OFF)
        set(BUILD_LIBCURL_DOCS OFF)
        set(BUILD_MISC_DOCS OFF)
        set(CURL_DISABLE_INSTALL ON)
        set(CURL_USE_LIBPSL OFF)
        if(WIN32)
            set(CURL_USE_SCHANNEL ON)
        else()
            find_package(OpenSSL QUIET)
            if(OpenSSL_FOUND OR OPENSSL_FOUND)
                set(CURL_USE_OPENSSL ON)
            else()
                set(CURL_USE_MBEDTLS ON)
                find_package(MbedTLS 3.2 CONFIG QUIET)
                if(NOT MbedTLS_FOUND)
                    set(ENABLE_PROGRAMS OFF)
                    set(ENABLE_TESTING OFF)
                    FetchContent_Declare(MbedTLS OVERRIDE_FIND_PACKAGE
                        URL https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-3.6.6/mbedtls-3.6.6.tar.bz2
                        URL_HASH SHA256=8fb65fae8dcae5840f793c0a334860a411f884cc537ea290ce1c52bb64ca007a)
                    FetchContent_MakeAvailable(MbedTLS)
                    # curl's FindMbedTLS normally constructs this target and probes an installed library.
                    add_library(CURL::mbedtls ALIAS mbedtls)
                    set(MBEDTLS_VERSION 3.6.6)
                    set(HAVE_MBEDTLS_DES_CRYPT_ECB TRUE)
                endif()
            endif()
        endif()
        FetchContent_Declare(miranda_curl
            URL https://curl.se/download/curl-8.23.0.tar.bz2
            URL_HASH SHA256=95b22eb32bf6d1fa6e3e9463bdb61cece3efc56d86576a9b3cbd428246a6d854)
        FetchContent_MakeAvailable(miranda_curl)
    endif()
endfunction()

function(miranda_pybind11)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 3 CONFIG QUIET HINTS "${pybind11_hint}")
    if(NOT TARGET pybind11::module)
        FetchContent_Declare(miranda_pybind
            URL https://codeload.github.com/pybind/pybind11/tar.gz/refs/tags/v3.0.2
            URL_HASH SHA256=2f20a0af0b921815e0e169ea7fec63909869323581b89d7de1553468553f6a2d)
        FetchContent_MakeAvailable(miranda_pybind)
    endif()
endfunction()

function(miranda_llama_server)
    set(MIRANDA_LLAMA_SERVER "" CACHE FILEPATH "Use this installed llama-server instead of building it")
    if(MIRANDA_LLAMA_SERVER)
        set(binary "${MIRANDA_LLAMA_SERVER}")
    elseif(NOT "$ENV{LLAMA_SERVER}" STREQUAL "")
        find_program(binary NAMES "$ENV{LLAMA_SERVER}" REQUIRED NO_CACHE)
    else()
        # Rediscover automatic selections when an installation or checkout moves.
        find_program(binary NAMES llama-server HINTS "${CMAKE_BINARY_DIR}" NO_CACHE)
    endif()
    if(binary)
        if(NOT EXISTS "${binary}" OR IS_DIRECTORY "${binary}")
            message(FATAL_ERROR "Invalid llama-server executable: ${binary}")
        endif()
        file(REAL_PATH "${binary}" server_path)
        message(STATUS "Using installed llama-server: ${server_path}")
    else()
        set(LLAMA_BUILD_COMMON ON)
        set(LLAMA_BUILD_TOOLS ON)
        set(LLAMA_BUILD_SERVER ON)
        set(LLAMA_BUILD_TESTS OFF)
        set(LLAMA_BUILD_EXAMPLES OFF)
        set(LLAMA_BUILD_UI OFF)
        set(LLAMA_USE_PREBUILT_UI OFF)
        set(LLAMA_OPENSSL OFF) # The managed server runs offline on loopback.
        if(NOT DEFINED GGML_CUDA)
            include(CheckLanguage)
            check_language(CUDA)
            if(CMAKE_CUDA_COMPILER)
                set(GGML_CUDA ON)
            endif()
        endif()
        FetchContent_Declare(miranda_llama
            URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/9fb86cce2c8904b3f414ea22ceb41afeeaa873ca
            URL_HASH SHA256=c01050223585e2a830235d6ae29918f1eeec24fd8599a1c8c76a532611ca4819)
        FetchContent_MakeAvailable(miranda_llama)
        set_property(DIRECTORY "${miranda_llama_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
        add_dependencies(_miranda llama-server)
        set(server_path "$<PATH:RELATIVE_PATH,$<TARGET_FILE:llama-server>,$<TARGET_FILE_DIR:_miranda>>")
    endif()
    file(GENERATE OUTPUT "$<TARGET_FILE_DIR:_miranda>/miranda-llama-server.txt" CONTENT "${server_path}\n")
endfunction()
