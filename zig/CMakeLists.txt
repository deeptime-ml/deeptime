# Builds the Zig k-means with `zig build` and installs its libraries next to the clustering extension module.

# the compiler: the ziglang package that pyproject.toml requires for the build, else zig from the PATH
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import ziglang"
                RESULT_VARIABLE ZIGLANG_MISSING OUTPUT_QUIET ERROR_QUIET)
if(ZIGLANG_MISSING)
    find_program(ZIG_EXECUTABLE zig REQUIRED)
    set(ZIG "${ZIG_EXECUTABLE}")
else()
    set(ZIG "${Python_EXECUTABLE}" -m ziglang)
endif()

# zig build compiles for the machine it runs on. Windows: for MinGW, which Zig brings along, and not for MSVC.
# macOS: for the architecture and version of the wheel; a target without version means the newest macOS.
set(ZIG_TARGET)
if(WIN32 OR (APPLE AND (CMAKE_OSX_ARCHITECTURES OR CMAKE_OSX_DEPLOYMENT_TARGET)))
    set(ZIG_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
    if(CMAKE_OSX_ARCHITECTURES)
        set(ZIG_ARCH "${CMAKE_OSX_ARCHITECTURES}")
    endif()
    string(TOLOWER "${ZIG_ARCH}" ZIG_ARCH)
    string(REPLACE "amd64" "x86_64" ZIG_ARCH "${ZIG_ARCH}")
    string(REPLACE "arm64" "aarch64" ZIG_ARCH "${ZIG_ARCH}")
    if(WIN32)
        set(ZIG_TARGET "-Dtarget=${ZIG_ARCH}-windows-gnu")
    elseif(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(ZIG_TARGET "-Dtarget=${ZIG_ARCH}-macos.${CMAKE_OSX_DEPLOYMENT_TARGET}")
    else()
        set(ZIG_TARGET "-Dtarget=${ZIG_ARCH}-macos")
    endif()
endif()

# runs with every build: zig build decides what is out of date
set(ZIG_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/out")
add_custom_target(kmeans_zig ALL
    COMMAND ${ZIG} build -Dstrip ${ZIG_TARGET} --prefix "${ZIG_PREFIX}" --cache-dir "${CMAKE_CURRENT_BINARY_DIR}/cache"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "zig build ${ZIG_TARGET}"
    VERBATIM)
install(DIRECTORY "${ZIG_PREFIX}/lib/" DESTINATION deeptime/clustering)
