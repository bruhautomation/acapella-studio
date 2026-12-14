# Strata audio-server proof of concept on Tracktion Engine.
# Configure:  cmake -S engine/server -B engine/build -G "Visual Studio 17 2022" -A x64
# Build:      cmake --build engine/build --config Release --target strata_audio_server
cmake_minimum_required(VERSION 3.22)

set(TE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tracktion_engine")
file(READ "${TE_DIR}/VERSION.md" TE_VERSION)
string(STRIP "${TE_VERSION}" TE_VERSION)

project(strata_audio_server VERSION 0.1.0 LANGUAGES C CXX)

if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_subdirectory("${TE_DIR}/modules/juce" juce_build)
add_subdirectory("${TE_DIR}/modules" tracktion_build)

# The C++ port of acapella/fx (engine/fx), compiled into this target.
set(STRATA_FX_BUILD_RENDER OFF CACHE BOOL "" FORCE)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../fx" strata_fx_build)

juce_add_console_app(strata_audio_server PRODUCT_NAME "strata_audio_server")
juce_generate_juce_header(strata_audio_server)
target_compile_features(strata_audio_server PRIVATE cxx_std_20)
target_sources(strata_audio_server PRIVATE Main.cpp StrataChainAdapter.cpp StrataChainBridge.cpp ParentWatch.cpp CrashDump.cpp)

target_compile_definitions(strata_audio_server PRIVATE
    JUCE_USE_CURL=0
    JUCE_WEB_BROWSER=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
    JUCE_MODAL_LOOPS_PERMITTED=1
    JUCE_PLUGINHOST_VST3=1
    STRATA_FX_VST3=1
    STRATA_HAVE_FX=1
    JUCE_PLUGINHOST_AU=0
    JUCE_WASAPI=1
    JUCE_DIRECTSOUND=1
    JUCE_ASIO=1                      # Steinberg ASIO SDK 2.3.4 headers (GPLv3 option), third_party/asiosdk
    TRACKTION_ENABLE_TIMESTRETCH_SOUNDTOUCH=1
    TRACKTION_LOG_DEVICES=0)

# Only the SDK's interface headers are compiled in (iasiodrv.h, asio.h, asiosys.h).
target_include_directories(strata_audio_server PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/asiosdk/extracted/ASIOSDK/common")

target_link_libraries(strata_audio_server PRIVATE
    tracktion::tracktion_core
    tracktion::tracktion_engine
    tracktion::tracktion_graph
    strata_fx
    juce::juce_audio_devices
    juce::juce_audio_processors
    juce::juce_audio_utils
    juce::juce_recommended_config_flags)

if (MSVC)
    target_compile_options(strata_audio_server PRIVATE /bigobj /MP)
    # Crash dumps (CrashDump.cpp); /Zi + a PDB next to the exe so a dump resolves to lines.
    target_link_libraries(strata_audio_server PRIVATE dbghelp)
    target_compile_options(strata_audio_server PRIVATE /Zi)
    target_link_options(strata_audio_server PRIVATE /DEBUG:FULL /OPT:REF /OPT:ICF)
endif()
