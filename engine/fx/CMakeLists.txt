# StrataFx: Strata's built-in effect chain on JUCE (no Tracktion), plus an offline renderer.
#
# Configure: cmake -S engine/fx -B engine/build_fx -G "Visual Studio 17 2022" -A x64
# Build:     cmake --build engine/build_fx --config Release --target strata_fx_render
#
# Using the library from another CMake project (e.g. a Tracktion plugin) that already has JUCE:
#   add_subdirectory(path/to/engine/fx strata_fx)        # skips JUCE when juce::juce_dsp exists
#   target_link_libraries(my_target PRIVATE strata_fx)   # INTERFACE target: sources compile in my_target
#   target_compile_definitions(my_target PRIVATE STRATA_FX_VST3=1 JUCE_PLUGINHOST_VST3=1)  # optional
cmake_minimum_required(VERSION 3.22)

project(strata_fx VERSION 0.1.0 LANGUAGES C CXX)

option(STRATA_FX_VST3 "Host VST3 plugins in vst3 chain slots" ON)
option(STRATA_FX_BUILD_RENDER "Build the strata_fx_render command-line tool" ON)

set(STRATA_TE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tracktion_engine")

if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if (NOT TARGET juce::juce_dsp)
    add_subdirectory("${STRATA_TE_DIR}/modules/juce" juce_build)
endif()

# Sources are compiled into the consuming target (like a JUCE module), so they pick up
# that target's JUCE configuration and nothing is compiled twice.
add_library(strata_fx INTERFACE)
target_sources(strata_fx INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/StrataFx.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/StrataFxPitch.cpp")
target_include_directories(strata_fx INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(strata_fx INTERFACE juce::juce_dsp juce::juce_audio_formats)

if (STRATA_FX_BUILD_RENDER)
    juce_add_console_app(strata_fx_render PRODUCT_NAME "strata_fx_render")
    target_compile_features(strata_fx_render PRIVATE cxx_std_20)
    target_sources(strata_fx_render PRIVATE strata_fx_render.cpp)

    target_compile_definitions(strata_fx_render PRIVATE
        JUCE_USE_CURL=0
        JUCE_WEB_BROWSER=0
        JUCE_STRICT_REFCOUNTEDPOINTER=1
        JUCE_PLUGINHOST_AU=0
        JUCE_PLUGINHOST_LADSPA=0
        JUCE_PLUGINHOST_LV2=0
        JUCE_PLUGINHOST_VST=0)

    if (STRATA_FX_VST3)
        target_compile_definitions(strata_fx_render PRIVATE STRATA_FX_VST3=1 JUCE_PLUGINHOST_VST3=1 JUCE_MODAL_LOOPS_PERMITTED=1)
        target_link_libraries(strata_fx_render PRIVATE juce::juce_audio_processors juce::juce_events)
    else()
        target_compile_definitions(strata_fx_render PRIVATE STRATA_FX_VST3=0)
    endif()

    target_link_libraries(strata_fx_render PRIVATE
        strata_fx
        juce::juce_recommended_config_flags)

    if (MSVC)
        target_compile_options(strata_fx_render PRIVATE /bigobj /MP)
    endif()
endif()
