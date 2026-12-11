cmake_minimum_required(VERSION 3.20)
project(rime-pk-rerank LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Sources the flake pins (inputs project-key and mcbopomofo); the dev shell exports both.
set(PROJECT_KEY_SRC "$ENV{PROJECT_KEY_SRC}" CACHE PATH "Project-Key checkout")
set(MCBOPOMOFO_SRC "$ENV{MCBOPOMOFO_SRC}" CACHE PATH "McBopomofo checkout")
if(NOT EXISTS "${PROJECT_KEY_SRC}/core/engine/SentenceModel.cpp")
  message(FATAL_ERROR "PROJECT_KEY_SRC (${PROJECT_KEY_SRC}) has no core/engine/SentenceModel.cpp")
endif()
if(NOT EXISTS "${MCBOPOMOFO_SRC}/Source/Engine/MemoryMappedFile.cpp")
  message(FATAL_ERROR "MCBOPOMOFO_SRC (${MCBOPOMOFO_SRC}) has no Source/Engine/MemoryMappedFile.cpp")
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)

# The C ABI and its backends, linked into everything below:
#   projectkey  Project Key's own CPU code on the PKSM file (always)
#   llama       llama.cpp on the GGUF (tools/pksm2gguf.py), when llama.cpp is found: any ggml device
option(PK_WITH_LLAMA "Build the llama.cpp backend" ON)
add_library(pksentence_core STATIC
  native/pksentence.cpp
  native/projectkey_scorer.cpp
  "${PROJECT_KEY_SRC}/core/engine/SentenceModel.cpp"
  "${MCBOPOMOFO_SRC}/Source/Engine/MemoryMappedFile.cpp")
target_include_directories(pksentence_core
  PUBLIC native
  PRIVATE "${PROJECT_KEY_SRC}/core/engine" "${MCBOPOMOFO_SRC}/Source/Engine")
target_link_libraries(pksentence_core PUBLIC Threads::Threads)
set_target_properties(pksentence_core PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(PK_WITH_LLAMA)
  pkg_check_modules(LLAMA IMPORTED_TARGET llama)
  if(LLAMA_FOUND)
    target_sources(pksentence_core PRIVATE native/llama_scorer.cpp)
    target_compile_definitions(pksentence_core PUBLIC PK_WITH_LLAMA)
    target_link_libraries(pksentence_core PUBLIC PkgConfig::LLAMA)
    # The normalizer over the vocabulary is a loop of exp: let it vectorize. Not -ffinite-math-only: the
    # result vector marks unscored sentences with NaN.
    set_source_files_properties(native/llama_scorer.cpp PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;-fno-trapping-math")
    message(STATUS "pksentence: llama.cpp backend ${LLAMA_VERSION}")
  else()
    message(STATUS "pksentence: llama.cpp not found, Project Key backend only")
  endif()
endif()

# The Lua C module librime-lua loads (package.loadlib). Built against Lua 5.2 like nixpkgs' librime-lua,
# and linked to liblua.so.5.2 by soname, so inside librime it binds to the Lua librime already loaded.
pkg_check_modules(LUA REQUIRED IMPORTED_TARGET lua)
add_library(pksentence MODULE native/lua_pksentence.c)
target_link_libraries(pksentence PRIVATE pksentence_core PkgConfig::LUA)
set_target_properties(pksentence PROPERTIES PREFIX "" C_VISIBILITY_PRESET hidden)

add_executable(pkscore native/pkscore.cpp)
target_link_libraries(pkscore PRIVATE pksentence_core)

# The replay harness drives librime through its C API.
pkg_check_modules(RIME IMPORTED_TARGET rime)
if(RIME_FOUND)
  add_executable(pk-replay tools/replay.cpp)
  target_link_libraries(pk-replay PRIVATE PkgConfig::RIME)
endif()

include(GNUInstallDirs)
install(TARGETS pksentence LIBRARY DESTINATION share/rime-data/lua)
install(TARGETS pkscore RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(RIME_FOUND)
  install(TARGETS pk-replay RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES rime/lua/pk_rerank.lua DESTINATION share/rime-data/lua)
install(FILES rime/pk_rerank.yaml DESTINATION share/rime-data)
install(DIRECTORY rime/examples/ DESTINATION share/rime-pk-rerank/examples)
