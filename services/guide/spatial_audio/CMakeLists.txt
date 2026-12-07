cmake_minimum_required(VERSION 3.16)
project(YunhaiIVAS LANGUAGES C CXX)

set(IVAS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../ivas-codec" CACHE PATH "Local IVAS reference source with SDK")
set(IVAS_BUILD_EXAMPLES OFF CACHE BOOL "")
add_subdirectory("${IVAS_ROOT}/sdk" ivas EXCLUDE_FROM_ALL)

if(EMSCRIPTEN)
  # CMake converts the unused SDK shared target to static on this toolchain.
  set_target_properties(ivas_shared PROPERTIES OUTPUT_NAME ivas_shared)
  add_executable(yunhai_ivas bridge.c)
  set_target_properties(yunhai_ivas PROPERTIES OUTPUT_NAME "yunhai-ivas" SUFFIX ".mjs")
  target_link_options(yunhai_ivas PRIVATE
    --no-entry
    "-sMODULARIZE=1" "-sEXPORT_ES6=1" "-sALLOW_MEMORY_GROWTH=1" "-sSTACK_SIZE=1048576"
    "-sENVIRONMENT=web,worker,node"
    "-sEXPORTED_FUNCTIONS=['_yunhai_encoder_open','_yunhai_encoder_close','_yunhai_encode','_yunhai_decoder_open','_yunhai_decoder_close','_yunhai_decode','_malloc','_free']"
    "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','HEAP16']"
  )
else()
  add_library(yunhai_ivas SHARED bridge.c)
  set_target_properties(yunhai_ivas PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
target_link_libraries(yunhai_ivas PRIVATE IVAS::static)
