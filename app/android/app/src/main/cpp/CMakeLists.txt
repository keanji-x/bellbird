cmake_minimum_required(VERSION 3.22.1)
project(voice_jni C)

set(CONTRACT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../crates/voice-contract/include")
set(BRIDGE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../crates/voice-service/include")
set(JNILIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(voice_engine SHARED IMPORTED)
set_target_properties(voice_engine PROPERTIES
    IMPORTED_LOCATION "${JNILIBS_DIR}/libvoice_engine.so"
)

add_library(voice_jni SHARED voice_jni.c)
target_include_directories(voice_jni PRIVATE "${CONTRACT_INCLUDE}" "${BRIDGE_INCLUDE}")
target_link_options(voice_jni PRIVATE "-Wl,-z,defs" "-Wl,-z,max-page-size=16384")
target_link_libraries(voice_jni PRIVATE voice_engine log)
