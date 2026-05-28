set(TARGET llama-quantize)
add_executable(${TARGET} quantize.cpp)

find_package(Threads REQUIRED)
target_link_libraries(${TARGET} PRIVATE llama Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
