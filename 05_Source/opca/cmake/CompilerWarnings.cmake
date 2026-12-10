# Warning and sanitizer flags applied to OPCA's own targets only (never to third-party code).

function(opca_target_defaults target)
    # One version for every binary and report: the project version.
    target_compile_definitions(${target} PRIVATE OPCA_VERSION="${PROJECT_VERSION}")
    if (MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
        if (OPCA_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
        return()
    endif()

    target_compile_options(${target} PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
        -Wcast-align -Woverloaded-virtual -Wformat=2
        -Wimplicit-fallthrough)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # In optimised builds GCC reports -Wmaybe-uninitialized (and -Wnull-dereference, which is
        # therefore not enabled) inside standard-library and third-party code inlined into ours;
        # those reports are false positives that -isystem cannot silence.
        target_compile_options(${target} PRIVATE -Wno-maybe-uninitialized)
    endif()
    if (OPCA_WARNINGS_AS_ERRORS)
        target_compile_options(${target} PRIVATE -Werror)
    endif()
    if (OPCA_SANITIZE)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()
