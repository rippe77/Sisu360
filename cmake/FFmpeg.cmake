if(NOT TARGET Sisu360FFmpeg)
  add_library(Sisu360FFmpeg INTERFACE IMPORTED)
  find_path(SISU360_AV_INCLUDE libavformat/avformat.h HINTS ENV FFMPEG_ROOT PATH_SUFFIXES include REQUIRED)
  target_include_directories(Sisu360FFmpeg INTERFACE "${SISU360_AV_INCLUDE}")
  foreach(lib avformat avcodec avutil avfilter)
    find_library(SISU360_${lib} NAMES ${lib} HINTS ENV FFMPEG_ROOT PATH_SUFFIXES lib REQUIRED)
    target_link_libraries(Sisu360FFmpeg INTERFACE "${SISU360_${lib}}")
  endforeach()

  # Distributions can add arbitrary suffixes to FFMPEG_VERSION. Check the
  # component versions shipped with FFmpeg 9.1 instead, also for find_package.
  include(CMakePushCheckState)
  include(CheckCXXSourceCompiles)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES Sisu360FFmpeg)
  check_cxx_source_compiles([=[
    extern "C" {
    #include <libavformat/avformat.h>
    #include <libavcodec/avcodec.h>
    #include <libavutil/avutil.h>
    #include <libavfilter/avfilter.h>
    #include <libavfilter/version.h>
    }
    static_assert(LIBAVFORMAT_VERSION_INT >= AV_VERSION_INT(63, 16, 100), "avformat");
    static_assert(LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(63, 24, 100), "avcodec");
    static_assert(LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(61, 19, 100), "avutil");
    static_assert(LIBAVFILTER_VERSION_INT >= AV_VERSION_INT(12, 8, 100), "avfilter");
    int main() { return !(avformat_version() && avcodec_version() && avutil_version() && avfilter_version()); }
  ]=] SISU360_HAVE_FFMPEG_9_1)
  cmake_pop_check_state()
  if(NOT SISU360_HAVE_FFMPEG_9_1)
    message(FATAL_ERROR "Sisu360 needs FFmpeg 9.1+ development headers and matching libraries. Set FFMPEG_ROOT and configure a fresh build.")
  endif()
endif()
