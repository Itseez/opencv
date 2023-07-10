#ifdef OPENCV_BUILD_FUZZ_TESTS
#include "opencv2/ts/ts_fuzztest.hpp"
#include "opencv2/core/utils/logger.hpp"

#include "fuzztest/fuzztest.h"

namespace opencv_fuzztest {

namespace {
int nullErrorCallback(int status, const char* func_name, const char* err_msg,
                      const char* file_name, int line, void* userdata) {
  (void)status;
  (void)func_name;
  (void)err_msg;
  (void)file_name;
  (void)line;
  (void)userdata;
  return 0;
}

}  // namespace

void InitializeOpenCV() {
  // Disable aborting on error to allow multiple fuzzing runs. OpenCV now
  // throws.
  cv::setBreakOnError(false);
  // Disable error reporting.
  cv::redirectError(nullErrorCallback, 0, 0);
  // Silence warnings and info logs during fuzzing.
  cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
}

}  // namespace opencv_fuzztest
#endif  // OPENCV_BUILD_FUZZ_TESTS
