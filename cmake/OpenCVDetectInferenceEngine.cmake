# The script detects Intel(R) OpenVINO(TM) runtime installation
#
# Result:
# - target ocv.3rdparty.openvino

if(WITH_OPENVINO)
  if(DOWNLOAD_OPENVINO)
    include("${CMAKE_CURRENT_LIST_DIR}/OpenCVDownloadOpenVINO.cmake")
  endif()
  find_package(OpenVINO QUIET)
  if(OpenVINO_FOUND)
    message(STATUS "OpenVINO FOUND: ${OpenVINO_VERSION}")
    math(EXPR ver "${OpenVINO_VERSION_MAJOR} * 1000000 + ${OpenVINO_VERSION_MINOR} * 10000 + ${OpenVINO_VERSION_PATCH} * 100")
    set(_ov_link "openvino::runtime")
    if(DOWNLOAD_OPENVINO)
      ocv_openvino_deploy_download(_ov_link)
    endif()
    ocv_add_external_target(openvino "" "${_ov_link}" "INF_ENGINE_RELEASE=${ver};HAVE_NGRAPH;HAVE_DNN_NGRAPH;HAVE_INF_ENGINE")
    set(HAVE_OPENVINO 1)
    return()
  endif()
  if(DOWNLOAD_OPENVINO)
    message(FATAL_ERROR "DOWNLOAD_OPENVINO: OpenVINO was unpacked to ${OPENVINO_DOWNLOAD_ROOT}, but find_package(OpenVINO) does not accept it")
  endif()
endif()
