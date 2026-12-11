// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "mapped_file.hpp"

#if !defined(_WIN32) && !defined(__unix__) && !defined(__APPLE__)

#include "opencv2/core/utils/filesystem.private.hpp"

#if OPENCV_HAVE_FILESYSTEM_SUPPORT
#include <stdlib.h>  // realpath()
#endif

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

// No mapping on this platform. Every entry point reports that, and the ONNX importer reads
// external data through its ordinary copy path instead. That path still needs a canonical name
// wherever the platform has a filesystem at all, so this one is not a stub.

bool canonicalPath(const std::string& path, std::string& result)
{
#if OPENCV_HAVE_FILESYSTEM_SUPPORT
    char* real = realpath(path.c_str(), NULL);
    if (real == NULL)
        return false;
    result = real;
    free(real);
    return true;
#else
    CV_UNUSED(path); CV_UNUSED(result);
    return false;
#endif
}

size_t mappingGranularity()
{
    return 0;
}

Ptr<MappedSource> MappedSource::open(const std::string& path)
{
    CV_UNUSED(path);
    return Ptr<MappedSource>();
}

Ptr<MappedFile> MappedFile::open(const Ptr<MappedSource>& src, size_t offset, size_t length)
{
    CV_UNUSED(src); CV_UNUSED(offset); CV_UNUSED(length);
    return Ptr<MappedFile>();
}

MappedFile::~MappedFile()
{
}

CV__DNN_INLINE_NS_END
}}

#endif  // !_WIN32 && !__unix__ && !__APPLE__
