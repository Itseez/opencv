// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"
#include "mapped_file.hpp"

#ifdef _WIN32

#include <windows.h>

namespace cv { namespace dnn {
CV__DNN_INLINE_NS_BEGIN

namespace {

// The code page the narrow file APIs decode a path with, i.e. the one a std::ifstream over an
// external weight file opens through on the copy path. Every path in this file is converted
// through it, so the name canonicalPath() resolves and the containment check accepts is the
// name the mapping then opens.
UINT fileApiCodePage()
{
    return AreFileApisANSI() ? GetACP() : GetOEMCP();
}

// CreateFileW rather than CreateFileA, so a model under a non-ASCII path still maps.
bool widenPath(const std::string& path, std::wstring& wide)
{
    const UINT codepage = fileApiCodePage();
    const int len = MultiByteToWideChar(codepage, MB_ERR_INVALID_CHARS,
                                        path.c_str(), (int)path.size(), NULL, 0);
    if (len <= 0)
        return false;
    wide.assign((size_t)len, L'\0');
    MultiByteToWideChar(codepage, MB_ERR_INVALID_CHARS,
                        path.c_str(), (int)path.size(), &wide[0], len);
    return true;
}

// Back to the encoding the file APIs use, and only when widening the result reproduces what came
// in: a character the code page cannot hold is otherwise replaced by a best fit or a default,
// and the path handed back would then name a different file than the one that was resolved.
bool narrowPath(const std::wstring& wide, std::string& path)
{
    const UINT codepage = fileApiCodePage();
    const int len = WideCharToMultiByte(codepage, 0, wide.c_str(), (int)wide.size(),
                                        NULL, 0, NULL, NULL);
    if (len <= 0)
        return false;
    path.assign((size_t)len, '\0');
    WideCharToMultiByte(codepage, 0, wide.c_str(), (int)wide.size(), &path[0], len, NULL, NULL);
    std::wstring back;
    return widenPath(path, back) && back == wide;
}

}

// utils::fs::canonical() is _fullpath() here, which normalizes a path lexically and leaves every
// reparse point in it alone, so a junction or a directory symlink in a path would survive a
// containment check made on its result. The final name of an opened handle is the path the open
// landed on, which is what realpath() reports on POSIX.
bool canonicalPath(const std::string& path, std::string& result)
{
    std::wstring wide;
    if (!widenPath(path, wide))
        return false;

    // No access requested: the handle is only asked for its name. FILE_FLAG_BACKUP_SEMANTICS so
    // that a directory opens as well as a file.
    HANDLE h = CreateFileW(wide.c_str(), 0,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE)
        return false;
    // Short of room, the call reports the size it wants, counting the terminator.
    std::wstring real((size_t)MAX_PATH, L'\0');
    DWORD len = GetFinalPathNameByHandleW(h, &real[0], (DWORD)real.size(),
                                          FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (len >= real.size())
    {
        real.assign((size_t)len, L'\0');
        len = GetFinalPathNameByHandleW(h, &real[0], (DWORD)real.size(),
                                        FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    CloseHandle(h);
    if (len == 0 || len >= real.size())
        return false;
    real.resize((size_t)len);

    // The name comes back in "\\?\" form, which not every consumer of a path accepts.
    if (real.compare(0, 8, L"\\\\?\\UNC\\") == 0)
        real = L"\\\\" + real.substr(8);
    else if (real.compare(0, 4, L"\\\\?\\") == 0)
        real = real.substr(4);
    return narrowPath(real, result);
}

// Windows wants the allocation granularity, not its page size: a view must start on a
// multiple of it or MapViewOfFile fails with ERROR_MAPPED_ALIGNMENT.
size_t mappingGranularity()
{
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (size_t)info.dwAllocationGranularity;
}

Ptr<MappedSource> MappedSource::open(const std::string& path)
{
    std::wstring widePath;
    if (!widenPath(path, widePath))
        return Ptr<MappedSource>();

    HANDLE f = CreateFileW(widePath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE)
        return Ptr<MappedSource>();

    LARGE_INTEGER sz;
    const bool ok = GetFileSizeEx(f, &sz) != 0 && sz.QuadPart > 0;
    CloseHandle(f);
    if (!ok)
        return Ptr<MappedSource>();

    Ptr<MappedSource> src = makePtr<MappedSource>();
    src->path_ = path;
    src->fileSize_ = (size_t)sz.QuadPart;
    return src;
}

Ptr<MappedFile> MappedFile::open(const Ptr<MappedSource>& src, size_t offset, size_t length)
{
    size_t viewOffset = 0, viewLength = 0, delta = 0;
    if (!prepareRange(src, offset, length, viewOffset, viewLength, delta))
        return Ptr<MappedFile>();

    std::wstring widePath;
    if (!widenPath(src->path_, widePath))
        return Ptr<MappedFile>();

    HANDLE f = CreateFileW(widePath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE)
        return Ptr<MappedFile>();

    void* p = NULL;
    // PAGE_WRITECOPY, so writing through the Mat detaches the page instead of faulting.
    HANDLE m = CreateFileMappingW(f, NULL, PAGE_WRITECOPY, 0, 0, NULL);
    if (m)
    {
        const uint64_t off = (uint64_t)viewOffset;
        p = MapViewOfFile(m, FILE_MAP_COPY,
                          (DWORD)(off >> 32), (DWORD)(off & 0xFFFFFFFFu), viewLength);
        CloseHandle(m);
    }
    // The view holds the section and the section the file, so a model split across one file per
    // tensor never accumulates handles.
    CloseHandle(f);

    return finishView(p, viewLength, delta);
}

MappedFile::~MappedFile()
{
    if (viewBase)
        UnmapViewOfFile(viewBase);
}

CV__DNN_INLINE_NS_END
}}

#endif  // _WIN32
