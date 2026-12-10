/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                        Intel License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of Intel Corporation may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "precomp.hpp"

namespace cv
{

template<typename _Tp, typename _DotTp>
static int Sklansky_( Point_<_Tp>** array, int start, int end, int* stack, int nsign, int sign2, bool by_y = false )
{
    int incr = end > start ? 1 : -1;
    // prepare first triangle
    int pprev = start, pcur = pprev + incr, pnext = pcur + incr;
    int stacksize = 3;

    if( start == end ||
       (array[start]->x == array[end]->x &&
        array[start]->y == array[end]->y) )
    {
        stack[0] = start;
        return 1;
    }

    stack[0] = pprev;
    stack[1] = pcur;
    stack[2] = pnext;

    end += incr; // make end = afterend

    if (by_y) {
        sign2 = -sign2;
    }

    while( pnext != end )
    {
        // check the angle p1,p2,p3
        _Tp cury = array[pcur]->y;
        _Tp nexty = array[pnext]->y;
        _Tp by = nexty - cury;

        // with by_y the walk direction is checked in x; by is still used for the angle
        _Tp step = by;
        if (by_y) {
            _Tp curx = array[pcur]->x;
            _Tp nextx = array[pnext]->x;
            step = nextx - curx;
        }

        if( CV_SIGN( step ) != nsign ) // does the next point go the wrong way along the walk?
        {
            Vec<_Tp, 2> a(array[pcur]->x - array[pprev]->x, cury - array[pprev]->y);
            Vec<_Tp, 2> b(array[pnext]->x - array[pcur]->x, by);
            if (std::is_floating_point<_Tp>::value)
            {
                a = normalize(a);
                b = normalize(b);
            }
            _DotTp convexity = (_DotTp)a[1]*b[0] - (_DotTp)a[0]*b[1]; // if >0 then convex angle

            if( CV_SIGN( convexity ) == sign2 && (a[0] != 0 || a[1] != 0) )
            {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext;
                stacksize++;
            }
            else
            {
                if( pprev == start )
                {
                    pcur = pnext;
                    stack[1] = pcur;
                    pnext += incr;
                    stack[2] = pnext;
                }
                else
                {
                    stack[stacksize-2] = pnext;
                    pcur = pprev;
                    pprev = stack[stacksize-4];
                    stacksize--;
                }
            }
        }
        else
        {
            pnext += incr;
            stack[stacksize-1] = pnext;
        }
    }

    return --stacksize;
}

namespace chull_sort
{

// int points that order exactly like the float coordinates.
// the sortable points are stored in buf.
static const Point* floatPointsToSortablePoints(const Point2f* points, int total, AutoBuffer<int>& buf)
{
    buf.allocate((size_t)total * 2);
    Point* sortable_points = (Point*)buf.data();
    for (int i = 0; i < total; ++i)
    {
        Cv32suf x, y;
        x.f = points[i].x;
        y.f = points[i].y;
        // treat -0.f (INT_MIN as int) specially - map to 0, same as +0.f
        sortable_points[i].x = x.i == INT_MIN ? 0 : CV_TOGGLE_FLT(x.i);
        sortable_points[i].y = y.i == INT_MIN ? 0 : CV_TOGGLE_FLT(y.i);
    }
    return sortable_points;
}

struct CHullRange
{
    int minX, maxX;
    int minY, maxY;
    int64 rangeX() const { return (int64)maxX - (int64)minX + 1; }
    int64 rangeY() const { return (int64)maxY - (int64)minY + 1; }
};

static CHullRange computeRange(const Point* data, int total)
{
    CV_DbgAssert(total > 0);

    int minX = data[0].x;
    int maxX = data[0].x;
    int minY = data[0].y;
    int maxY = data[0].y;
    for (int i = 1; i < total; ++i)
    {
        minX = std::min(minX, data[i].x);
        maxX = std::max(maxX, data[i].x);
        minY = std::min(minY, data[i].y);
        maxY = std::max(maxY, data[i].y);
    }

    return CHullRange{minX, maxX, minY, maxY};
}

static const int COUNTING_MAX_RANGE = 100000;   // ~1.6 MB of columns

// Counting sort by x that also prunes.
// Of the points sharing an x value only the lowest and the highest are kept, the others are not needed for the hull.
// out_points gets the kept points ordered by x, then by y, as pointers into data0; total is set to their count.
// Returns false, leaving the outputs untouched, if require_monotonic_indices is set and a non-consecutive duplicate of a kept point is found.
// With by_y x and y are swapped: the sort is by y, then by x.
template<bool by_y = false, typename _Tp>
static bool countingSortAndPrune(const Point* data,
                                 Point_<_Tp>* data0,
                                 const CHullRange& range,
                                 bool require_monotonic_indices,
                                 Point_<_Tp>** out_points,
                                 int& total,
                                 int& ind_miny,
                                 int& ind_maxy)
{
    struct XColumn { const Point* lo; const Point* hi; };

    const auto x = [](const Point* p) { return by_y ? p->y : p->x; };
    const auto y = [](const Point* p) { return by_y ? p->x : p->y; };
    const int minX = by_y ? range.minY : range.minX;
    const int64 rangeX64 = by_y ? range.rangeY() : range.rangeX();

    // 1) Check the x range
    CV_Assert(rangeX64 <= COUNTING_MAX_RANGE);
    const int rangeX = (int)rangeX64;

    // 2) Create one column per x value, storing pointers to its lowest and highest points in data.
    // having lo and hi near to each other in memory should induce better cache locality
    AutoBuffer<XColumn> columns(rangeX);
    std::fill_n(columns.data(), rangeX, XColumn{nullptr, nullptr});

    // 3) Fill columns
    for (int i = 0; i < total; ++i)
    {
        const int idx = x(&data[i]) - minX;
        const int cury = y(&data[i]);
        XColumn& col = columns[idx];

        if (col.lo == nullptr || cury < y(col.lo)) {
            col.lo = &data[i];
        }
        else if (require_monotonic_indices && cury == y(col.lo) && !(data[i-1] == data[i])) {
            return false; // duplicate point (not consecutive) && require_monotonic_indices -> fallback to radix sort or std::sort
        }

        if (col.hi == nullptr || cury > y(col.hi)) {
            col.hi = &data[i];
        }
        else if (require_monotonic_indices && cury == y(col.hi) && !(data[i-1] == data[i])) {
            return false; // duplicate point (not consecutive) && require_monotonic_indices -> fallback to radix sort or std::sort
        }
    }

    // 4) Rebuild output pointer array in sorted X order
    int out = 0;
    ind_miny = 0;
    ind_maxy = 0;
    int cur = 0;
    int miny = INT_MAX, maxy = INT_MIN; // y of ind_miny and ind_maxy
    for (int i = 0; i < rangeX; ++i)
    {
        const Point* pmin = columns[i].lo;
        if (pmin == nullptr)
            continue;

        const Point* pmax = columns[i].hi;
        CV_DbgAssert(pmax != nullptr && y(pmin) <= y(pmax)); // when filling columns either both pmax and pmin are set or neither.

        out_points[out++] = data0 + (pmin - data);
        cur = out - 1;

        int cury = y(pmin);
        if (miny > cury) {
            miny = cury;
            ind_miny = cur;
        }
        if (maxy < cury) {
            maxy = cury;
            ind_maxy = cur;
        }

        if (pmax != pmin) {
            out_points[out++] = data0 + (pmax - data);
            cur = out - 1;
            cury = y(pmax);
            if (maxy < cury) {
                maxy = cury;
                ind_maxy = cur;
            }
        }
    }

    total = out;
    return true;
}

static const int RADIX_BITS = 8; // 256 buckets per pass, 4 passes cover 32 bits
static const int RADIX_NBUCKETS = 1 << RADIX_BITS;
static const int RADIX_MAX_PASSES = 4;

// number of radix passes needed to sort keys in 0..range-1
static int radixPassesCount(int64 range)
{
    if (range <= 1)
        return 0;
    else if (range <= ((int64)1 << RADIX_BITS))
        return 1;                                   // up to 256 values
    else if (range <= ((int64)1 << (2 * RADIX_BITS)))
        return 2;                                   // up to 2^16 values
    else if (range <= ((int64)1 << (3 * RADIX_BITS)))
        return 3;                                   // up to 2^24 values
    else
        return 4;
}

// bucket of a coordinate value in the given pass
static int radixBucket(int value, int64 min_value, int passNr)
{
    const int shift = passNr * RADIX_BITS;        // which byte of the key this pass sorts by
    const int BUCKET_MASK = RADIX_NBUCKETS - 1;   // the lowest RADIX_BITS bits set
    const int64 key = value - min_value;
    return (int)((key >> shift) & BUCKET_MASK);
}

// One pass: copies the pointers, ordered by one 8-bit digit of y (or x).
// Returns false if the pass is skipped.
template<bool sort_by_y>
static bool radixPass(Point* const* src,
                      Point** dst,
                      int total,
                      const int* bucketSizes,
                      const CHullRange& range,
                      int passNr)
{
    const int64 min_value = sort_by_y ? range.minY : range.minX;
    const auto bucketOf = [=](const Point* p) {
        return radixBucket(sort_by_y ? p->y : p->x, min_value, passNr);
    };

    if (bucketSizes[bucketOf(src[0])] == total) {
        return false;
    }

    // start positions of buckets in dst
    int bucket_pos[RADIX_NBUCKETS];
    for (int b = 0, pos = 0; b < RADIX_NBUCKETS; ++b)
    {
        bucket_pos[b] = pos;
        pos += bucketSizes[b];
    }

    // scatter
    for (int i = 0; i < total; ++i)
    {
        int bucket = bucketOf(src[i]);
        int pos = bucket_pos[bucket];       // next free slot
        dst[pos] = src[i];
        bucket_pos[bucket] = pos + 1;       // the slot is taken now
    }
    return true;
}

// Stable radix sort by x, then by y. out_points get pointers into data0.
template<typename _Tp>
static void radixSort(const Point* data,
                      Point_<_Tp>* data0,
                      int total,
                      const CHullRange& range,
                      Point_<_Tp>** out_points,
                      int& ind_miny,
                      int& ind_maxy)
{
    constexpr bool is_float = std::is_same<_Tp, float>::value;

    // for floats both pass buffers are in scratch_points: out_points can't point into data
    AutoBuffer<Point*> scratch_points(is_float ? (size_t)total * 2 : (size_t)total);
    Point** src;
    Point** dst;
    if constexpr (is_float)
    {
        src = scratch_points.data();
        dst = src + total;
    }
    else
    {
        CV_UNUSED(data0);
        src = out_points;
        dst = scratch_points.data();
    }

    // need this initialization here because for floats data is not the array the caller's pointers refer to,
    // it is CV_TOGGLE_FLT mapping.
    for (int i = 0; i < total; ++i)
    {
        src[i] = const_cast<Point*>(&data[i]);
    }

    const int passesY = radixPassesCount(range.rangeY());
    const int passesX = radixPassesCount(range.rangeX());

    // how many points fall into each bucket, per pass
    int bucketSizesY[RADIX_MAX_PASSES][RADIX_NBUCKETS] = {};
    int bucketSizesX[RADIX_MAX_PASSES][RADIX_NBUCKETS] = {};
    for (int i = 0; i < total; ++i)
    {
        for (int p = 0; p < passesY; ++p)
            bucketSizesY[p][radixBucket(data[i].y, range.minY, p)]++;
        for (int p = 0; p < passesX; ++p)
            bucketSizesX[p][radixBucket(data[i].x, range.minX, p)]++;
    }

    // sort by y, then by x
    for (int passNr = 0; passNr < passesY; ++passNr)
    {
        if (radixPass<true /* sort_by_y */>(src, dst, total, bucketSizesY[passNr], range, passNr)) {
            std::swap(src, dst);
        }
    }

    for (int passNr = 0; passNr < passesX; ++passNr)
    {
        if (radixPass<false /* sort_by_y */>(src, dst, total, bucketSizesX[passNr], range, passNr)) {
            std::swap(src, dst);
        }
    }

    // src is the array the last pass wrote to. Copy the result to out_points, as pointers into data0
    if constexpr (is_float)
    {
        for (int i = 0; i < total; ++i)
            out_points[i] = data0 + (src[i] - data);
    }
    else if (src != out_points)
    {
        std::copy(src, src + total, out_points);
    }

    // find the lowest and the highest points
    ind_miny = 0;
    ind_maxy = 0;
    for (int i = 1; i < total; ++i)
    {
        int y = src[i]->y;
        if (src[ind_miny]->y > y)
            ind_miny = i;
        if (src[ind_maxy]->y < y)
            ind_maxy = i;
    }
}

template<typename _Tp>
struct CHullCmpPoints
{
    bool operator()(const Point_<_Tp>* p1, const Point_<_Tp>* p2) const
    {
        if( p1->x != p2->x )
            return p1->x < p2->x;
        if( p1->y != p2->y )
            return p1->y < p2->y;
        return p1 < p2;
    }
};

// Sorts the pointers with std::sort, by x then by y, and finds the points with min and max y.
template<typename _Tp>
static CV_ALWAYS_INLINE void stdSortPoints(Point_<_Tp>* data0,
                                           Point_<_Tp>** pointer,
                                           int total,
                                           int& miny_ind,
                                           int& maxy_ind)
{
    for( int i = 0; i < total; i++ )
        pointer[i] = &data0[i];

    std::sort(pointer, pointer + total, CHullCmpPoints<_Tp>());
    for( int i = 1; i < total; i++ )
    {
        _Tp y = pointer[i]->y;
        if( pointer[miny_ind]->y > y )
            miny_ind = i;
        if( pointer[maxy_ind]->y < y )
            maxy_ind = i;
    }
}

// Sorts the pointers and finds the points with min and max y. Picks the sort by the data.
// Returns true if the sort is by y, then by x. miny_ind and maxy_ind are then the points with min and max x.
template<typename _Tp>
static bool sortPoints(Point_<_Tp>* data0,
                       bool require_monotonic_indices,
                       Point_<_Tp>** pointer,
                       int& total,
                       int& miny_ind,
                       int& maxy_ind)
{
    constexpr bool is_float = std::is_same<_Tp, float>::value;

    // counting sort if range <= COUNTING_MAX_RANGE and range / total <= COUNTING_MAX_SPARSITY,
    // else radix sort if total >= (RADIX_MIN_TOTAL * radix pass count),
    // else std::sort
    const int COUNTING_MAX_SPARSITY = 1;
    const int RADIX_MIN_TOTAL = 16; // per radix pass

    // float points mostly need 4 + 4 radix passes; fewer points go to std::sort without the conversion
    if( is_float && total < RADIX_MIN_TOTAL * 8 )
    {
        stdSortPoints(data0, pointer, total, miny_ind, maxy_ind);
        return false;
    }

    AutoBuffer<int> _sortable_points_buffer;
    const Point* sortable_points;
    if constexpr (is_float)
        sortable_points = floatPointsToSortablePoints(data0, total, _sortable_points_buffer);
    else
        sortable_points = data0;
    const CHullRange range = computeRange(sortable_points, total);

    int64 counting_range = std::min(range.rangeY(), range.rangeX());
    bool use_counting = counting_range <= (int64)COUNTING_MAX_SPARSITY * total;
    if( use_counting && counting_range <= COUNTING_MAX_RANGE )
    {
        bool by_y = range.rangeY() < range.rangeX();
        bool sorted = by_y ?
            countingSortAndPrune<true>(sortable_points, data0, range, require_monotonic_indices, pointer, total, miny_ind, maxy_ind) :
            countingSortAndPrune<false>(sortable_points, data0, range, require_monotonic_indices, pointer, total, miny_ind, maxy_ind);
        if( sorted )
            return by_y;
    }

    int passes_count = radixPassesCount(range.rangeY()) + radixPassesCount(range.rangeX());
    bool use_radix = total >= RADIX_MIN_TOTAL * passes_count;
    if( use_radix )
    {
        radixSort(sortable_points, data0, total, range, pointer, miny_ind, maxy_ind);
        return false;
    }

    stdSortPoints(data0, pointer, total, miny_ind, maxy_ind);
    return false;
}

} // namespace chull_sort

template<typename _Tp, typename _DotTp>
static int convexHull_( Point_<_Tp>* data0, int total, int* hullbuf, bool clockwise, bool returnPoints )
{
    int i, nout = 0;
    int miny_ind = 0, maxy_ind = 0; // with by_y: min and max x

    AutoBuffer<Point_<_Tp>*> _pointer(total);
    AutoBuffer<int> _stack(total + 2);
    Point_<_Tp>** pointer = _pointer.data();
    int* stack = _stack.data();

    // sort the point set by x or by y, find min and max of the other coordinate
    bool by_y = chull_sort::sortPoints(data0, !returnPoints,
                                       pointer, total, miny_ind, maxy_ind);

    if( pointer[0]->x == pointer[total-1]->x &&
        pointer[0]->y == pointer[total-1]->y )
    {
        hullbuf[nout++] = 0;
    }
    else
    {
        // upper half (with by_y: upper and lower mean right and left)
        int *tl_stack = stack;
        int tl_count = Sklansky_<_Tp, _DotTp>( pointer, 0, maxy_ind, tl_stack, -1, 1, by_y);
        int *tr_stack = stack + tl_count;
        int tr_count = Sklansky_<_Tp, _DotTp>( pointer, total-1, maxy_ind, tr_stack, -1, -1, by_y);

        // gather upper part of convex hull to output
        if( clockwise == by_y )
        {
            std::swap( tl_stack, tr_stack );
            std::swap( tl_count, tr_count );
        }

        for( i = 0; i < tl_count-1; i++ )
            hullbuf[nout++] = tl_stack[i];
        for( i = tr_count - 1; i > 0; i-- )
            hullbuf[nout++] = tr_stack[i];
        int stop_idx = tr_count > 2 ? tr_stack[1] : tl_count > 2 ? tl_stack[tl_count - 2] : -1;

        // lower half
        int *bl_stack = stack;
        int bl_count = Sklansky_<_Tp, _DotTp>( pointer, 0, miny_ind, bl_stack, 1, -1, by_y);
        int *br_stack = stack + bl_count;
        int br_count = Sklansky_<_Tp, _DotTp>( pointer, total-1, miny_ind, br_stack, 1, 1, by_y);

        if( clockwise != by_y )
        {
            std::swap( bl_stack, br_stack );
            std::swap( bl_count, br_count );
        }

        if( stop_idx >= 0 )
        {
            int check_idx = bl_count > 2 ? bl_stack[1] :
            bl_count + br_count > 2 ? br_stack[2-bl_count] : -1;
            if( check_idx == stop_idx || (check_idx >= 0 &&
                                          pointer[check_idx]->x == pointer[stop_idx]->x &&
                                          pointer[check_idx]->y == pointer[stop_idx]->y) )
            {
                // if all the points lie on the same line, then
                // the bottom part of the convex hull is the mirrored top part
                // (except the exteme points).
                bl_count = MIN( bl_count, 2 );
                br_count = MIN( br_count, 2 );
            }
        }

        for( i = 0; i < bl_count-1; i++ )
            hullbuf[nout++] = bl_stack[i];
        for( i = br_count-1; i > 0; i-- )
            hullbuf[nout++] = br_stack[i];

        if (!returnPoints)
        {
            // Try keep monotonous indices in case of self-intersection.
            for (i = 0; i < nout; ++i)
            {
                auto prev = pointer[hullbuf[(i == 0 ? nout : i) - 1]];
                auto next = pointer[hullbuf[(i + 1) % nout]];
                auto cur = pointer[hullbuf[i]];
                if ((prev < cur && cur < next) || (prev > cur && cur > next))
                {
                    continue;
                }
                for (int j = hullbuf[i] + 1; j < total; ++j)
                {
                    cur = pointer[j];
                    if (*pointer[hullbuf[i]] == *cur)
                    {
                        if ((prev < cur && cur < next) || (prev > cur && cur > next))
                        {
                            hullbuf[i] = j;
                            break;
                        }
                    }
                    else
                        break;
                }
            }

        }
        for (i = 0; i < nout; ++i)
        {
            hullbuf[i] = int(pointer[hullbuf[i]] - data0);
        }

        if( by_y )
        {
            // start from the same vertex as in x order
            const auto less = [data0](int a, int b) {
                return chull_sort::CHullCmpPoints<_Tp>()(&data0[a], &data0[b]);
            };
            int* first = clockwise ? std::min_element(hullbuf, hullbuf + nout, less)
                                   : std::max_element(hullbuf, hullbuf + nout, less);
            std::rotate(hullbuf, first, hullbuf + nout);
        }

        // try to make the convex hull indices form
        // an ascending or descending sequence by the cyclic
        // shift of the output sequence.
        if( nout >= 3 )
        {
            int min_idx = 0, max_idx = 0, lt = 0;
            for( i = 1; i < nout; i++ )
            {
                int idx = hullbuf[i];
                lt += hullbuf[i-1] < idx;
                if( lt > 1 && lt <= i-2 )
                    break;
                if( idx < hullbuf[min_idx] )
                    min_idx = i;
                if( idx > hullbuf[max_idx] )
                    max_idx = i;
            }
            int mmdist = std::abs(max_idx - min_idx);
            if( (mmdist == 1 || mmdist == nout-1) && (lt <= 1 || lt >= nout-2) )
            {
                int ascending = (max_idx + 1) % nout == min_idx;
                int i0 = ascending ? min_idx : max_idx, j = i0;
                if( i0 > 0 )
                {
                    for( i = 0; i < nout; i++ )
                    {
                        int curr_idx = stack[i] = hullbuf[j];
                        int next_j = j+1 < nout ? j+1 : 0;
                        int next_idx = hullbuf[next_j];
                        if( i < nout-1 && (ascending != (curr_idx < next_idx)) )
                            break;
                        j = next_j;
                    }
                    if( i == nout )
                        memcpy(hullbuf, stack, nout*sizeof(hullbuf[0]));
                }
            }
        }
    }

    return nout;
}


void convexHull( InputArray _points, OutputArray _hull, bool clockwise, bool returnPoints )
{
    CV_INSTRUMENT_REGION();

    CV_Assert(_points.getObj() != _hull.getObj());
    Mat points = _points.getMat();
    int total = points.checkVector(2), depth = points.depth(), nout = 0;
    CV_Assert(total >= 0 && (depth == CV_32F || depth == CV_32S));

    if( total == 0 )
    {
        _hull.release();
        return;
    }

    returnPoints = !_hull.fixedType() ? returnPoints : _hull.type() != CV_32S;

    bool is_float = depth == CV_32F;
    AutoBuffer<int> _hullbuf(total);
    int* hullbuf = _hullbuf.data();

    CV_Assert(points.isContinuous());

    if( !is_float )
        nout = convexHull_<int, int64>(points.ptr<Point>(), total, hullbuf, clockwise, returnPoints);
    else
        nout = convexHull_<float, double>(points.ptr<Point2f>(), total, hullbuf, clockwise, returnPoints);

    if( !returnPoints )
        Mat(nout, 1, CV_32S, hullbuf).copyTo(_hull);
    else
    {
        _hull.create(nout, 1, CV_MAKETYPE(depth, 2));
        Mat hull = _hull.getMat();
        if( !is_float )
        {
            const Point* data0 = points.ptr<Point>();
            size_t step = !hull.isContinuous() ? hull.step[0] : sizeof(Point);
            for( int i = 0; i < nout; i++ )
                *(Point*)(hull.ptr() + i*step) = data0[hullbuf[i]];
        }
        else
        {
            const Point2f* data0 = points.ptr<Point2f>();
            size_t step = !hull.isContinuous() ? hull.step[0] : sizeof(Point2f);
            for( int i = 0; i < nout; i++ )
                *(Point2f*)(hull.ptr() + i*step) = data0[hullbuf[i]];
        }
    }
}


void convexityDefects( InputArray _points, InputArray _hull, OutputArray _defects )
{
    CV_INSTRUMENT_REGION();

    Mat points = _points.getMat();
    int i, j = 0, npoints = points.checkVector(2, CV_32S);
    CV_Assert( npoints >= 0 );

    if( npoints <= 3 )
    {
        _defects.release();
        return;
    }

    Mat hull = _hull.getMat();
    int hpoints = hull.checkVector(1, CV_32S);
    CV_Assert( hpoints > 0 );

    const Point* ptr = points.ptr<Point>();
    const int* hptr = hull.ptr<int>();
    std::vector<Vec4i> defects;
    if ( hpoints < 3 ) //if hull consists of one or two points, contour is always convex
    {
        _defects.release();
        return;
    }

    // 1. recognize co-orientation of the contour and its hull
    bool rev_orientation = ((hptr[1] > hptr[0]) + (hptr[2] > hptr[1]) + (hptr[0] > hptr[2])) != 2;

    // 2. cycle through points and hull, compute defects
    int hcurr = hptr[rev_orientation ? 0 : hpoints-1];
    CV_Assert( 0 <= hcurr && hcurr < npoints );

    int increasing_idx = -1;

    for( i = 0; i < hpoints; i++ )
    {
        int hnext = hptr[rev_orientation ? hpoints - i - 1 : i];
        CV_Assert( 0 <= hnext && hnext < npoints );

        Point pt0 = ptr[hcurr], pt1 = ptr[hnext];
        if( increasing_idx < 0 )
            increasing_idx = !(hcurr < hnext);
        else if( increasing_idx != (hcurr < hnext))
        {
            CV_Error(Error::StsBadArg,
            "The convex hull indices are not monotonous, which can be in the case when the input contour contains self-intersections");
        }

        double dx0 = pt1.x - pt0.x;
        double dy0 = pt1.y - pt0.y;
        double scale = dx0 == 0 && dy0 == 0 ? 0. : 1./std::sqrt(dx0*dx0 + dy0*dy0);

        int defect_deepest_point = -1;
        double defect_depth = 0;
        bool is_defect = false;
        j=hcurr;
        for(;;)
        {
            // go through points to achieve next hull point
            j++;
            j &= j >= npoints ? 0 : -1;
            if( j == hnext )
                break;

            // compute distance from current point to hull edge
            double dx = ptr[j].x - pt0.x;
            double dy = ptr[j].y - pt0.y;
            double dist = fabs(-dy0*dx + dx0*dy) * scale;

            if( dist > defect_depth )
            {
                defect_depth = dist;
                defect_deepest_point = j;
                is_defect = true;
            }
        }

        if( is_defect )
        {
            int idepth = cvRound(defect_depth*256);
            defects.push_back(Vec4i(hcurr, hnext, defect_deepest_point, idepth));
        }

        hcurr = hnext;
    }

    Mat(defects).copyTo(_defects);
}


template<typename _Tp, typename _DotTp>
static bool isContourConvex_( const Point_<_Tp>* p, int n )
{
    Point_<_Tp> prev_pt = p[(n-2+n) % n];
    Point_<_Tp> cur_pt = p[n-1];

    _DotTp dx0 = (_DotTp)cur_pt.x - prev_pt.x;
    _DotTp dy0 = (_DotTp)cur_pt.y - prev_pt.y;
    int orientation = 0;

    for( int i = 0; i < n; i++ )
    {
        prev_pt = cur_pt;
        cur_pt = p[i];

        _DotTp dx = (_DotTp)cur_pt.x - prev_pt.x;
        _DotTp dy = (_DotTp)cur_pt.y - prev_pt.y;
        _DotTp dxdy0 = dx * dy0;
        _DotTp dydx0 = dy * dx0;

        // find orientation
        // orient = -dy0 * dx + dx0 * dy;
        // orientation |= (orient > 0) ? 1 : 2;
        orientation |= (dydx0 > dxdy0) ? 1 : ((dydx0 < dxdy0) ? 2 : 3);
        if( orientation == 3 )
            return false;

        dx0 = dx;
        dy0 = dy;
    }

    return true;
}


bool isContourConvex( InputArray _contour )
{
    Mat contour = _contour.getMat();
    int total = contour.checkVector(2), depth = contour.depth();
    CV_Assert(total >= 0 && (depth == CV_32F || depth == CV_32S));

    if( total == 0 )
        return false;

    return depth == CV_32S ?
    isContourConvex_<int, int64>(contour.ptr<Point>(), total ) :
    isContourConvex_<float, double>(contour.ptr<Point2f>(), total );
}

}
