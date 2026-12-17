/******************************************************************************
 * Software License Agreement (BSD License)                                   *
 *                                                                            *
 * The empty region tests below follow the NGL library,                       *
 * Copyright 2012 Carlos D. Correa (info@ngraph.org), BSD licensed.           *
 *                                                                            *
 * See the LICENSE file for the full license text.                            *
 ******************************************************************************/

// Builds neighborhood graphs by pruning candidate edges.
//
// Every point i starts with a list of candidate neighbors (usually its k
// nearest neighbors, or every point). An edge (i, j) survives when no other
// candidate of i lies inside the edge's empty region. The region's shape is
// set by a small test type whose margin() is <= 0 for points inside it.
#ifndef NGLPY_PRUNING_HPP
#define NGLPY_PRUNING_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace nglpy
{

// A read-only, row-major view of count points with dims coordinates each
template <typename T>
struct Points
{
  const T *data;
  int64_t count;
  int64_t dims;

  const T *operator[](int64_t i) const { return data + (i * dims); }
};

// Compressed sparse rows: the neighbors of point i are
// indices[offsets[i]] up to (not including) indices[offsets[i + 1]]
struct Adjacency
{
  std::vector<int64_t> offsets;
  std::vector<int64_t> indices;

  [[nodiscard]] int64_t size(int64_t i) const
  {
    return offsets[i + 1] - offsets[i];
  }
  [[nodiscard]] const int64_t *begin(int64_t i) const
  {
    return indices.data() + offsets[i];
  }
};

// Points each thread claims at a time in parallel loops; rows take
// uneven time, so small chunks balance the load
constexpr int64_t pointsPerChunk = 64;

// Sorts each row of a CSR layout in parallel, drops repeats and the row's own
// point, and packs the rows together. Rows may be filled in any order, so the
// parallel loops that fill them don't change the result.
inline Adjacency pack_rows(const std::vector<int64_t> &offsets,
                           std::vector<int64_t> &indices)
{
  const auto numPoints = static_cast<int64_t>(offsets.size()) - 1;
  std::vector<int64_t> sizes(numPoints);
#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < numPoints; i++)
  {
    auto *first = indices.data() + offsets[i];
    auto *last = indices.data() + offsets[i + 1];
    std::sort(first, last);
    last = std::unique(first, last);
    last = std::remove(first, last, i);
    sizes[i] = last - first;
  }

  Adjacency result;
  result.offsets.assign(numPoints + 1, 0);
  for (int64_t i = 0; i < numPoints; i++)
  {
    result.offsets[i + 1] = result.offsets[i] + sizes[i];
  }
  result.indices.resize(result.offsets[numPoints]);
#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < numPoints; i++)
  {
    std::copy(indices.begin() + offsets[i],
              indices.begin() + offsets[i] + sizes[i],
              result.indices.begin() + result.offsets[i]);
  }
  return result;
}

// Turns row lengths into row starts
inline void prefix_sum(std::vector<int64_t> &offsets)
{
  for (size_t i = 1; i < offsets.size(); i++)
  {
    offsets[i] += offsets[i - 1];
  }
}

// Lists each undirected input edge under both endpoints. Each row is sorted
// and holds every neighbor once, without the point itself, however often and
// in whichever orientation the input repeats an edge: a repeated candidate
// would otherwise block its own edge from the region's boundary
inline Adjacency from_edges(const int64_t *edges, int64_t numEdges,
                            int64_t numPoints)
{
  std::vector<int64_t> offsets(numPoints + 1, 0);
#pragma omp parallel for
  for (int64_t e = 0; e < numEdges; e++)
  {
#pragma omp atomic
    offsets[edges[2 * e] + 1]++;
#pragma omp atomic
    offsets[edges[(2 * e) + 1] + 1]++;
  }
  prefix_sum(offsets);

  std::vector<int64_t> indices(offsets[numPoints]);
  std::vector<int64_t> next(offsets.begin(), offsets.end() - 1);
#pragma omp parallel for
  for (int64_t e = 0; e < numEdges; e++)
  {
    const int64_t a = edges[2 * e];
    const int64_t b = edges[(2 * e) + 1];
    int64_t slotA = 0;
    int64_t slotB = 0;
#pragma omp atomic capture
    slotA = next[a]++;
#pragma omp atomic capture
    slotB = next[b]++;
    indices[slotA] = b;
    indices[slotB] = a;
  }
  return pack_rows(offsets, indices);
}

// Merges directed neighbor lists into a symmetric adjacency whose rows are
// sorted and free of repeats
inline Adjacency symmetrize(const std::vector<std::vector<int64_t>> &directed)
{
  const auto numPoints = static_cast<int64_t>(directed.size());

  // Each row holds the point's own list followed by every point listing it
  std::vector<int64_t> offsets(numPoints + 1, 0);
#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < numPoints; i++)
  {
#pragma omp atomic
    offsets[i + 1] += static_cast<int64_t>(directed[i].size());
    for (const int64_t j : directed[i])
    {
#pragma omp atomic
      offsets[j + 1]++;
    }
  }
  prefix_sum(offsets);

  std::vector<int64_t> indices(offsets[numPoints]);
  std::vector<int64_t> next(numPoints);
  for (int64_t i = 0; i < numPoints; i++)
  {
    next[i] = offsets[i] + static_cast<int64_t>(directed[i].size());
  }
#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < numPoints; i++)
  {
    std::copy(directed[i].begin(), directed[i].end(),
              indices.begin() + offsets[i]);
    for (const int64_t j : directed[i])
    {
      int64_t slot = 0;
#pragma omp atomic capture
      slot = next[j]++;
      indices[slot] = i;
    }
  }
  return pack_rows(offsets, indices);
}

template <typename T>
T distance2(const T *a, const T *b, int64_t dims)
{
  T sum = 0;
  for (int64_t d = 0; d < dims; d++)
  {
    sum += (a[d] - b[d]) * (a[d] - b[d]);
  }
  return sum;
}

// The edge from p to q, with the quantities every test needs
template <typename T>
struct Edge
{
  const T *p;
  const T *q;
  int64_t dims;
  T len2;
  T radius2;

  Edge(const T *p, const T *q, int64_t dims)
      : p(p), q(q), dims(dims), len2(distance2(p, q, dims)), radius2(len2 / 4)
  {
  }

  // The point a fraction t of the way from p to q, in dimension d
  [[nodiscard]] T along(T t, int64_t d) const
  {
    return ((1 - t) * p[d]) + (t * q[d]);
  }
};

// Keeps every candidate edge, for graphs given up front
template <typename T>
struct KeepAll
{
  static constexpr bool prunes = false;
  T margin(const Edge<T> & /*edge*/, const T * /*r*/) const { return 1; }
};

// The lune-based beta-skeleton: beta = 1 is the Gabriel graph and beta = 2
// the relative neighborhood graph
template <typename T>
struct BetaSkeleton
{
  static constexpr bool prunes = true;
  T beta;

  // NGL stored beta as a float, and the graphs depend on that rounding
  explicit BetaSkeleton(T beta) : beta(static_cast<T>(static_cast<float>(beta)))
  {
  }

  T margin(const Edge<T> &e, const T *r) const
  {
    if (beta < 1.0)
    {
      return circleMargin(e, r);
    }
    return luneMargin(e, r);
  }

private:
  // For beta < 1 the region is the intersection of two large circles through
  // p and q, so measure r against the circle on r's side of the edge
  T circleMargin(const Edge<T> &e, const T *r) const
  {
    T r2 = e.radius2 / (beta * beta);
    T delta = std::sqrt(r2 - e.radius2);

    T rDotQ = 0;
    T qDotQ = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      rDotQ += (r[d] - e.p[d]) * (e.q[d] - e.p[d]);
      qDotQ += (e.q[d] - e.p[d]) * (e.q[d] - e.p[d]);
    }
    T t = rDotQ / qDotQ;

    // Split r's offset from p into a part along the edge and a part away
    // from it
    constexpr T half = 0.5;
    T toProjection2 = 0;
    T alongFromMid2 = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      T projection = e.along(t, d);
      T midpoint = e.along(half, d);
      toProjection2 += (r[d] - projection) * (r[d] - projection);
      alongFromMid2 += (projection - midpoint) * (projection - midpoint);
    }
    T away = std::sqrt(toProjection2) + delta;
    T distance2ToCenter = alongFromMid2 + (away * away);
    return distance2ToCenter - r2;
  }

  // For beta >= 1 the region is the intersection of two circles centered on
  // the edge
  T luneMargin(const Edge<T> &e, const T *r) const
  {
    T r2 = e.radius2 * beta * beta;
    // The two circles are centered beta / 2 of the way in from each end
    const T inset = beta / 2;
    T d1 = 0;
    T d2 = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      T c1 = e.along(inset, d);
      T c2 = e.along(1 - inset, d);
      d1 += (r[d] - c1) * (r[d] - c1);
      d2 += (r[d] - c2) * (r[d] - c2);
    }
    return std::max(d2 - r2, d1 - r2);
  }
};

// How close to zero, relative to the edge's squared length, a margin must be
// for its point to count as on the region's boundary. Margins are squared
// lengths, so their rounding error grows with the edge; a fixed epsilon let
// rounding decide boundary cases, such as the diagonals of a scaled or
// rotated square
template <typename T>
constexpr T boundaryTolerance = static_cast<T>(1e-9);

// True when no candidate in blockers lies inside the region of the edge from
// point i to point j. Points on the boundary block the edge.
template <typename T, typename Test>
bool regionIsEmpty(const Test &test, const Edge<T> &edge,
                   const Points<T> &points, int64_t i, int64_t skip,
                   const int64_t *blockers, int64_t numBlockers)
{
  T tolerance = boundaryTolerance<T> * edge.len2;
  for (int64_t b = 0; b < numBlockers; b++)
  {
    if (b == skip || blockers[b] == i)
    {
      continue;
    }
    if (test.margin(edge, points[blockers[b]]) <= tolerance)
    {
      return false;
    }
  }
  return true;
}

// Strict pruning: each candidate edge is tested against all of i's other
// candidates
template <typename T, typename Test>
std::vector<int64_t> pruneStrict(const Test &test, const Points<T> &points,
                                 int64_t i, const int64_t *candidates,
                                 int64_t numCandidates)
{
  std::vector<int64_t> kept;
  for (int64_t k = 0; k < numCandidates; k++)
  {
    const int64_t j = candidates[k];
    if (j == i)
    {
      continue;
    }
    const Edge<T> edge(points[i], points[j], points.dims);
    if (edge.len2 == 0)
    {
      continue;
    }
    if (!Test::prunes ||
        regionIsEmpty(test, edge, points, i, k, candidates, numCandidates))
    {
      kept.push_back(j);
    }
  }
  return kept;
}

// Relaxed pruning: candidates are visited nearest first, and each edge is
// tested only against the neighbors already kept
template <typename T, typename Test>
std::vector<int64_t> pruneRelaxed(const Test &test, const Points<T> &points,
                                  int64_t i, const int64_t *candidates,
                                  int64_t numCandidates)
{
  std::vector<std::pair<T, int64_t>> nearest(numCandidates);
  for (int64_t k = 0; k < numCandidates; k++)
  {
    nearest[k] = {
        distance2(points[i], points[candidates[k]], points.dims),
        candidates[k],
    };
  }
  std::sort(nearest.begin(), nearest.end());

  std::vector<int64_t> kept;
  for (const auto &candidate : nearest)
  {
    const int64_t j = candidate.second;
    if (j == i)
    {
      continue;
    }
    const Edge<T> edge(points[i], points[j], points.dims);
    if (edge.len2 == 0)
    {
      continue;
    }
    if (!Test::prunes || regionIsEmpty(test, edge, points, i, -1, kept.data(),
                                       static_cast<int64_t>(kept.size())))
    {
      kept.push_back(j);
    }
  }
  return kept;
}

// Prunes every point's candidates in parallel (with OpenMP) and returns the
// symmetric graph. Without candidates, every point is a candidate of every
// other.
template <typename T, typename Test>
Adjacency prune(const Test &test, const Points<T> &points,
                const Adjacency *candidates, bool relaxed)
{
  std::vector<int64_t> everyPoint;
  if (!candidates)
  {
    for (int64_t i = 0; i < points.count; i++)
    {
      everyPoint.push_back(i);
    }
  }

  std::vector<std::vector<int64_t>> kept(points.count);

#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < points.count; i++)
  {
    const int64_t *list = candidates ? candidates->begin(i) : everyPoint.data();
    const int64_t size = candidates ? candidates->size(i) : points.count;
    kept[i] = relaxed ? pruneRelaxed(test, points, i, list, size)
                      : pruneStrict(test, points, i, list, size);
  }
  return symmetrize(kept);
}

} // namespace nglpy

#endif
