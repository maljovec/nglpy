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
// gcov counts the implicit copy constructor, which nothing calls, on this line
struct Adjacency // GCOVR_EXCL_LINE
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

// Lists each undirected input edge under both endpoints. Each row is sorted
// and holds every neighbor once, without the point itself, however often and
// in whichever orientation the input repeats an edge: a repeated candidate
// would otherwise block its own edge from the region's boundary
inline Adjacency from_edges(const int64_t *edges, int64_t numEdges,
                            int64_t numPoints)
{
  std::vector<int64_t> offsets(numPoints + 1, 0);
  for (int64_t e = 0; e < numEdges; e++)
  {
    offsets[edges[2 * e] + 1]++;
    offsets[edges[(2 * e) + 1] + 1]++;
  }
  for (int64_t i = 0; i < numPoints; i++)
  {
    offsets[i + 1] += offsets[i];
  }

  std::vector<int64_t> indices(offsets[numPoints]);
  std::vector<int64_t> next(offsets.begin(), offsets.end() - 1);
  for (int64_t e = 0; e < numEdges; e++)
  {
    const int64_t a = edges[2 * e];
    const int64_t b = edges[(2 * e) + 1];
    indices[next[a]++] = b;
    indices[next[b]++] = a;
  }

  // Sort and deduplicate each row in place, then pack the rows together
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

// Merges directed neighbor lists into a symmetric adjacency whose rows are
// sorted and free of repeats
inline Adjacency symmetrize(const std::vector<std::vector<int64_t>> &directed)
{
  const auto numPoints = static_cast<int64_t>(directed.size());
  std::vector<std::vector<int64_t>> rows(directed);
  for (int64_t i = 0; i < numPoints; i++)
  {
    for (const int64_t j : directed[i])
    {
      rows[j].push_back(i);
    }
  }

  Adjacency result;
  result.offsets.assign(numPoints + 1, 0);
  for (int64_t i = 0; i < numPoints; i++)
  {
    std::sort(rows[i].begin(), rows[i].end());
    rows[i].erase(std::unique(rows[i].begin(), rows[i].end()), rows[i].end());
    result.offsets[i + 1] =
        result.offsets[i] + static_cast<int64_t>(rows[i].size());
  }
  result.indices.reserve(result.offsets[numPoints]);
  for (const auto &row : rows)
  {
    result.indices.insert(result.indices.end(), row.begin(), row.end());
  }
  return result;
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
  static constexpr bool openRegion = false;
  T margin(const Edge<T> & /*edge*/, const T * /*r*/) const { return 1; }
};

// The lune-based beta-skeleton: beta = 1 is the Gabriel graph and beta = 2
// the relative neighborhood graph
template <typename T>
struct BetaSkeleton
{
  static constexpr bool prunes = true;
  T beta;
  // Whether points exactly on the region's boundary leave the edge in place
  // (open, as in Correa & Lindstrom 2011) or block it (closed, the default)
  bool openRegion;
  // The norm of the balls whose intersection is the region (dissertation
  // section 7.1); p = 2 is the classic beta-skeleton
  T p;

  // NGL stored beta as a float, and the graphs depend on that rounding
  explicit BetaSkeleton(T beta, bool openRegion = false, T p = 2)
      : beta(static_cast<T>(static_cast<float>(beta))), openRegion(openRegion),
        p(p)
  {
  }

  T margin(const Edge<T> &e, const T *r) const
  {
    if (p != 2)
    {
      return profileMargin(e, r);
    }
    if (beta < 1.0)
    {
      return circleMargin(e, r);
    }
    return luneMargin(e, r);
  }

private:
  // The region of any p, reduced to one dimension as in dissertation section
  // 7.3.1: it is symmetric around the edge, so compare r's L2 distance from
  // the edge with the region's half-width where r projects onto the edge. The
  // margin is in squared lengths, like the others.
  T profileMargin(const Edge<T> &e, const T *r) const
  {
    T rDotQ = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      rDotQ += (r[d] - e.p[d]) * (e.q[d] - e.p[d]);
    }
    const T t = rDotQ / e.len2;
    T away2 = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      const T projection = e.along(t, d);
      away2 += (r[d] - projection) * (r[d] - projection);
    }

    // How far r projects from the midpoint, in half-lengths of the edge; the
    // region lies strictly between the endpoints for every beta and p
    const T u = std::abs((2 * t) - 1);
    if (u >= 1)
    {
      const T beyond2 = (u - 1) * (u - 1) * e.radius2;
      return away2 + beyond2;
    }
    const T halfWidth = profile(u);
    return away2 - (halfWidth * halfWidth * e.radius2);
  }

  // The region's half-width at u, in half-lengths of the edge (dissertation
  // Eqs. 7.8 and 7.9), written as r (1 - (x / r)^p)^(1 / p) so that large p
  // can't overflow and p = infinity needs no special case
  [[nodiscard]] T profile(T u) const
  {
    if (beta >= 1)
    {
      // A p-ball of radius beta centered beta - 1 beyond the midpoint, on the
      // far side from the nearer endpoint
      const T fromCenter = u + beta - 1;
      return beta * root(1 - std::pow(fromCenter / beta, p));
    }
    // A p-ball of radius 1 / beta through both endpoints, centered away from
    // the edge; the region is what lies between the edge and its far side
    const T radius = 1 / beta;
    const T center = radius * root(1 - std::pow(beta, p));
    return std::max(T(0),
                    (radius * root(1 - std::pow(u / radius, p))) - center);
  }

  // The p-th root, of a value that rounding may push just below zero
  [[nodiscard]] T root(T x) const { return std::pow(std::max(T(0), x), 1 / p); }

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
// point i to point j. Points on the boundary block the edge unless the region
// is open.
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
    const T margin = test.margin(edge, points[blockers[b]]);
    if (test.openRegion ? margin < -tolerance : margin <= tolerance)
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
