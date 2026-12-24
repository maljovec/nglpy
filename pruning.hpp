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
#include <tuple>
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

// A copy of size coordinates multiplied by the power of two that brings the
// largest magnitude into [0.5, 1). The graphs compare squared lengths, which
// underflow or overflow for coordinates beyond about 1e-150 or 1e150, so the
// graph would otherwise depend on the data's scale; multiplying by a power of
// two is exact, so data at ordinary scales gets the same graph bit for bit
// (#116)
template <typename T>
std::vector<T> rescaled(const T *data, int64_t size)
{
  T largest = 0;
  for (int64_t i = 0; i < size; i++)
  {
    largest = std::max(largest, std::abs(data[i]));
  }
  int exponent = 0;
  std::frexp(largest, &exponent);
  std::vector<T> result(data, data + size);
  for (T &x : result)
  {
    x = std::ldexp(x, -exponent);
  }
  return result;
}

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
  // 1 / len2, so the region tests, which run many times per edge, multiply
  // instead of divide
  T invLen2;

  Edge(const T *p, const T *q, int64_t dims)
      : p(p), q(q), dims(dims), len2(distance2(p, q, dims)), radius2(len2 / 4),
        invLen2(1 / len2)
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
  // Never called, since prunes is false; the pruning templates need it to exist
  // GCOVR_EXCL_START
  T margin(const Edge<T> & /*edge*/, const T * /*r*/) const { return 1; }
  // GCOVR_EXCL_STOP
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
  // The p-ball whose cross section bounds the region, set by the constructor
  T radius = 0;
  T invRadius = 0;
  T offset = 0;

  // NGL stored beta as a float, and the graphs depend on that rounding
  explicit BetaSkeleton(T beta, bool openRegion = false, T p = 2)
      : beta(static_cast<T>(static_cast<float>(beta))), openRegion(openRegion),
        p(p)
  {
    // The p-ball whose cross section bounds the region, in half-lengths of
    // the edge (dissertation Eqs. 7.8 and 7.9). For beta >= 1 it has radius
    // beta and sits beta - 1 beyond the midpoint, on the far side from the
    // nearer endpoint; for beta < 1 it has radius 1 / beta, passes through
    // both endpoints, and sits away from the edge.
    if (this->beta >= 1)
    {
      radius = this->beta;
      offset = this->beta - 1;
    }
    else
    {
      radius = 1 / this->beta;
      offset = radius * root(1 - power(this->beta));
    }
    invRadius = 1 / radius;
  }

  T margin(const Edge<T> &e, const T *r) const
  {
    const auto [fromMid, away2] = project(e, r);
    if (fromMid >= 1)
    {
      const T beyond2 = (fromMid - 1) * (fromMid - 1) * e.radius2;
      return away2 + beyond2;
    }
    return away2 - (halfWidth2(fromMid) * e.radius2);
  }

  // How far inside the region r lies, as a fraction of the region's
  // half-width where r projects onto the edge: below 1 inside, above 1
  // outside. Scaling the region's width by s makes r block the edge exactly
  // when s exceeds this. It is infinite where no scaling reaches r: beyond the
  // endpoints, or where the region has no width. (Dissertation Eq. 7.10's
  // d / r; see #61.)
  T scale(const Edge<T> &e, const T *r) const
  {
    const auto [fromMid, away2] = project(e, r);
    if (fromMid >= 1)
    {
      return std::numeric_limits<T>::infinity();
    }
    if (away2 == 0)
    {
      return 0;
    }
    const T width2 = halfWidth2(fromMid) * e.radius2;
    return width2 > 0 ? std::sqrt(away2 / width2)
                      : std::numeric_limits<T>::infinity();
  }

private:
  // The region is symmetric around the edge, so a point reduces to one
  // dimension, as in dissertation section 7.3.1: u, how far it projects from
  // the midpoint in half-lengths of the edge, and its squared distance from
  // the edge. The margin compares that distance with the region's half-width
  // at u, in squared lengths, so the boundary tolerance scales with the edge;
  // the region lies strictly between the endpoints for every beta and p.
  [[nodiscard]] std::pair<T, T> project(const Edge<T> &e, const T *r) const
  {
    // One pass gives where r projects onto the edge and, by Pythagoras, how far
    // r lies from it
    T rDotQ = 0;
    T fromP2 = 0;
    for (int64_t d = 0; d < e.dims; d++)
    {
      const T offset = r[d] - e.p[d];
      rDotQ += offset * (e.q[d] - e.p[d]);
      fromP2 += offset * offset;
    }
    const T t = rDotQ * e.invLen2;
    return {std::abs((2 * t) - 1), std::max(T(0), fromP2 - (t * rDotQ))};
  }

  // The square of the region's half-width at u, in half-lengths of the edge,
  // written as radius (1 - (x / radius)^p)^(1 / p) so that large p can't
  // overflow and p = infinity needs no special case
  [[nodiscard]] T halfWidth2(T u) const
  {
    if (beta >= 1)
    {
      return radius * radius * rootSquared(1 - power((u + offset) * invRadius));
    }
    // The region is what lies between the edge and the ball's far side
    const T halfWidth = (radius * root(1 - power(u * invRadius))) - offset;
    return halfWidth > 0 ? halfWidth * halfWidth : 0;
  }

  // x to the p, and the p-th root of a value that rounding may push just below
  // zero; p = 2, the usual case, skips the much slower std::pow
  [[nodiscard]] T power(T x) const { return p == 2 ? x * x : std::pow(x, p); }
  [[nodiscard]] T root(T x) const
  {
    x = std::max(T(0), x);
    return p == 2 ? std::sqrt(x) : std::pow(x, 1 / p);
  }
  // The square of root(x), without a square root when p = 2
  [[nodiscard]] T rootSquared(T x) const
  {
    x = std::max(T(0), x);
    return p == 2 ? x : std::pow(x, 2 / p);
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
// candidates, and with BothEndpoints also against the other endpoint's
// candidates in others. A compile-time choice, so the usual path compiles
// exactly as it would without the option.
template <bool BothEndpoints, typename T, typename Test>
std::vector<int64_t> pruneStrict(const Test &test, const Points<T> &points,
                                 int64_t i, const int64_t *candidates,
                                 int64_t numCandidates, const Adjacency *others)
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
    // A candidate row never holds its own point, and regionIsEmpty skips i;
    // without BothEndpoints the second test compiles away
    const bool keep =
        (!Test::prunes ||
         regionIsEmpty(test, edge, points, i, k, candidates, numCandidates)) &&
        (!BothEndpoints || regionIsEmpty(test, edge, points, i, -1,
                                         others->begin(j), others->size(j)));
    if (keep)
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
                const Adjacency *candidates, bool relaxed,
                bool bothEndpoints = false)
{
  // Each point tests its edges against its own candidates and the graph keeps
  // an edge if either endpoint's test passes (Correa & Lindstrom's symmetric
  // graph). bothEndpoints also tests each strict edge against the other
  // endpoint's candidates, which brings the graph closer to the exact one.
  const bool againstOthers = bothEndpoints && !relaxed && candidates != nullptr;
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
    if (relaxed)
    {
      kept[i] = pruneRelaxed(test, points, i, list, size);
    }
    else if (againstOthers)
    {
      kept[i] = pruneStrict<true>(test, points, i, list, size, candidates);
    }
    else
    {
      kept[i] = pruneStrict<false>(test, points, i, list, size, candidates);
    }
  }
  return symmetrize(kept);
}

// The smallest scale() of the points in blockers, other than i and j, for the
// edge from i to j
template <typename T, typename Test>
T minScale(const Test &test, const Edge<T> &edge, const Points<T> &points,
           int64_t i, int64_t j, const int64_t *blockers, int64_t numBlockers)
{
  T smallest = std::numeric_limits<T>::infinity();
  for (int64_t b = 0; b < numBlockers; b++)
  {
    if (blockers[b] != i && blockers[b] != j)
    {
      smallest = std::min(smallest, test.scale(edge, points[blockers[b]]));
    }
  }
  return smallest;
}

// For every candidate pair i < j, how far the region's width can grow before
// one of the pair's blockers blocks it (#59, #61). Each endpoint tests the
// pair against its own candidates, as in strict pruning, and the pair takes
// the larger value, so the pairs at or above 1 are the symmetric graph with
// open regions. Coincident pairs are left out, as in every other graph.
template <typename T, typename Test>
std::vector<std::pair<std::pair<int64_t, int64_t>, T>>
blockingScales(const Test &test, const Points<T> &points,
               const Adjacency *candidates)
{
  std::vector<int64_t> everyPoint;
  if (!candidates)
  {
    for (int64_t i = 0; i < points.count; i++)
    {
      everyPoint.push_back(i);
    }
  }
  const auto row = [&](int64_t i)
  {
    return std::make_pair(candidates ? candidates->begin(i) : everyPoint.data(),
                          candidates ? candidates->size(i) : points.count);
  };

  std::vector<std::vector<std::pair<int64_t, T>>> perPoint(points.count);
#pragma omp parallel for schedule(dynamic, pointsPerChunk)
  for (int64_t i = 0; i < points.count; i++)
  {
    const auto [list, size] = row(i);
    for (int64_t k = 0; k < size; k++)
    {
      const int64_t j = list[k];
      if (j <= i)
      {
        continue;
      }
      const Edge<T> edge(points[i], points[j], points.dims);
      if (edge.len2 == 0)
      {
        continue;
      }
      const auto [others, numOthers] = row(j);
      perPoint[i].emplace_back(
          j, std::max(minScale(test, edge, points, i, j, list, size),
                      minScale(test, edge, points, i, j, others, numOthers)));
    }
  }

  std::vector<std::pair<std::pair<int64_t, int64_t>, T>> result;
  for (int64_t i = 0; i < points.count; i++)
  {
    for (const auto &[other, value] : perPoint[i])
    {
      result.push_back({{i, other}, value});
    }
  }
  return result;
}

// Cone graphs (dissertation sections 7.2 and 7.3.2) split the space around
// each point into cones, one per unit axis, and keep up to perCone of the
// point's candidates in each: the nearest for a Yao graph, or those whose
// projection onto the cone's axis is shortest for a Theta graph. A candidate
// belongs to the cone whose axis is closest to it in angle, ties going to the
// lower axis.
template <typename T>
std::vector<int64_t> selectInCones(const Points<T> &points, int64_t i,
                                   const int64_t *candidates,
                                   int64_t numCandidates, const T *axes,
                                   int64_t numAxes, int64_t perCone, bool theta)
{
  // (cone, key, candidate), sorted so each cone's best come first and ties
  // go to the lower index
  std::vector<std::tuple<int64_t, T, int64_t>> ranked;
  ranked.reserve(numCandidates);
  std::vector<T> offset(points.dims);
  for (int64_t k = 0; k < numCandidates; k++)
  {
    const int64_t j = candidates[k];
    T len2 = 0;
    for (int64_t d = 0; d < points.dims; d++)
    {
      offset[d] = points[j][d] - points[i][d];
      len2 += offset[d] * offset[d];
    }
    // As in the empty region graphs, coincident points are never connected
    if (j == i || len2 == 0)
    {
      continue;
    }
    int64_t cone = 0;
    T best = -std::numeric_limits<T>::infinity();
    for (int64_t a = 0; a < numAxes; a++)
    {
      T along = 0;
      for (int64_t d = 0; d < points.dims; d++)
      {
        along += offset[d] * axes[(a * points.dims) + d];
      }
      if (along > best)
      {
        best = along;
        cone = a;
      }
    }
    ranked.emplace_back(cone, theta ? best : len2, j);
  }
  std::sort(ranked.begin(), ranked.end());

  std::vector<int64_t> kept;
  int64_t current = -1;
  int64_t taken = 0;
  for (const auto &[cone, key, neighbor] : ranked)
  {
    if (cone != current)
    {
      current = cone;
      taken = 0;
    }
    if (taken < perCone)
    {
      kept.push_back(neighbor);
      taken++;
    }
  }
  return kept;
}

// Builds a cone graph from every point's candidates, or from every point when
// there are none, and returns the symmetric graph
template <typename T>
Adjacency coneGraph(const Points<T> &points, const Adjacency *candidates,
                    const T *axes, int64_t numAxes, int64_t perCone, bool theta)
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
    kept[i] =
        selectInCones(points, i, list, size, axes, numAxes, perCone, theta);
  }
  return symmetrize(kept);
}

} // namespace nglpy

#endif
