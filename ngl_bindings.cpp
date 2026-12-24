#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
// Converts Python str arguments to std::string; no symbol from it is named
#include <nanobind/stl/string.h> // IWYU pragma: keep

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pruning.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// Read-only views of NumPy input, so nothing is copied at the boundary
using PointArray =
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using EdgeArray =
    nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using EdgeResult =
    nb::ndarray<nb::numpy, int64_t, nb::shape<-1, 2>, nb::c_contig>;
using ScaleResult = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>;

// A built graph: a row-major copy of its points and their symmetric
// adjacency, whose rows are sorted
namespace
{

// The norm of the classic beta-skeleton's balls, and the default p
constexpr double euclidean = 2.0;

struct Graph
{
  std::vector<double> points;
  int64_t count = 0;
  int64_t dims = 0;
  nglpy::Adjacency adjacency{{0}, {}};

  [[nodiscard]] const double *row(int64_t i) const
  {
    return points.data() + (i * dims);
  }

  void checkPoint(int64_t i) const
  {
    if (i < 0 || i >= count)
    {
      throw nb::index_error("point index out of range");
    }
  }

  void checkDim(int64_t d) const
  {
    if (d < 0 || d >= dims || count == 0)
    {
      throw nb::index_error("dimension out of range");
    }
  }

  [[nodiscard]] double max(int64_t d) const
  {
    checkDim(d);
    double result = row(0)[d];
    for (int64_t i = 1; i < count; i++)
    {
      result = std::max(result, row(i)[d]);
    }
    return result;
  }

  [[nodiscard]] double min(int64_t d) const
  {
    checkDim(d);
    double result = row(0)[d];
    for (int64_t i = 1; i < count; i++)
    {
      result = std::min(result, row(i)[d]);
    }
    return result;
  }
};

// Builds the graph type Python asks for from the candidate edges. For the
// empty region graphs, an empty edge list makes every point a candidate, which
// is how Python asks for that when max_neighbors covers every point. A
// prebuilt graph ("none") keeps the edges it is given, even if none, except
// self loops and edges between coincident points.
nglpy::Adjacency build(const std::string &graph, double beta, bool openRegions,
                       double p, bool bothEndpoints,
                       const nglpy::Points<double> &points,
                       const int64_t *edges, int64_t numEdges)
{
  nglpy::Adjacency candidates =
      nglpy::from_edges(edges, numEdges, points.count);
  const nglpy::Adjacency *c =
      numEdges > 0 || graph == "none" ? &candidates : nullptr;
  if (graph == "none")
  {
    return nglpy::prune(nglpy::KeepAll<double>(), points, c, false);
  }
  return nglpy::prune(nglpy::BetaSkeleton<double>(beta, openRegions, p), points,
                      c, graph == "relaxed beta skeleton", bothEndpoints);
}

// SWIG returned std::set as a tuple, and downstream code (e.g., topopy)
// compares against that, so keep the same shape
nb::tuple to_tuple(const int64_t *items, int64_t count)
{
  auto result = nb::steal<nb::tuple>(PyTuple_New(count));
  for (int64_t i = 0; i < count; i++)
  {
    PyTuple_SET_ITEM(result.ptr(), i, PyLong_FromLongLong(items[i]));
  }
  return result;
}

// Hands values to NumPy without copying: the returned capsule frees them once
// no array uses them. It takes ownership only once it exists, so nothing leaks
// if creating it throws.
template <typename T>
nb::capsule own(std::unique_ptr<std::vector<T>> &values)
{
  const nb::capsule owner(
      values.get(), [](void *p) noexcept
      { std::unique_ptr<std::vector<T>>(static_cast<std::vector<T> *>(p)); });
  // The capsule owns the vector now
  values.release(); // NOLINT(bugprone-unused-return-value)
  return owner;
}

// Lists each undirected edge of a symmetric adjacency once with i < j; rows
// are sorted, so the result is sorted lexicographically
EdgeResult to_edge_array(const nglpy::Adjacency &adjacency)
{
  const int64_t numPoints = static_cast<int64_t>(adjacency.offsets.size()) - 1;
  // Every edge appears in both endpoints' rows and none is a self loop, so the
  // pairs with i < j fill exactly as many entries as the adjacency holds
  auto edges = std::make_unique<std::vector<int64_t>>();
  edges->reserve(adjacency.indices.size());
  for (int64_t i = 0; i < numPoints; i++)
  {
    for (int64_t m = 0; m < adjacency.size(i); m++)
    {
      const int64_t j = adjacency.begin(i)[m];
      if (i < j)
      {
        edges->push_back(i);
        edges->push_back(j);
      }
    }
  }

  const size_t count = edges->size() / 2;
  int64_t *data = edges->data();
  return {data, {count, 2}, own(edges)};
}

// Rejects edges that don't index into the points
void checkEdges(const int64_t *edges, int64_t numEdges, int64_t rows)
{
  for (int64_t i = 0; i < 2 * numEdges; i++)
  {
    if (edges[i] < 0 || edges[i] >= rows)
    {
      throw nb::index_error("edge index out of range");
    }
  }
}

// Copies X into a new graph and builds its adjacency with the GIL released.
// Building into a local means no Python-visible state changes meanwhile, and
// the inputs stay alive through the arrays the caller holds.
template <typename Build>
Graph buildWithoutGil(const PointArray &X, const Build &buildAdjacency)
{
  const auto rows = static_cast<int64_t>(X.shape(0));
  const auto cols = static_cast<int64_t>(X.shape(1));
  Graph result;
  {
    const nb::gil_scoped_release release;
    result.points.assign(X.data(), X.data() + (rows * cols));
    result.count = rows;
    result.dims = cols;
    // The graph keeps the points as given and prunes a rescaled copy
    const std::vector<double> scaled =
        nglpy::rescaled(result.points.data(), rows * cols);
    const nglpy::Points<double> points{
        scaled.data(),
        rows,
        cols,
    };
    result.adjacency = buildAdjacency(points);
  }
  return result;
}

} // namespace

// NB_MODULE expands to nanobind's own definitions, which these checks flag
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,cppcoreguidelines-pro-type-cstyle-cast,misc-use-anonymous-namespace,bugprone-signed-bitwise,cppcoreguidelines-avoid-non-const-global-variables)
NB_MODULE(_ngl, m)
{
  // m is NB_MODULE's own by-value parameter
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  nb::class_<Graph>(m, "nglGraph")
      .def(nb::init<>())
      // nanobind forbids calling __init__ twice, but a Python graph object
      // can be built on more than one dataset, so rebuild in place instead
      .def(
          "_build",
          [](Graph &self, const PointArray &X, const std::string &graph,
             double beta, const EdgeArray &edges, bool openRegions, double p,
             bool bothEndpoints)
          {
            const auto numEdges = static_cast<int64_t>(edges.shape(0));
            const int64_t *e = edges.data();
            checkEdges(e, numEdges, static_cast<int64_t>(X.shape(0)));
            if (graph != "beta skeleton" && graph != "relaxed beta skeleton" &&
                graph != "none")
            {
              throw nb::value_error(("unknown graph type: " + graph).c_str());
            }
            self = buildWithoutGil(X,
                                   [&](const nglpy::Points<double> &points)
                                   {
                                     return build(graph, beta, openRegions, p,
                                                  bothEndpoints, points, e,
                                                  numEdges);
                                   });
          },
          "X"_a, "graph"_a, "beta"_a, "edges"_a, "open_regions"_a = false,
          "p"_a = euclidean, "both_endpoints"_a = false)
      .def(
          "_build_cones",
          [](Graph &self, const PointArray &X, const PointArray &axes,
             int64_t perCone, bool theta, const EdgeArray &edges)
          {
            const auto numEdges = static_cast<int64_t>(edges.shape(0));
            const int64_t *e = edges.data();
            checkEdges(e, numEdges, static_cast<int64_t>(X.shape(0)));
            const auto numAxes = static_cast<int64_t>(axes.shape(0));
            if (numAxes < 1 || axes.shape(1) != X.shape(1))
            {
              throw nb::value_error(
                  "axes must be a non-empty array with one column per "
                  "dimension of X");
            }
            if (perCone < 1)
            {
              throw nb::value_error("per_cone must be at least 1");
            }
            self = buildWithoutGil(
                X,
                [&](const nglpy::Points<double> &points)
                {
                  const nglpy::Adjacency candidates =
                      nglpy::from_edges(e, numEdges, points.count);
                  return nglpy::coneGraph(points,
                                          numEdges > 0 ? &candidates : nullptr,
                                          axes.data(), numAxes, perCone, theta);
                });
          },
          "X"_a, "axes"_a, "per_cone"_a, "theta"_a, "edges"_a)
      .def("dimension", [](const Graph &self) { return self.dims; })
      .def("size", [](const Graph &self) { return self.count; })
      .def("max", &Graph::max, "dim"_a)
      .def("min", &Graph::min, "dim"_a)
      .def(
          "range", [](const Graph &self, int64_t dim)
          { return self.max(dim) - self.min(dim); }, "dim"_a)
      // GraphStructure stored points by dimension, so get_x(i, j) has always
      // read dimension i of point j
      .def(
          "get_x",
          [](const Graph &self, int64_t i, int64_t j)
          {
            self.checkDim(i);
            self.checkPoint(j);
            return self.row(j)[i];
          },
          "i"_a, "j"_a)
      // GraphStructure answered any index, with no neighbors for those
      // outside the graph
      .def(
          "get_neighbors",
          [](const Graph &self, int64_t index)
          {
            if (index < 0 || index >= self.count)
            {
              return nb::tuple();
            }
            return to_tuple(self.adjacency.begin(index),
                            self.adjacency.size(index));
          },
          "index"_a)
      .def("full_graph",
           [](const Graph &self)
           {
             nb::dict result;
             for (int64_t i = 0; i < self.count; i++)
             {
               result[nb::int_(i)] =
                   to_tuple(self.adjacency.begin(i), self.adjacency.size(i));
             }
             return result;
           })
      .def(
          "edges",
          [](const Graph &self) { return to_edge_array(self.adjacency); },
          "Return each undirected edge once as an (E, 2) int64 array with "
          "column 0 < column 1, sorted lexicographically.");

  // For the probabilistic graphs: every candidate pair (i < j, sorted) and how
  // far the region's width can grow before a blocker blocks it
  m.def(
      "_blocking_scales",
      [](const PointArray &X, double beta, double p, const EdgeArray &edges)
      {
        const auto rows = static_cast<int64_t>(X.shape(0));
        const auto cols = static_cast<int64_t>(X.shape(1));
        const auto numEdges = static_cast<int64_t>(edges.shape(0));
        const int64_t *e = edges.data();
        checkEdges(e, numEdges, rows);

        auto pairs = std::make_unique<std::vector<int64_t>>();
        auto scales = std::make_unique<std::vector<double>>();
        {
          const nb::gil_scoped_release release;
          const std::vector<double> scaled =
              nglpy::rescaled(X.data(), rows * cols);
          const nglpy::Points<double> points{scaled.data(), rows, cols};
          const nglpy::Adjacency candidates =
              nglpy::from_edges(e, numEdges, rows);
          const auto result = nglpy::blockingScales(
              nglpy::BetaSkeleton<double>(beta, false, p), points,
              numEdges > 0 ? &candidates : nullptr);
          pairs->reserve(2 * result.size());
          scales->reserve(result.size());
          for (const auto &[pair, value] : result)
          {
            pairs->push_back(pair.first);
            pairs->push_back(pair.second);
            scales->push_back(value);
          }
        }
        const size_t count = scales->size();
        int64_t *pairData = pairs->data();
        double *scaleData = scales->data();
        return nb::make_tuple(EdgeResult(pairData, {count, 2}, own(pairs)),
                              ScaleResult(scaleData, {count}, own(scales)));
      },
      "X"_a, "beta"_a, "p"_a, "edges"_a);
}
