#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "pruning.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// Read-only views of NumPy input, so nothing is copied at the boundary
typedef nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>
    PointArray;
typedef nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig,
                    nb::device::cpu>
    EdgeArray;
typedef nb::ndarray<nb::numpy, int64_t, nb::shape<-1, 2>, nb::c_contig>
    EdgeResult;

// A built graph: a row-major copy of its points and their symmetric
// adjacency, whose rows are sorted
struct Graph
{
  std::vector<double> points;
  int64_t count = 0;
  int64_t dims = 0;
  nglpy::Adjacency adjacency{{0}, {}};

  const double *row(int64_t i) const { return points.data() + i * dims; }

  void checkPoint(int64_t i) const
  {
    if (i < 0 || i >= count)
      throw nb::index_error("point index out of range");
  }

  void checkDim(int64_t d) const
  {
    if (d < 0 || d >= dims || count == 0)
      throw nb::index_error("dimension out of range");
  }

  double max(int64_t d) const
  {
    checkDim(d);
    double result = row(0)[d];
    for (int64_t i = 1; i < count; i++)
      result = std::max(result, row(i)[d]);
    return result;
  }

  double min(int64_t d) const
  {
    checkDim(d);
    double result = row(0)[d];
    for (int64_t i = 1; i < count; i++)
      result = std::min(result, row(i)[d]);
    return result;
  }
};

// Builds the graph type Python asks for from the candidate edges. For the
// empty region graphs, an empty edge list makes every point a candidate, which
// is how Python asks for that when max_neighbors covers every point. A
// prebuilt graph ("none") keeps exactly the edges it is given, even if none.
static nglpy::Adjacency build(const std::string &graph, double beta,
                              const nglpy::Points<double> &points,
                              const int64_t *edges, int64_t numEdges)
{
  nglpy::Adjacency candidates =
      nglpy::from_edges(edges, numEdges, points.count);
  const nglpy::Adjacency *c =
      numEdges > 0 || graph == "none" ? &candidates : nullptr;
  if (graph == "none")
    return nglpy::prune(nglpy::KeepAll<double>(), points, c, false);
  return nglpy::prune(nglpy::BetaSkeleton<double>(beta), points, c,
                      graph == "relaxed beta skeleton");
}

// SWIG returned std::set as a tuple, and downstream code (e.g., topopy)
// compares against that, so keep the same shape
static nb::tuple to_tuple(const int64_t *items, int64_t count)
{
  nb::tuple result = nb::steal<nb::tuple>(PyTuple_New(count));
  for (int64_t i = 0; i < count; i++)
    PyTuple_SET_ITEM(result.ptr(), i, PyLong_FromLongLong(items[i]));
  return result;
}

// Lists each undirected edge of a symmetric adjacency once with i < j; rows
// are sorted, so the result is sorted lexicographically
static EdgeResult to_edge_array(const nglpy::Adjacency &adjacency)
{
  int64_t numPoints = (int64_t)adjacency.offsets.size() - 1;
  size_t count = 0;
  for (int64_t i = 0; i < numPoints; i++)
    for (int64_t m = 0; m < adjacency.size(i); m++)
      if (i < adjacency.begin(i)[m])
        count++;

  int64_t *data = new int64_t[2 * count];
  size_t k = 0;
  for (int64_t i = 0; i < numPoints; i++)
    for (int64_t m = 0; m < adjacency.size(i); m++)
      if (i < adjacency.begin(i)[m])
      {
        data[k++] = i;
        data[k++] = adjacency.begin(i)[m];
      }

  nb::capsule owner(data, [](void *p) noexcept
                    { delete[] static_cast<int64_t *>(p); });
  return EdgeResult(data, {count, 2}, owner);
}

NB_MODULE(_ngl, m)
{
  nb::class_<Graph>(m, "nglGraph")
      .def(nb::init<>())
      // nanobind forbids calling __init__ twice, but a Python graph object
      // can be built on more than one dataset, so rebuild in place instead
      .def("_build",
           [](Graph &self, PointArray X, std::string graph, double beta,
              EdgeArray edges)
           {
             int64_t rows = (int64_t)X.shape(0);
             int64_t cols = (int64_t)X.shape(1);
             int64_t numEdges = (int64_t)edges.shape(0);
             const int64_t *e = edges.data();

             for (int64_t i = 0; i < 2 * numEdges; i++)
               if (e[i] < 0 || e[i] >= rows)
                 throw nb::index_error("edge index out of range");
             if (graph != "beta skeleton" && graph != "relaxed beta skeleton" &&
                 graph != "none")
               throw nb::value_error(("unknown graph type: " + graph).c_str());

             // Build into a local so no Python-visible state changes while
             // the GIL is released; the inputs stay alive via X and edges
             Graph result;
             {
               nb::gil_scoped_release release;
               result.points.assign(X.data(), X.data() + rows * cols);
               result.count = rows;
               result.dims = cols;
               nglpy::Points<double> points{result.points.data(), rows, cols};
               result.adjacency = build(graph, beta, points, e, numEdges);
             }
             self = std::move(result);
           },
           "X"_a, "graph"_a, "beta"_a, "edges"_a)
      .def("dimension", [](const Graph &self) { return self.dims; })
      .def("size", [](const Graph &self) { return self.count; })
      .def("max", &Graph::max, "dim"_a)
      .def("min", &Graph::min, "dim"_a)
      .def("range",
           [](const Graph &self, int64_t dim)
           { return self.max(dim) - self.min(dim); },
           "dim"_a)
      // GraphStructure stored points by dimension, so get_x(i, j) has always
      // read dimension i of point j
      .def("get_x",
           [](const Graph &self, int64_t i, int64_t j)
           {
             self.checkDim(i);
             self.checkPoint(j);
             return self.row(j)[i];
           },
           "i"_a, "j"_a)
      // GraphStructure answered any index, with no neighbors for those
      // outside the graph
      .def("get_neighbors",
           [](const Graph &self, int64_t index)
           {
             if (index < 0 || index >= self.count)
               return nb::tuple();
             return to_tuple(self.adjacency.begin(index),
                             self.adjacency.size(index));
           },
           "index"_a)
      .def("full_graph",
           [](const Graph &self)
           {
             nb::dict result;
             for (int64_t i = 0; i < self.count; i++)
               result[nb::int_(i)] = to_tuple(self.adjacency.begin(i),
                                              self.adjacency.size(i));
             return result;
           })
      .def("edges",
           [](const Graph &self) { return to_edge_array(self.adjacency); },
           "Return each undirected edge once as an (E, 2) int64 array with "
           "column 0 < column 1, sorted lexicographically.");
}
