#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>
#include <utility>

#include "GraphStructure.h"
#include "pruning.hpp"

namespace nb = nanobind;
using namespace nb::literals;

typedef GraphStructure<double> Graph;

// Read-only views of NumPy input, so nothing is copied at the boundary
typedef nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>
    PointArray;
typedef nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig,
                    nb::device::cpu>
    EdgeArray;
typedef nb::ndarray<nb::numpy, int64_t, nb::shape<-1, 2>, nb::c_contig>
    EdgeResult;

// SWIG returned std::set as a tuple, and downstream code (e.g., topopy)
// compares against that, so keep the same shape.
static nb::tuple to_tuple(const std::set<int> &items)
{
  nb::tuple result = nb::steal<nb::tuple>(PyTuple_New(items.size()));
  Py_ssize_t i = 0;
  for (int item : items)
    PyTuple_SET_ITEM(result.ptr(), i++, PyLong_FromLong(item));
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
           [](Graph &self, PointArray X, std::string graph, int maxN,
              double beta, EdgeArray edges, bool connect)
           {
             int rows = (int)X.shape(0);
             int cols = (int)X.shape(1);
             const double *x = X.data();
             size_t numEdges = edges.shape(0);
             const int64_t *e = edges.data();

             for (size_t i = 0; i < 2 * numEdges; i++)
               if (e[i] < 0 || e[i] >= rows)
                 throw nb::index_error("edge index out of range");

             // Build into a local so no Python-visible state changes while
             // the GIL is released; the inputs stay alive via X and edges
             Graph result;
             {
               nb::gil_scoped_release release;
               result = Graph(x, rows, cols, graph, maxN, beta, e, numEdges,
                              connect);
             }
             self = std::move(result);
           },
           "X"_a, "graph"_a, "maxN"_a, "beta"_a, "edges"_a,
           "connect"_a = false)
      .def("dimension", &Graph::dimension)
      .def("size", &Graph::size)
      .def("max", &Graph::max, "dim"_a)
      .def("min", &Graph::min, "dim"_a)
      .def("range", &Graph::range, "dim"_a)
      .def("get_x", nb::overload_cast<int, int>(&Graph::get_x), "i"_a, "j"_a)
      .def("get_neighbors",
           [](Graph &self, int index)
           { return to_tuple(self.get_neighbors(index)); },
           "index"_a)
      .def("full_graph",
           [](Graph &self)
           {
             nb::dict result;
             for (const auto &entry : self.full_graph())
               result[nb::int_(entry.first)] = to_tuple(entry.second);
             return result;
           })
      .def("edges",
           [](Graph &self)
           {
             // The adjacency map and its sets are ordered, so emitting only
             // i < j yields each edge once, already sorted
             const auto &adjacency = self.full_graph();
             size_t count = 0;
             for (const auto &entry : adjacency)
               for (int j : entry.second)
                 if (entry.first < j)
                   count++;

             int64_t *data = new int64_t[2 * count];
             size_t k = 0;
             for (const auto &entry : adjacency)
               for (int j : entry.second)
                 if (entry.first < j)
                 {
                   data[k++] = entry.first;
                   data[k++] = j;
                 }

             nb::capsule owner(data, [](void *p) noexcept
                               { delete[] static_cast<int64_t *>(p); });
             return EdgeResult(data, {count, 2}, owner);
           },
           "Return each undirected edge once as an (E, 2) int64 array with "
           "column 0 < column 1, sorted lexicographically.");

  // The pruning core that will replace nglGraph; private until then, and
  // tested against nglGraph's output
  m.def("_prune",
        [](PointArray X, EdgeArray edges, std::string graph, double beta)
        {
          int64_t rows = (int64_t)X.shape(0);
          int64_t numEdges = (int64_t)edges.shape(0);
          const int64_t *e = edges.data();
          for (int64_t i = 0; i < 2 * numEdges; i++)
            if (e[i] < 0 || e[i] >= rows)
              throw nb::index_error("edge index out of range");
          if (graph != "beta skeleton" && graph != "relaxed beta skeleton" &&
              graph != "none")
            throw nb::value_error(("unknown graph type: " + graph).c_str());

          nglpy::Adjacency result;
          {
            nb::gil_scoped_release release;
            nglpy::Points<double> points{X.data(), rows, (int64_t)X.shape(1)};
            // As in NGL, an empty edge list makes every point a candidate
            nglpy::Adjacency candidates = nglpy::from_edges(e, numEdges, rows);
            const nglpy::Adjacency *c = numEdges > 0 ? &candidates : nullptr;
            if (graph == "none")
              result = nglpy::prune(nglpy::KeepAll<double>(), points, c, false);
            else
              result = nglpy::prune(nglpy::BetaSkeleton<double>(beta), points,
                                    c, graph == "relaxed beta skeleton");
          }
          return to_edge_array(result);
        },
        "X"_a, "edges"_a, "graph"_a, "beta"_a);
}
