#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "GraphStructure.h"

namespace nb = nanobind;
using namespace nb::literals;

typedef GraphStructure<double> Graph;

// SWIG returned std::set as a tuple, and downstream code (e.g., topopy)
// compares against that, so keep the same shape.
static nb::tuple to_tuple(const std::set<int> &items)
{
  nb::list result;
  for (int item : items)
    result.append(item);
  return nb::tuple(result);
}

NB_MODULE(_ngl, m)
{
  nb::class_<Graph>(m, "nglGraph")
      .def(nb::init<>())
      // nanobind forbids calling __init__ twice, but a Python graph object
      // can be built on more than one dataset, so rebuild in place instead
      .def("_build",
           [](Graph &self, std::vector<double> &X, int rows, int cols,
              std::string graph, int maxN, double beta,
              std::vector<int> &edgeIndices, bool connect)
           {
             self = Graph(X, rows, cols, graph, maxN, beta, edgeIndices,
                          connect);
           },
           "X"_a, "rows"_a, "cols"_a, "graph"_a, "maxN"_a, "beta"_a,
           "edgeIndices"_a, "connect"_a = false)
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
           });
}
