================================================================================
Choosing a Graph
================================================================================

nglpy builds five kinds of neighborhood graph. They all take points as an
``(N, D)`` array, are configured once and built with ``build(X)``, and report
their edges the same way, so trying another is usually a one-line change.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Graph
     - Keeps an edge when
     - Reach for it when
   * - :class:`~nglpy.EmptyRegionGraph.EmptyRegionGraph`
     - no other point lies in the empty region around it, a shape set by
       ``beta`` and ``p``
     - you want the standard answer: a sparse graph that follows the data's
       shape (Gabriel graph, relative neighborhood graph, beta skeletons)
   * - :class:`~nglpy.ConeGraph.ConeGraph`
     - it is among the nearest few in one of the cones around a point (Yao or
       Theta graphs)
     - you want every direction around a point covered, or a degree bounded
       by the number of cones
   * - :class:`~nglpy.ProbabilisticEmptyRegionGraph.ProbabilisticEmptyRegionGraph`
     - with a probability, from how much the empty region could grow before
       a point blocks it
     - one graph is too brittle: points near a region's boundary flip edges
       in and out, and you want to know which edges are robust
   * - :class:`~nglpy.ProbabilisticConeGraph.ProbabilisticConeGraph`
     - with the fraction of cone graphs, over random cone orientations, that
       keep it
     - you like cone graphs but don't want the result to hinge on where the
       cones happen to point
   * - :class:`~nglpy.PrebuiltGraph.PrebuiltGraph`
     - you listed it
     - you already have the edges from somewhere else and want them in the
       same interface, for example for topopy

If you don't know which to pick, start with the default
:class:`~nglpy.EmptyRegionGraph.EmptyRegionGraph` (the Gabriel graph) and set ``max_neighbors``.

Empty region graphs
===================

An edge between two points survives if a region around it holds no other
point. ``beta`` sets the region's size and ``p`` its shape: with the default
``p=2``, ``beta=1`` is the Gabriel graph (the ball with the edge as its
diameter), and ``beta=2`` the relative neighborhood graph (the lune of two
balls). A larger region rejects more edges, so the graph gets sparser as
``beta`` grows. ``p=1`` gives a diamond and ``p=math.inf`` a box; the region
is measured around the edge, so rotating the data never changes the graph.

``relaxed=True`` builds Correa and Lindstrom's relaxed graph, which only
checks the points that are themselves still neighbors, so it keeps more edges
and tends to stay connected where the strict graph splits apart.

Cone graphs
===========

A cone graph splits the space around each point into ``cones`` cones and keeps
``per_cone`` candidates in each: the nearest (``kind="yao"``, the default) or
those whose projection onto the cone's axis is shortest (``kind="theta"``). It
guarantees each point an edge in every direction it has neighbors in, which an
empty region graph doesn't. The default of twice the data's dimensions in
cones covers every direction; fewer than that, and some directions fall
outside every cone and draw a warning.

The axes get a random orientation from ``seed``, so a cone graph depends on
the seed, unlike an empty region graph. :class:`~nglpy.ProbabilisticConeGraph.ProbabilisticConeGraph`
averages that choice away.

Probabilistic graphs
====================

Both probabilistic graphs give every edge a probability, ``probabilities()``,
alongside ``edges()``, and ``draw(seed)`` builds one ordinary graph from them.

:class:`~nglpy.ProbabilisticEmptyRegionGraph.ProbabilisticEmptyRegionGraph` finds, for each edge, how far
the empty region could grow before a point blocks it, and a ramp or logistic
turns that into a probability. An edge of the usual graph that only just
survives gets a probability near one half, so thresholding the probabilities
shows which edges would flip under a small change to ``beta``. By default a
draw uses one threshold for the whole graph, so every draw is itself an empty
region graph and draws are nested.

:class:`~nglpy.ProbabilisticConeGraph.ProbabilisticConeGraph` builds ``realizations`` cone graphs
with their own random orientations, and an edge's probability is the fraction
that keep it. Its cost grows with ``realizations``.

Candidates and ``max_neighbors``
================================

Every graph starts from candidate edges and prunes them. By default every
pair of points is a candidate, which gives the exact graph but costs at least
the square of the number of points: past a few thousand points, set
``max_neighbors``. Each point's ``max_neighbors`` nearest neighbors then
become its candidates, which is what makes large inputs practical.

A pair that is never a candidate can't become an edge, so too small a
``max_neighbors`` drops edges of the exact graph. How small is too small
depends mostly on the dimension, because empty region graphs get much denser
as it grows. On 2,000 uniform random points, the fraction of the exact
Gabriel graph's edges that ``max_neighbors`` recovers is:

=========  ================  =====  =====  =====  =====  =====
Dimension  Edges per point   5      10     20     50     100
=========  ================  =====  =====  =====  =====  =====
2          3.9               85%    97%    100%   100%   100%
5          20                28%    48%    72%    96%    100%
10         128               5%     10%    19%    43%    70%
=========  ================  =====  =====  =====  =====  =====

So 20 is plenty in two or three dimensions, 50 to 100 is needed around five,
and in ten or more the exact graph is so dense that ``max_neighbors`` largely
decides which edges you get; there, think of it as choosing the graph's
degree rather than approximating the exact graph. To check your own data,
build the exact graph on a sample of it and compare.

How long they take
==================

Build times on uniform random points, with ``max_neighbors=20``:

=============================  ===========  ===========  ============  ============  ============  =============
Graph                          10,000 x 2D  10,000 x 5D  10,000 x 10D  100,000 x 2D  100,000 x 5D  100,000 x 10D
=============================  ===========  ===========  ============  ============  ============  =============
kNN search only                0.017 s      0.018 s      0.074 s       0.09 s        0.18 s        1.4 s
EmptyRegionGraph               0.025 s      0.046 s      0.1 s         0.16 s        0.37 s        1.7 s
EmptyRegionGraph, relaxed      0.022 s      0.043 s      0.11 s        0.15 s        0.33 s        1.6 s
EmptyRegionGraph, p=1          0.027 s      0.046 s      0.11 s        0.21 s        0.47 s        1.8 s
ProbabilisticEmptyRegionGraph  0.029 s      0.047 s      0.11 s        0.21 s        0.36 s        1.6 s
ConeGraph (Yao)                0.023 s      0.028 s      0.091 s       0.15 s        0.29 s        1.5 s
ConeGraph (Theta)              0.023 s      0.038 s      0.096 s       0.16 s        0.29 s        1.6 s
ProbabilisticConeGraph         0.16 s       0.27 s       0.44 s        1.6 s         2.9 s         5.5 s
=============================  ===========  ===========  ============  ============  ============  =============

(nglpy 2.3.0, Python 3.15.2, an Apple M1 Pro with 10 cores; 20 neighbors; best of 3)

Most of the time goes to the nearest neighbor search, which every graph does
first; the pruning itself is cheap, and so are the cones. A larger
``max_neighbors`` costs more than linearly: in five dimensions with 100,000
points, an :class:`~nglpy.EmptyRegionGraph.EmptyRegionGraph` takes about 0.4 seconds with 20
neighbors, 1 second with 50 and 2 seconds with 100.

:class:`~nglpy.ProbabilisticConeGraph.ProbabilisticConeGraph` builds one cone graph per realization,
so it costs about ``realizations`` times the cone selection on top of a single
neighbor search. Drawing from a probabilistic graph takes a fraction of its
build.

Every pair as candidates is fine for a few thousand points, with one
exception: :class:`~nglpy.ProbabilisticEmptyRegionGraph.ProbabilisticEmptyRegionGraph` checks every pair
against every point, so it grows with the cube of the number of points,
taking 1.5 seconds for 1,000 points in three dimensions and 12 seconds for
2,000. Always give it ``max_neighbors``.

The table comes from ``benchmarks/bench_graphs.py``; run it to see the numbers
on your machine.
