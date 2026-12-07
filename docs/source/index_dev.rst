.. _ref-ix-base:

==============
For developers
==============

This document is mainly for aspiring contributors to familiarize themselves with the code structure and underlying API.
When it is planned to add a new estimator / model / transformer, the module `deeptime.base <api/index_base.rst>`__
defines the interfaces, which are described in some more detail subsequently.

Installing from source
----------------------

Deeptime contains C++ extensions, so building from source needs a C++17 compiler (GCC, Clang, MSVC or Apple's
command line tools). CMake and Ninja are fetched automatically by the build backend if they are not installed.
On macOS, OpenMP support requires ``brew install libomp``.

The ``zig`` backend of k-means is a library written in Zig (directory ``zig``). Its compiler comes with the build
requirements, as the ``ziglang`` package, and compiles the library for the baseline of the CPU architecture and, on
x86-64, for the levels v3 and v4; the build that suits the CPU is picked when the backend is first used.
The library is compiled for the machine it is built on; the CMake option ``DEEPTIME_ZIG_TARGET`` names another
target. A conda recipe needs it on Linux, where Zig cannot link against conda's sysroot, and takes the glibc version
from the pinning: ``CMAKE_ARGS="${CMAKE_ARGS} -DDEEPTIME_ZIG_TARGET=x86_64-linux-gnu.${c_stdlib_version}"``.

The current development version can be installed directly from GitHub

.. code-block:: bash

    pip install git+https://github.com/deeptime-ml/deeptime.git@main

or from a local clone. For development, an editable install together with the test dependencies is the most
convenient; changes to the Python sources are picked up without reinstalling, changes to the C++ sources
require a reinstall.

.. code-block:: bash

    git clone https://github.com/deeptime-ml/deeptime.git
    cd deeptime
    pip install -e ".[tests]"
    pytest tests/

Building as a standalone CMake project
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The C++ library and its tests can also be built directly with CMake. This requires Python (with development
headers), NumPy and pybind11 to be available, and Zig 0.17 as the ``ziglang`` Python package, as the compiler that
the environment variable ``ZIG`` names, or as ``zig`` on the ``PATH``.

.. code-block:: bash

    cmake -B build \
      -DDEEPTIME_BUILD_CPP_TESTS=ON \
      -DPython_ROOT_DIR=/path/to/venv \
      -DPython_FIND_VIRTUALENV=ONLY \
      -Dpybind11_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")

    cmake --build build --target tests
    ./build/tests/tests

CMake options:

.. list-table::
    :header-rows: 1
    :widths: 30 15 55

    * - Variable
      - Default
      - Description
    * - ``DEEPTIME_BUILD_CPP_TESTS``
      - ``OFF``
      - Build the C++ unit tests (Catch2)
    * - ``DEEPTIME_VERSION``
      - ``0.0.0``
      - Version string without commit offset
    * - ``DEEPTIME_VERSION_INFO``
      - ``0.0.0``
      - Full version string

Variables for dependency discovery:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Variable
      - Description
    * - ``pybind11_DIR``
      - Path to pybind11's CMake config, e.g. from
        ``python -c "import pybind11; print(pybind11.get_cmake_dir())"``
    * - ``Python_ROOT_DIR``
      - Python installation or virtualenv prefix (helps CMake find the right interpreter)
    * - ``Python_FIND_VIRTUALENV``
      - Set to ``ONLY`` when using a virtualenv to prevent CMake from picking up the system Python

Writing a custom estimator
--------------------------
When writing a custom estimator, first one should decide on what is supposed to be estimated. To this end, a
:class:`Model <deeptime.base.Model>` can be implemented. For example, implementing a model which can hold mean values:

.. code-block:: python

    from deeptime.base import Model
    class MeanModel(Model):

        def __init__(self, mean):
            self._mean = mean

        @property
        def mean(self):
            return self._mean

is nothing more than a dictionary which inherits from :class:`Model`.

Subsequently, an Estimator for :code:`MeanModel` s can be implemented:

.. code-block:: python

    import typing

    import numpy as np
    from deeptime.base import Estimator

    class MeanEstimator(Estimator):

        def __init__(self, axis=-1):
            super(MeanEstimator, self).__init__()
            self.axis = axis

        def fetch_model(self) -> typing.Optional[MeanModel]:
            return self._model

        def fit(self, data):
            self._model = MeanModel(np.mean(data, axis=self.axis))
            return self

Some estimators also offer a :code:`partial_fit`, in which case an existing model is updated.

Now estimator and model can be used:

.. code-block:: python

    data = np.random.normal(size=(100000, 4))
    mean_model = MeanEstimator(axis=-1).fit(data).fetch_model()
    print(mean_model.mean)


Adding transformer capabilities
-------------------------------
Some models have the capability to transform / project data. For example,
:class:`k-means <deeptime.clustering.KMeans>` can be used to transform time series to discrete series of
states by assigning each frame to its respective cluster center.

To add this kind of functionality, one can use the :class:`Transformer` interface and implement the abstract
:meth:`Transformer.transform` method:

.. code-block:: python

    from deeptime.base import Model, Transformer
    class Projector(Model, Transformer):

        def __init__(self, dim):
            self.dim = dim

        def transform(self, data: np.ndarray):
            # projects time series data to "dim"-th dimension
            return data[:, self.dim]

It usually also makes sense to implement the transformer interface for estimators whose models are transformers
by simply calling :code:`self.fetch_model().transform(data)`, i.e., dispatching the transform call to the current model.

Depending on PyTorch
--------------------

If your code depends on pytorch it is no problem to import it at module level (at the top of your implementation file).
To make it accessible to the parent package via `__init__` however, the import should be wrapped into a call to
:func:`module_available <deeptime.util.module_available>` like so

.. code-block:: python

    # ... the init
    from ..util.platform import module_available
    if module_available("torch"):
        from .your_module import MeanEstimator, MeanModel
    del module_available

because there is no hard dependency to PyTorch and functionality should be exposed as available.

Testing your code
-----------------
Tests are designed to be run with `py.test <https://docs.pytest.org/en/stable/>`__ which can be obtained via, e.g., pypi
or conda. All tests (except for doctests) are placed inside the toplevel `tests` directory. The tests directory
is organized in the same way as the deeptime package itself. For example, if you developed a new estimator
:code:`MeanEstimator` in the package :code:`deeptime.some.package`, then tests should go into
:code:`tests/some/package/test_mean_estimator.py`.

To execute the tests a call to :code:`pytest tests/` suffices. To execute doctests,
:code:`pytest --doctest-modules deeptime` can be called.

Documenting the code
--------------------

When documenting your code, `numpydoc style <numpydoc.readthedocs.io>`__ should be used. Going back to the example
of the :code:`MeanEstimator`, this style of documentation would look like the following:

.. code-block:: python

    class MeanEstimator(Estimator):
        r""" The mean estimator. It estimates the mean using a complicated algorithm
        :footcite:`authorofthecomplicatedalgo1988`.

        Parameters
        ----------
        axis : int, optional, default=-1
            The axis over which to compute the mean. Defaults to -1, which refers to the last axis.

        References
        ----------
        .. footbibliography::

        See Also
        --------
        MeanModel
        """

        def __init__(self, axis=-1):
            super(MeanEstimator, self).__init__()
            self.axis = axis

        def fetch_model(self) -> typing.Optional[MeanModel]:
            r"""Fetches the current model. Can be `None` in case :meth:`fit` was not called yet.

            Returns
            -------
            model : MeanModel or None
                the latest estimated model
            """
            return self._model

        def fit(self, data):
            r""" Performs the estimation.

            Parameters
            ----------
            data : ndarray
                Array over which the mean should be estimated.

            Returns
            -------
            self : MeanEstimator
                Reference to self.
            """
            self._model = MeanModel(np.mean(data, axis=self.axis))
            return self

Note the specific style of using citations. For citations there is a package-global BibTeX file under
:code:`docs/source/references.bib`. These references can then be included into the documentation website
using the citation key as defined in the references file.

The documentation website is hosted via GitHub pages, its sources can be found
`here <https://github.com/deeptime-ml/deeptime-ml.github.io>`__. Please see the
`README <https://github.com/deeptime-ml/deeptime/tree/main/docs>`__ on GitHub for instructions on how to build
it.
