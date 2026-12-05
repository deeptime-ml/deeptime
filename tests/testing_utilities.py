import sys
import time

import numpy as np


class ProgressMock:
    def __init__(self):
        self.total = 1
        self.n = 0
        self.n_close_calls = 0
        self.n_update_calls = 0
        self.n_description_updates = 0

    def set_description(self, *_):
        self.n_description_updates += 1

    def update(self, n=1):
        self.n += n
        self.n_update_calls += 1

    def close(self): self.n_close_calls += 1


class timing(object):
    """A timing context manager

    Examples
    --------
    >>> long_function = lambda : None
    >>> with timing('long_function'):  # doctest: +SKIP
    ...     long_function()  # doctest: +SKIP
    long_function: 0.000 seconds
    """

    def __init__(self, name='block'):
        self.name = name
        self.time = 0
        self.start = None
        self.end = None

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, ty, val, tb):
        self.end = time.time()
        self.time = self.end - self.start
        print("%s: %0.3f seconds" % (self.name, self.time))
        return False


class GenerateTestMatrix(type):
    """
    Metaclass definition for parameterized testing. Usage as follows:

    >>> import unittest
    >>> class TestSomething(unittest.TestCase, metaclass=GenerateTestMatrix):
    ...     # set up parameters
    ...     params = {
    ...         '_test_something': [dict(my_arg=val) for val in [5, 10, 15, 20]]  # generates 4 tests, parameters as kw
    ...     }
    ...     # this test is instantiated four times with the four different arguments
    ...     def _test_something(self, my_arg):
    ...         assert my_arg % 5 == 0
    >>> if __name__ == '__main__':
    ...     unittest.main()
    """

    def __new__(mcs, name, bases, attr):
        from functools import partial

        # needed for python2
        class partialmethod(partial):
            def __get__(self, instance, owner):
                if instance is None:
                    return self
                return partial(self.func, instance,
                               *(self.args or ()), **(self.keywords or {}))

        new_test_methods = {}

        test_templates = {k: v for k, v in attr.items() if k.startswith('_test')}
        if 'params' in attr:
            test_parameters = attr['params']
            for test, params in test_templates.items():
                if test in test_parameters:
                    test_param = test_parameters[test]
                else:
                    test_param = dict()

                for ix, param_set in enumerate(test_param):
                    func = partialmethod(attr[test], **param_set)
                    # only 'primitive' types should be used as part of test name.
                    vals_str = ''
                    for v in param_set.values():
                        if len(vals_str) > 0:
                            vals_str += '_'
                        if not isinstance(v, np.ndarray):
                            vals_str += str(v)
                        else:
                            vals_str += 'array{}'.format(ix)
                    assert '[' not in vals_str, 'this char makes pytest think it has to ' \
                                                'extract parameters out of the testname. (in {})'.format(vals_str)
                    out_name = '{}_{}'.format(test[1:], vals_str)
                    func.__qualname__ = 'TestReaders.{}'.format(out_name)
                    new_test_methods[out_name] = func

        attr.update(new_test_methods)
        return type.__new__(mcs, name, bases, attr)


def assert_array_not_equal(arr1, arr2, err_msg='', verbose=True):
    with np.testing.assert_raises(AssertionError, msg=err_msg):
        np.testing.assert_array_equal(arr1, arr2, verbose=verbose)


if sys.version_info[0] == 3 and sys.version_info[1] > 6:
    from contextlib import nullcontext
else:
    class nullcontext:

        def __enter__(self, *args, **kw):
            pass

        def __exit__(self, *args, **kw):
            pass


def estimate_markov_model(lagtime, data, hidden, bayesian, n_hidden=2, return_estimator=False):
    from deeptime.markov.msm import MaximumLikelihoodMSM, BayesianMSM
    from deeptime.markov.hmm.init import discrete
    from deeptime.markov.hmm import MaximumLikelihoodHMM, BayesianHMM

    if not hidden:
        if bayesian:
            msm = MaximumLikelihoodMSM(lagtime=lagtime).fit_fetch(data, count_mode='effective')
            est = BayesianMSM().fit(msm)
        else:
            est = MaximumLikelihoodMSM(lagtime=lagtime).fit(data)
    else:
        if not bayesian:
            hmm_init = discrete.metastable_from_data(data, n_hidden_states=n_hidden, lagtime=lagtime)
            est = MaximumLikelihoodHMM(hmm_init, lagtime=lagtime).fit(data)
        else:
            est = BayesianHMM.default(n_hidden_states=n_hidden, lagtime=lagtime, dtrajs=data).fit(data)
    return (est, est.fetch_model()) if return_estimator else est.fetch_model()


def fuzz(*strategies, first_round=10):
    """Like hypothesis.given, as a pytest test (marked `fuzz`) that generates examples until --fuzz-seconds are
    spent, at least `first_round` of them. Explicit and saved examples run once, at the start. The property itself
    stays callable as the attribute `check` of the test."""
    import functools
    import pytest
    from hypothesis import given, settings, HealthCheck, Phase

    def decorate(fn):
        def run(max_examples, phases):
            # a fresh function per round: hypothesis allows only one settings object per test
            @functools.wraps(fn)
            def body(*args, **kwargs):
                return fn(*args, **kwargs)
            given(*strategies)(settings(max_examples=max_examples, phases=phases, derandomize=False, deadline=None,
                                        print_blob=True, suppress_health_check=[HealthCheck.too_slow])(body))()

        def test(request):
            stop = time.monotonic() + request.config.getoption("fuzz_seconds")
            examples, phases = first_round, tuple(Phase)
            while True:
                start = time.monotonic()
                run(examples, phases)
                now = time.monotonic()
                if now >= stop:
                    return
                per_example = (now - start) / examples
                examples = max(1, min(10 * examples, int((stop - now) / max(per_example, 1e-4))))
                phases = tuple(p for p in Phase if p not in (Phase.explicit, Phase.reuse))

        test.__name__, test.__qualname__, test.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
        test.__module__ = fn.__module__
        test.check = fn
        return pytest.mark.fuzz(test)
    return decorate
