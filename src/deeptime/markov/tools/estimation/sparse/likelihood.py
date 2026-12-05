"""This module implements the transition matrix functionality"""

import numpy as np


def log_likelihood(C, T):
    """
        implementation of likelihood of C given T
    """
    C = C.tocsr()
    T = T.tocsr()
    ind = np.nonzero(C)
    relT = np.asarray(T[ind]).ravel()
    relT = np.log(relT)
    relC = np.asarray(C[ind]).ravel()

    return relT.dot(relC)
