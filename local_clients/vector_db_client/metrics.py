from typing import Any

import numpy as np
from numpy.linalg import norm
from numpy.typing import NDArray

from .typing import Numeric
from .typing import OrderedIterable
from .utils import ensure_1d
from .utils import ensure_2d


def cosine_sim_vector(v1: OrderedIterable[Numeric], v2: OrderedIterable[Numeric], eps: float = 1e-8) -> np.float16:
    """
    Cosine similarity between two vectors.

    Vectors could be represented by 1D numpy arrays or any other 1D sequences (e.g. python lists or tuples).

    .. seealso::

        :py:obj:`cosine_sim_array` for an array version of this function that can compute similarities
        between two sets of vectors.

    Args:
        v1: a 1D list or 1D numpy array representing a vector
        v2: a 1D list or 1D numpy array representing a vector
        eps: a small float constant to avoid infinities for 0-vectors

    Returns:
        a number between -1 and 1 representing cosine similarity score between two vectors
    """
    v1 = ensure_1d(v1)
    v2 = ensure_1d(v2)
    return np.dot(v1, v2) / max(norm(v1) * norm(v2), eps)


def cosine_sim_array(
    arr1: OrderedIterable[OrderedIterable[Numeric]],
    arr2: OrderedIterable[OrderedIterable[Numeric]],
    eps: float = 1e-8,
) -> NDArray[np.number[Any]]:
    """
    Cosine similarity between two sets of vectors.

    Vectors could be represented by 1D or 2D numpy arrays or 1D or 2D sequences (e.g. python lists or tuples).

    .. note::

        The output is always an array regardless of input dimensions. E.g. even for two 1D vectors the output will be
        a 2D 1x1 array instead of a single scalar value.

    .. seealso:

        :py:obj:`cosine_sim_vector` for a vector version of this function that produces a scalar for two vectors.

    Args:
        arr1:
        eps: a small float constant to avoid infinities for 0-vectors
    """
    arr1 = ensure_2d(arr1)
    arr2 = ensure_2d(arr2)
    return np.inner(arr1, arr2) / np.maximum(np.outer(norm(arr1, axis=-1), norm(arr2, axis=-1)), eps)
