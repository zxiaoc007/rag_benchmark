from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from itertools import islice
from typing import Any
from typing import Callable
from typing import Generic
from typing import TypeVar
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .base_client import BaseVectorDBClient
from .base_client import IdType
from .base_client import PayloadType
from .typing import Numeric
from .typing import ScalarOrArray
from .typing import ScalarOrArraySet


class LocalDictVectorDBClient(BaseVectorDBClient[IdType, PayloadType], Generic[IdType, PayloadType]):
    def __init__(self, similarity_func: Callable[[Any, Any], np.float16] = np.dot):
        """
        Simple in-memory VectorDB that holds data and index in python dictionaries.

        Args:
            similarity_func: a function that takes two vectors and returns a similarity score
                (the higher the score, the closer the vectors).

                If not provided, a dot product is used.
        """
        self.payloads: dict[IdType, PayloadType] = {}
        self.vectors: dict[IdType, NDArray[np.number[Any]]] = {}
        self.similarity_func = similarity_func

    def get(self, ids: ScalarOrArray[IdType]) -> PayloadType | list[PayloadType]:
        if not isinstance(ids, Iterable):
            return self.payloads[ids]
        elif len(ids) == 0:
            return []
        elif not isinstance(ids[0], str) and isinstance(ids[0], Iterable):
            raise ValueError("Expecting 1D array")
        else:
            # cast is for typechecker only, it doesn't do anything at runtime
            return [self.payloads[id] for id in cast(Sequence[IdType], ids)]

    def add(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ):
        if ids is None:
            raise ValueError("IDs are required")
        if payloads is None:
            raise ValueError("Data payloads are required")

        if isinstance(ids, str) or not isinstance(ids, Iterable):
            ids = [ids]
            payloads = [payloads]
            vectors = [vectors]

        if len(ids) != len(vectors):
            raise ValueError(f"Number of ids {len(ids)} does not match number of vectors {len(vectors)}")
        if len(payloads) != len(vectors):
            raise ValueError(f"Number of payloads {len(payloads)} does not match number of vectors {len(vectors)}")

        if not self.vectors:
            vec_size = None
        else:
            first_vec = list(islice(self.vectors.values(), 1))[0]
            vec_size = len(first_vec)

        for id, rec, vec in zip(ids, payloads, vectors):
            if id in self.payloads or id in self.vectors:
                raise ValueError(f"Data record with id '{id}' already exists")
            if vec_size is None:
                vec_size = len(vec)
            if len(vec) != vec_size:
                raise ValueError(f"Vector size {len(vec)} does not match established vector size {vec_size}")
            self.payloads[id] = rec
            self.vectors[id] = vec

    def update(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None = None,
        add_nonexistent: bool = False,
    ):
        if ids is None:
            raise ValueError("IDs are required")
        if payloads is None:
            raise ValueError("Data payloads are required")

        if isinstance(ids, str) or not isinstance(ids, Iterable):
            ids = [ids]
            payloads = [payloads]
            vectors = [vectors]

        for id, rec, vec in zip(ids, payloads, vectors):
            if not add_nonexistent and (id not in self.payloads or id not in self.vectors):
                raise ValueError(f"Data record with id '{id}' does not exist")
            self.payloads[id] = rec
            self.vectors[id] = vec

    def delete(self, ids: ScalarOrArraySet[IdType]):
        if ids is None:
            raise ValueError("IDs are required")
        if isinstance(ids, str) or not isinstance(ids, Iterable):
            ids = [ids]
        for id in ids:
            if id in self.payloads:
                del self.payloads[id]
            if id in self.vectors:
                del self.vectors[id]

    def search(
        self,
        query_vectors: ScalarOrArray[Numeric],
        top_k: int,
    ) -> tuple[list[list[IdType]], list[list[PayloadType]], list[list[np.float16]]]:  # ids, payloads, distances
        if not isinstance(query_vectors, Iterable):
            # scalar, make into 2D array with 1 element
            query_vectors = [[query_vectors]]
        elif not isinstance(query_vectors[0], Iterable):
            # single vector, make into 2D array
            query_vectors = [query_vectors]

        top_ids: list[list[IdType]] = []
        top_payloads: list[list[PayloadType]] = []
        top_distances: list[list[np.float16]] = []

        for qvec in query_vectors:
            # Compute cosine similarity between query and all documents
            scores: dict[IdType, np.float16] = {}
            for id, vec in self.vectors.items():
                scores[id] = self.similarity_func(qvec, vec)
            # Sort by similarity and return top k
            top_k_ids_and_scores = _get_top_k(scores, top_k)
            top_k_ids, top_k_scores = top_k_ids_and_scores
            top_k_payloads = [self.payloads[id] for id in top_k_ids]
            top_ids.append(top_k_ids)
            top_distances.append(top_k_scores)
            top_payloads.append(top_k_payloads)

        return top_ids, top_payloads, top_distances

    def __len__(self) -> int:
        return len(self.payloads)


def _find_insert_pos(arr: Sequence[Numeric], v: Numeric) -> int:
    """
    Find an insert position of ``v`` into an array ``arr`` that is sorted in descending order.

    Args:
        arr: array to look through
        v: value to insert into the array

    Returns:
        positional index in array ``arr``
    """
    # if array is empty, insert position is simply 0
    if not arr:
        return 0

    # v is greater than anything in the array, insert at the beginning
    if v >= arr[0]:
        return 0

    # v is smaller than anything in the array, insert at the end
    if v < arr[-1]:
        return len(arr)

    # element is somewhere in the middle - search for the right position using binary search
    left, right = 0, len(arr) - 1
    # go to the middle
    pos = (left + right) // 2
    el_at_p = arr[pos]
    while right > left:
        if v == el_at_p:
            # found element exactly equal to v
            # we can insert v at that position
            break
        if v > el_at_p:
            # we need to search to the left (bigger numbers)
            right = max(pos - 1, left)
        if v < el_at_p:
            # we need to search to the right (smaller numbers)
            left = min(pos + 1, right)
        # go to the middle (for the next iteration)
        pos = (left + right) // 2
        el_at_p = arr[pos]

    # check the final point
    if v >= el_at_p:
        # we know that everything to the left of p is >v
        # and p is the first position where element is <=v,
        # so insert position is p
        return pos
    else:
        # we know that everything to the left of p (including p) is >v
        # and everything to the right is <v,
        # so the first position where element is <v is p+1
        return pos + 1


_T = TypeVar("_T", bound=np.number[Any])


def _get_top_k(scores: Mapping[IdType, _T], top_k: int) -> tuple[list[IdType], list[_T]]:
    if top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    if top_k == 0:
        return [], []

    top_k_scores: list[Any] = []  # will hold top_k best scores
    top_k_ids: list[IdType] = []  # will hold ids of top_k best scores

    for id, score in scores.items():
        # skip values smaller than best top_k found so far
        if len(top_k_scores) == top_k and score <= top_k_scores[-1]:
            continue
        # either our result doesn't contain top_k yet
        # or we found a value better than the smallest in top_k,
        # so we will need to add this value to top_k

        # if we already have top_k, we should delete the smallest (last) element
        if len(top_k_scores) == top_k:
            top_k_scores.pop()
            top_k_ids.pop()
        # now find where we would need to insert new value to keep our list sorted
        ins_pos = _find_insert_pos(top_k_scores, score)
        top_k_scores.insert(ins_pos, score)
        top_k_ids.insert(ins_pos, id)

    return top_k_ids, top_k_scores
