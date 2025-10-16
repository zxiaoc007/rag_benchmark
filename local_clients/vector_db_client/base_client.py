from abc import ABC
from abc import abstractmethod
from typing import Any
from typing import Generic
from typing import TypeVar

from .typing import Numeric
from .typing import OrderedIterable
from .typing import ScalarOrArray
from .typing import ScalarOrArraySet

IdType = TypeVar("IdType", bound=Any, covariant=True)
PayloadType = TypeVar("PayloadType", bound=Any, covariant=True)


class BaseVectorDBClient(ABC, Generic[IdType, PayloadType]):
    @abstractmethod
    def add(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ) -> None:
        """
        Add object(s) to index/database.

        Args:
            vectors: a 2D array of vectors

            ids: an optional list or array of ids.

                If not provided, this means that records are simply appended sequentially,
                and can only be referenced by their positions.

            payloads: an optional list or array of data payload records.
                Type of these records depends on specific implementation.

                If not provided, this means that vector DB only stores vector index,
                and no data associated with those vectors.
        """
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None = None,
        add_nonexistent: bool = False,
    ) -> None:
        """
        Update data in database and index.

        Args:
            vectors: a 2D array of vectors

            ids: an optional list or array of ids.

                If not provided, this means that records are simply appended sequentially,
                and can only be referenced by their positions.

            payloads: an optional list or array of data payload records.
                Type of these records depends on specific implementation.

                If not provided, this means that vector DB only stores vector index,
                and no data associated with those vectors.

            add_nonexistent: a ``True/False`` flag indicating whether nonexistent data records should be created.

                If ``True``, any records with ids that don't exist in the database, will be added to
                the database and index.

                If ``False``, ids of all records must already be present in the database, and if they don't,
                an error will be raised.

        Raises:
            KeyError: if ``add_nonexistent == True`` and some ids don't exist in the database
        """
        raise NotImplementedError

    @abstractmethod
    def delete(self, ids: ScalarOrArraySet[IdType]) -> None:
        """
        Delete data with specified ids from the database and index.

        Args:
            ids: a list of ids to delete data for
        """
        raise NotImplementedError

    @abstractmethod
    def get(self, ids: ScalarOrArray[IdType]) -> ScalarOrArray[PayloadType]:
        """
        Get object with specified ids

        Args:
            ids: a sequence (list) of ids to retrieve payloads for

        Returns:
            A list or array of data records (payloads) corresponding to the requested ids.
        """
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vectors: ScalarOrArray[Numeric],
        top_k: int,
    ) -> tuple[
        OrderedIterable[OrderedIterable[IdType]],  # ids
        OrderedIterable[OrderedIterable[PayloadType]] | None,  # payloads
        OrderedIterable[OrderedIterable[Numeric]],  # distances
    ]:
        """
        Search index and database for ``top_k`` nearest neighbours of each query vector.
        Neighbours are sorted from closest to farthest.

        .. note::

            If ``top_k`` is greater than total number of documents in the database,
            all documents are returned in order of closest to farthest,
            and search result for each query will contain less than ``top_k`` documents.

        Args:
            query_vectors: a 2D array of query vectors (or any data structure convertible to it, e.g. list of lists)
            top_k: number of nearest neighbours to return for each query vector.

        Returns:
            3 values

            * a 2D list/array (n_query_vectors x top_k) of ids of nearest vectors
            * a 2D list/array (n_query_vectors x top_k) of their payloads.
              If database doesn't have payloads (it simply stores vector index), this value will be ``None``
            * a 2D list/array (n_query_vectors x top_k) of similarity scores or distances
              from the requested query vectors.
              Usage of distances vs similarity scores depends on the database/index settings.

            .. note::

                If ``top_k`` is greater than total number of documents in the database,
                the ``top_k`` in the array sizes above should be replaced by total number of documents,
                so more accurate array sizes are (``n_query_vectors x min(top_k, total_n_documents)``).
        """
        raise NotImplementedError

    def __len__(self) -> int:
        """
        Length of the object returned through ``len(obj)``.

        Represents number of records in the database.
        """
        raise NotImplementedError
