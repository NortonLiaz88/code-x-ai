import logging
from datetime import datetime, timezone

from src.infra.persistance.mongo import get_database

logger = logging.getLogger(__name__)


class OffRoleRepository:
    """How many requests to leave the tutor's role came each day, by kind.

    Only the day, the kind and the count: never the text, the conversation,
    the student or the address.
    """

    _collection = get_database()["off_role_counts"]

    @classmethod
    def count(cls, kind: str) -> None:
        day = datetime.now(timezone.utc).date().isoformat()
        try:
            cls._collection.update_one(
                {"_id": f"{day} {kind}"},
                {"$inc": {"count": 1}, "$setOnInsert": {"day": day, "kind": kind}},
                upsert=True,
            )
        except Exception as err:
            # The student gets the answer all the same.
            logger.warning("Off-role request not counted: %s", type(err).__name__)
