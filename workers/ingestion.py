"""Ingestion worker entrypoint.

Uploads are processed synchronously so a successful API response cannot be
returned before extraction, embeddings, and Neo4j graph writes complete.
This worker process can be extended to consume an external durable queue.
"""

import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info(
        "Ingestion worker started; uploads are processed by the API transactionally"
    )
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
