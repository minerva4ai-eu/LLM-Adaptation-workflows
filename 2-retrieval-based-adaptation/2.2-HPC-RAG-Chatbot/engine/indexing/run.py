# This file is part of HPC-RAG software package
# Copyright (C) by the BSC-Support Team, see www.bsc.es
# 
# HPC-RAG is free software: you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 3
# of the License, or (at your option) any later version.
# 
# HPC-RAG is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with HPC-RAG. If not, see <http://www.gnu.org/licenses/>.

import logging
from typing import TYPE_CHECKING

from engine.indexing.args import parser
from engine.indexing.backend import (
    create_entry,
    create_indexes,
    delete_entry,
    delete_indexes,
    delete_urls,
    recreate_entry,
    recreate_indexes,
    recreate_urls,
    update_indexes,
)
from engine.indexing.indexers.types import (
    INDEX_HANDLERS,
)
from engine.indexing.registry import DOCUMENTATION_COLLECTIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(module)s | %(funcName)s | %(message)s",
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from engine.indexing.indexers.types import INDEX_TYPE_HANDLERS


class NotDocumentationHandlerError(Exception):
    def __init__(
        self,
    ):
        super().__init__("No valid documentation handler found!")


def filter_documentation(
    documentation_collections: dict[str, "INDEX_TYPE_HANDLERS"],
    index_name: str = None,
    entry_name: str = None,
) -> list["INDEX_TYPE_HANDLERS"]:
    """
    Filter the documentation collections based on index name and/or entry name.
    If no filters are provided, all collections are returned grouped by index.

    If index_name is provided, only collections with that index name are returned.
    If entry_name is provided, only collections with that entry name are returned.
    If both are provided, collections matching both criteria are returned.
    """
    collections_to_process = []

    available_index_entries: dict[str, list[str]] = {}
    for handler in documentation_collections.values():
        if handler.index_name not in available_index_entries.keys():
            available_index_entries[handler.index_name] = []
        available_index_entries[handler.index_name].append(handler.entry_name)

    available_entries = [
        entry
        for index_entries in available_index_entries.values()
        for entry in index_entries
    ]

    if index_name and index_name not in available_index_entries.keys():
        raise ValueError(
            f"Index '{index_name}' not found in available documentation indexes!"
            + f"Valid indexes are: {available_index_entries.keys()}"
            + "Exiting..."
        )

    if entry_name and entry_name not in available_entries:
        raise ValueError(
            f"Entry '{entry_name}' not found in available documentation entries!"
            + f"Valid entries are: {available_entries}"
            + "Exiting..."
        )

    for collection_name, handler in documentation_collections.items():
        if not isinstance(handler, INDEX_HANDLERS):
            logger.error(
                f"Collection's '{collection_name}' handler {handler} is not a valid 'DOC_TYPE_HANDLER'."
                + f"Valid handlers are: {INDEX_HANDLERS}. Skipping..."
            )
            raise ValueError("Invalid handler type!")
    collections_to_process = list(documentation_collections.values())

    if index_name:
        collections_to_process = [
            h for h in collections_to_process if h.index_name == index_name
        ]
    if entry_name:
        collections_to_process = [
            h for h in collections_to_process if h.entry_name == entry_name
        ]

    if not collections_to_process:
        raise NotDocumentationHandlerError()

    return collections_to_process


if __name__ == "__main__":
    args = parser.parse_args()

    if args.create:
        logger.info("Creating indexes and importing...")
        sources = filter_documentation(DOCUMENTATION_COLLECTIONS)
        create_indexes(sources=sources)

    elif args.update:
        logger.info("Updating indexes...")
        sources = filter_documentation(DOCUMENTATION_COLLECTIONS)
        update_indexes(sources=sources)

    elif args.recreate:
        logger.info("Recreating indexes and reimporting data...")
        sources = filter_documentation(DOCUMENTATION_COLLECTIONS)
        recreate_indexes(sources=sources)
    elif args.recreate_urls:
        urls = args.recreate_urls.strip().split(" ")
        if not args.entry_to_recreate:
            raise Exception(
                "--recreate-urls must be combined with --entry-to-recreate! Exiting..."
            )
        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_recreate
        )

        recreate_urls(sources, urls=urls)

    elif args.delete:
        logger.info("Deleting indexes...")
        sources = filter_documentation(DOCUMENTATION_COLLECTIONS)
        delete_indexes(sources=sources)
    elif args.delete_urls:
        urls = args.delete_urls

        sources = filter_documentation(DOCUMENTATION_COLLECTIONS)
        logger.info("Deleting urls...")
        delete_urls(sources, urls=urls, ask_confirmation=args.ask_confirmation)

    elif args.update_urls_text:
        # raise Exception("Option '--update-urls-text' is temporarily disabled!")
        if not args.entry_to_update:
            raise Exception(
                "--update-urls-text must be combined with --entry-to-update! Exiting..."
            )

        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_update
        )

        if not sources:
            raise Exception(
                f"No valid entry found for '{args.entry_to_update}'! Exiting..."
            )
        if len(args.update_urls_text) == 1 and args.update_urls_text[0] == "all":
            logger.info(
                f"Updating text for all URLs in entry {args.entry_to_update}..."
            )
            update_indexes(sources=sources, mode="update-text")
        else:
            urls = args.update_urls_text
            logger.info(
                f"Updating text for {len(urls)} URLs in entry {args.entry_to_update}..."
            )
            for url in urls:
                logger.info(f" - {url}")
            update_indexes(sources=sources, mode="update-text", urls=urls)

    elif args.update_embeddings:
        logger.info("Updating embeddings for all entries in the database...")
        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_update
        )
        update_indexes(sources=sources, mode="update-embeddings")
    elif args.entry_to_create:
        entry = args.entry_to_create
        logger.info(f"Creating index for entry: {entry}")
        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_create
        )
        create_indexes(sources=sources)
        create_entry(sources=sources, entry_name=entry)
    elif args.entry_to_recreate:
        entry = args.entry_to_recreate
        logger.info(f"Recreating index for entry: {entry}")
        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_recreate
        )

        recreate_entry(sources=sources, entry_name=entry)
    elif args.entry_to_update:
        entry = args.entry_to_update
        logger.info(f"Updating index for entry: {entry}")
        sources = filter_documentation(
            DOCUMENTATION_COLLECTIONS, entry_name=args.entry_to_update
        )
        update_indexes(sources=sources)
    elif args.entry_to_delete:
        entry = args.entry_to_delete
        logger.info(f"Deleting from index for entry: {entry}")
        delete_entry(entry_name=entry)
    else:
        raise Exception("No valid action input argument provided! Exiting...")

    logger.info("Finished successfully!Exiting...")
