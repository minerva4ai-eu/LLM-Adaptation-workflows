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

from argparse import ArgumentParser
from typing import TYPE_CHECKING

from engine.indexing.registry import AVAILABLE_ENTRIES

if TYPE_CHECKING:
    pass


parser = ArgumentParser(
    description="Data indexer. Reads available scraped urls and stores to vector database"
)

# Index level operations
parser.add_argument(
    "-c",
    "--create",
    action="store_true",
    help="Creates new collections/indexes on db, processes and loads related data. "
    "Iterates over all registered documentation collections. "
    "If collection/index already exists, does nothing."
    "\n\nThis command is be used once, registered collections/indexes are created for the first time."
    "\nEssentially, is serves as the initialization of our database with the first indexes, entries and data.",
)
parser.add_argument(
    "-r",
    "--recreate",
    action="store_true",
    help="Deletes all collections/indexes in db related to collections registered and recreates them "
    "from scratch, reimporting all data from disk. "
    "\nCan be used in combination with --index-name to recreate only a specific index.",
)
parser.add_argument(
    "-u",
    "--update",
    action="store_true",
    help="Imports new data for all registered documentation collections. For each collection,  "
    "check for newly added documents (on disk) and add to db collection/index.",
)
parser.add_argument(
    "-d",
    "--delete",
    action="store_true",
    help="Delete all data and index in db.",
)

# Entry level operations
AVAILABLE_ENTRIES = sorted(AVAILABLE_ENTRIES)
parser.add_argument(
    "--entry-to-create",
    choices=AVAILABLE_ENTRIES,
    help="Run create on index only for given entry. If index does not exist, it will be created.",
)
parser.add_argument(
    "--entry-to-recreate",
    choices=AVAILABLE_ENTRIES,
    help="Run recreate on index only for given entry.",
)
parser.add_argument(
    "--entry-to-delete",
    choices=AVAILABLE_ENTRIES,
    help="Delete all data in index only for given entry.",
)
parser.add_argument(
    "--entry-to-update",
    choices=AVAILABLE_ENTRIES,
    help="Run update on index only for given entry.",
)

# Low level granularity operations
# In specific URLs - (Posibly URL metadata will be migrated/deprecated to another identifier)

parser.add_argument(
    "--recreate-urls",
    type=str,
    help="Recreate URLs in a given index. Provide urls space-separated.",
)


parser.add_argument(
    "--delete-urls",
    nargs="+",
    type=str,
    help="Delete URLs from a given index. Provide urls space-separated.",
)

parser.add_argument(
    "--update-urls-text",
    type=str,
    nargs="+",
    help="""Updates text content of URLs in a given entry. Input can be 'all' meaning all
available URLs in the entry will be examined for changes and updated accordingly.
Otherwise, space-separated URLs can be provided to update only specific URLs.

This functionality in only applied to URLs already in the index with small changes
in text content. Must be combined with acceptable --entry-to-update choices.""",
)

parser.add_argument(
    "--ask-confirmation",
    action="store_true",
    help="Ask for confirmation before executing any operation that modifies the database.",
)

parser.add_argument(
    "--update-embeddings",
    action="store_true",
    help="""Update embeddings for all entries in the database. Useful when the embedding model is changed.
    it can be combined with --entry-to-update to update only a specific entry.""",
)
