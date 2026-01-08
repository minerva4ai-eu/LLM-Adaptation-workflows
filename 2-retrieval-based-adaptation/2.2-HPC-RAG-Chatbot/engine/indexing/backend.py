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
from collections import defaultdict
from typing import TYPE_CHECKING, List, Literal

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.weaviate import WeaviateVectorStore
from torch import cuda

from config.config import get_config
from engine.utils import get_best_gpu, timeit
from vdb.queries.extract import (
    check_collection_exists,
    check_url_exists,
    get_all_entry_names,
    get_all_index_names,
    get_entry_urls,
    get_url_data,
)
from vdb.queries.load import delete_url
from vdb.schema import delete_collection
from vdb.weaviate_client import get_client

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import weaviate.collections.classes.internal.Object as WeaviateObject
    from llama_index.core.schema import Node

    from engine.indexing.indexers.types import INDEX_TYPE_HANDLERS

logger = logging.getLogger(__name__)


def check_document_exists(doc_nodes: list["Node"], db_nodes: list["Node"]) -> bool:
    """
    Receives a list of Nodes that belong to the same Document.
    Makes sure if the Document passed structure exists the same in the Vector DB index.

    If at least one of the subsections (url+href) does not exist in the index,
    Returns True if the Document exists, False otherwise.
    """

    doc_subsections = [
        {
            "url": node.metadata["url"],
            "href": node.metadata["href"] if node.metadata["href"] else "",
        }
        for node in doc_nodes
    ]

    document_nodes_in_db = list(set([d["href"] for d in db_nodes]))

    subsection_exists = []
    for subsection in doc_subsections:
        if subsection["href"] in document_nodes_in_db:
            subsection_exists.append(True)
            continue
        subsection_exists.append(False)

    if len(doc_subsections) == sum(subsection_exists) == len(db_nodes):
        return True

    return False


def create_indexes(sources: list["INDEX_TYPE_HANDLERS"], **kwargs):
    grouped_by_index = defaultdict(list)
    for handler in sources:
        grouped_by_index[handler.index_name].append(handler)

    for index_name, handlers in grouped_by_index.items():
        if check_collection_exists(index_name):
            logger.info(f"⚠️ Index '{index_name}' already exists. Skipping creation...")
            continue

        logger.info(f"🚀 Creating index '{index_name}' for entries:")
        for h in handlers:
            logger.info(f" - {h.entry_name}")

            h.index(mode="create", **kwargs)


def create_entry(entry_name: str, sources: list["INDEX_TYPE_HANDLERS"], **kwargs):
    entry_found = False
    for handler in sources:
        if handler.entry_name == entry_name:
            entry_found = True
            handler.index(mode="create", **kwargs)
            break

    if not entry_found:
        logger.error(f"❌ Entry '{entry_name}' not found in any index. Skipping...")
        raise ValueError("Entry not found in DB!")

    return


def update_indexes(
    sources: list["INDEX_TYPE_HANDLERS"],
    mode: Literal["update", "update-text", "update-embeddings"] = "update",
    **kwargs,
):
    grouped_by_index: dict[list[INDEX_TYPE_HANDLERS]] = defaultdict(list)
    for handler in sources:
        grouped_by_index[handler.index_name].append(handler)

    for index_name, handlers in grouped_by_index.items():
        if not check_collection_exists(index_name):
            logger.info(f"⚠️ Index '{index_name}' does not exist. Cannot update.")
            continue

        for h in handlers:
            logger.info(f"🔄 Updating index '{index_name}' for:  '{h.entry_name}'")

            h.index(mode=mode, **kwargs)


def dbNode2docNode(
    weaviateObject: "WeaviateObject", document_node: TextNode
) -> TextNode:
    """
    Assigns db identifiers to equivelant newly updated document node.
    Serves the purpose of maintaineing the same UUIDs when updating nodes in the DB, because of changes in text.

    Args:
        weaviateObject (WeaviateObject): The Weaviate object from the database.
        document_node (TextNode): The newly created document node with updated text.
    """
    document_node.metadata["id_"] = str(weaviateObject.uuid)
    document_node.metadata["document_id"] = str(
        weaviateObject.properties["document_id"]
    )
    document_node.metadata["doc_id"] = str(weaviateObject.properties["doc_id"])

    return document_node


def nodes_update_timestamps(
    nodes: dict[str, dict] | list["TextNode"],
    mode: Literal["create", "update", "recreate", "update-text"],
) -> List[TextNode]:
    from datetime import datetime

    property_to_update = None
    if mode in ["create"]:
        property_to_update = "creation_time"
    elif mode in ["recreate"]:
        property_to_update = "last_recreate_time"
    elif mode in ["update"]:
        property_to_update = "last_update_time"
    elif mode in ["update-text"]:
        property_to_update = "last_update_text_time"
    elif mode in ["update-embeddings"]:
        property_to_update = "last_update_embeddings_time"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(nodes, dict):
        for nid in nodes.keys():
            nodes[nid][property_to_update] = timestamp
        return nodes

    for node in nodes:
        if not isinstance(node, TextNode):
            raise ValueError("Node is not of type TextNode!")
        node.metadata[property_to_update] = timestamp
    return nodes


def get_object_text_to_embed(obj: "WeaviateObject", text_field: str = "text") -> str:
    import json

    node_content = json.loads(obj.properties["_node_content"])
    metadata_str = "\n".join(
        [
            node_content["metadata_template"].format(key=k, value=v)
            for k, v in node_content["metadata"].items()
            if k not in node_content["excluded_embed_metadata_keys"]
        ]
    )
    text = node_content["text_template"].format(
        metadata_str=metadata_str, content=obj.properties[text_field]
    )
    return text


def recreate_text_from_documents(
    documents: list[Document],
    pipeline: IngestionPipeline,
    index_name: str,
    device: str = "cpu",
    mode: Literal["recreate"] = "recreate",
):
    import copy

    tmp_pipeline = copy.deepcopy(pipeline)
    tmp_pipeline.transformations = [pipeline.transformations[0]]

    vdbclient = get_client()
    if cuda.is_available():
        device = f"cuda:{get_best_gpu(min_required_mem=0)}"
    try:
        if isinstance(documents[0], Document):
            documents = [documents]

        embed_model = HuggingFaceEmbedding(
            model_name=get_config().hf_embed_path, device=device
        )

        docs_to_recreate = []
        urls_to_recreate = []
        # Find document-nodes in DB that have been altered on disk and need to be updated
        # Delete all related nodes in db and recreate them
        for doc_collection in documents:
            doc_db_objs = get_url_data(
                doc_collection[0].metadata["url"],
                collection=index_name,
            )

            nodes = tmp_pipeline.run(documents=doc_collection, show_progress=False)

            # If document structure has changed, mark for recreation
            if not check_document_exists(
                nodes, [obj.properties for obj in doc_db_objs]
            ):
                logger.warning(
                    f"!WARNING! Document structure for URL '{doc_collection[0].metadata['url']}' on index {index_name} has changed and must be recreated and reimported! Skipping..."
                )
                docs_to_recreate.append(doc_collection)
                urls_to_recreate.append(doc_collection[0].metadata["url"])
                continue

            # If text has changed in at least one node, mark for recreation
            document_text_altered = False
            for i, (doc_node, doc_db_obj) in enumerate(
                zip(
                    sorted(nodes, key=lambda x: x.text),
                    sorted(doc_db_objs, key=lambda x: x.properties["text"]),
                )
            ):
                if doc_node.text != doc_db_obj.properties["text"]:
                    logger.info(
                        f"Changes detected in text for node {i} with href '{doc_node.metadata['href']}' in URL '{doc_node.metadata['url']}'"
                    )

                    document_text_altered = True
                    break

                # logger.info(
                #    f"Text remains the same for node {i} with href '{doc_node.metadata['href']}' in URL '{doc_node.metadata['url']}'"
                # )
            if not document_text_altered:
                logger.info(
                    f"No changes detected in any of the nodes for URL '{doc_collection[0].metadata['url']}'. Skipping update..."
                )
                continue
            logger.info(
                f"Changes detected in nodes for URL '{doc_collection[0].metadata['url']}'. Marking for recreation..."
            )
            docs_to_recreate.append(doc_collection)
            urls_to_recreate.append(doc_collection[0].metadata["url"])

        nodes_to_recreate = []
        for doc_collection in docs_to_recreate:
            nodes = pipeline.run(documents=doc_collection, show_progress=True)
            nodes_to_recreate.extend(nodes)

        vector_store = WeaviateVectorStore(
            weaviate_client=vdbclient,
            index_name=index_name,
        )

        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        logger.info("Loading to DB...")

        nodes_to_recreate = nodes_update_timestamps(nodes_to_recreate, mode)

        delete_urls_from_index(
            index_name=index_name,
            urls=urls_to_recreate,
            ask_confirmation=False,
        )

        logger.info(
            f"Recreating {len(nodes_to_recreate)} nodes for {len(docs_to_recreate)} documents..."
        )

        _ = VectorStoreIndex(
            nodes_to_recreate,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True,
        )
    finally:
        vdbclient.close()
    return


def update_text_from_documents(
    documents: list[Document] | list[list[Document]],
    pipeline: IngestionPipeline,
    index_name: str,
    mode: Literal["update-text", "update-embeddings"],
    device: str = "cpu",
):
    """
    This function accepts a list of documents read on disk, processes them into nodes using
    provided pipeline, and updates the text property of the nodes in the Weaviate index.

    Only the text property is updated, and only if the structure of the document (i.e., the
    nodes generated from it) matches the existing structure in the index. If the structure
    has changed (e.g., different number of nodes, different hrefs), the function will
    skip updating that document and log a warning.

    Function assumes that the first step of the pipeline is responsible for parsing
    the documents into nodes, and subsequent steps are for transformations that are
    not needed for this operation.

    Finally, the function uses the HuggingFace embedding model specified in the config
    to generate embeddings for the updated text, and updates the nodes in the Weaviate index.

    """

    import copy

    tmp_pipeline = copy.deepcopy(pipeline)
    tmp_pipeline.transformations = [pipeline.transformations[0]]

    vdbclient = get_client()
    if cuda.is_available():
        device = f"cuda:{get_best_gpu(min_required_mem=0)}"
    try:
        # if isinstance(documents[0], Document):
        #    documents = [documents]

        embed_model = HuggingFaceEmbedding(
            model_name=get_config().hf_embed_path, device=device
        )

        # Find document-nodes in DB that have been altered on disk and need to be updated
        # Delete all related nodes in db and recreate them
        nodes_to_update: dict[str, dict] = {}
        documents_corrupted = []

        for doc_collection in documents:
            if isinstance(doc_collection, list):
                doc_url = doc_collection[0].metadata["url"]
            else:
                doc_url = doc_collection.metadata["url"]
            doc_db_objs = get_url_data(
                doc_url,
                collection=index_name,
            )

            if mode == "update-embeddings":
                # Only update embeddings for all nodes in the document

                for doc_db_obj in doc_db_objs:
                    text_to_embed = get_object_text_to_embed(doc_db_obj)
                    nodes_to_update[str(doc_db_obj.uuid)] = {
                        "text_to_embed": text_to_embed,
                    }
                continue
            if isinstance(doc_collection, Document):
                doc_collection = [doc_collection]
            nodes = tmp_pipeline.run(documents=doc_collection, show_progress=False)

            if not check_document_exists(
                nodes, [obj.properties for obj in doc_db_objs]
            ):
                logger.warning(
                    f"!WARNING! Document structure for URL '{doc_url}' on index {index_name} has changed and must be recreated and reimported! Skipping..."
                )
                documents_corrupted.append(doc_url)
                continue

            logger.info(
                f"{len(nodes)} nodes produced by {len(doc_collection)} documents..."
            )

            for i, (doc_node, doc_db_obj) in enumerate(
                zip(
                    sorted(nodes, key=lambda x: x.text),
                    sorted(doc_db_objs, key=lambda x: x.properties["text"]),
                )
            ):
                if doc_node.text == doc_db_obj.properties["text"]:
                    # logger.info(
                    #    f"Text remains the same for node {i} with href '{doc_node.metadata['href']}' in URL '{doc_node.metadata['url']}'"
                    # )
                    continue
                logger.info(
                    f"Changes detected in text for node {i} with href '{doc_node.metadata['href']}' in URL '{doc_node.metadata['url']}'"
                )
                updated_node = doc_node
                updated_node = dbNode2docNode(doc_db_obj, updated_node)
                text_to_embed = get_object_text_to_embed(doc_db_obj)
                nodes_to_update[str(doc_db_obj.uuid)] = {
                    "text": doc_db_obj.properties["text"],
                    "text_to_embed": text_to_embed,
                }
            if not nodes_to_update:
                logger.info(
                    f"No changes detected in any of the nodes for URL '{doc_url}'. Skipping update..."
                )
                continue

        nodes_to_update = nodes_update_timestamps(nodes_to_update, mode)

        # Load to database for each node
        properties_to_exclude = ["text_to_embed"]
        for nid, properties in nodes_to_update.items():
            logger.info(f"Updating node {nid} in Weaviate...")

            vdbclient.collections.get(index_name).data.update(
                uuid=nid,
                properties={
                    k: v
                    for k, v in properties.items()
                    if k not in properties_to_exclude
                }
                if properties
                else None,  # Only update if there are properties to update
                vector=embed_model.get_text_embedding(properties["text_to_embed"]),
            )

        logger.info(f"Finished updating nodes for index {index_name}..")
        if documents_corrupted:
            logger.warning(f"Found {len(documents_corrupted)} corrupted documents:")
            for doc in documents_corrupted:
                logger.warning(f" - {doc}")
    finally:
        vdbclient.close()
    return


@timeit
def update_index_from_documents(
    documents: list[Document] | list[list[Document]],
    pipeline: IngestionPipeline,
    index_name: str,
    device: str = "cpu",
    mode: Literal["create", "update", "recreate"] = "update",
):
    vdbclient = get_client()
    if cuda.is_available():
        device = f"cuda:{get_best_gpu(min_required_mem=0)}"
    try:
        # if isinstance(documents[0], Document):
        #    documents = [documents]

        embed_model = HuggingFaceEmbedding(
            model_name=get_config().hf_embed_path, device=device
        )

        for doc_collection in documents:
            if mode == "update":
                if check_url_exists(doc_collection[0].metadata["url"], device):
                    logger.info(
                        f"URL '{doc_collection[0].metadata['url']}' already in DB index {index_name}, skipping..."
                    )
                    continue
            if isinstance(doc_collection, Document):
                doc_collection = [doc_collection]
            nodes = pipeline.run(documents=doc_collection, show_progress=True)

            logger.info(
                f"{len(nodes)} nodes produced by {len(doc_collection)} documents..."
            )
            vector_store = WeaviateVectorStore(
                weaviate_client=vdbclient,
                index_name=index_name,
            )

            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            logger.info("Loading to DB...")
            if mode == "recreate":
                urls_to_recreate = list(
                    set([doc.metadata["url"] for doc in doc_collection])
                )

                delete_urls_from_index(
                    index_name=index_name,
                    urls=urls_to_recreate,
                    ask_confirmation=False,
                )

            nodes = nodes_update_timestamps(nodes, mode)

            _ = VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=True,
            )

    finally:
        vdbclient.close()
    return


def recreate_indexes(sources: list["INDEX_TYPE_HANDLERS"], **kwargs):
    grouped_by_index: dict[str, list[INDEX_TYPE_HANDLERS]] = defaultdict(list)
    for handler in sources:
        grouped_by_index[handler.index_name].append(handler)

    for index_name, handlers in grouped_by_index.items():
        logger.info(f"\n♻️ Recreating index '{index_name}' for:")
        if check_collection_exists(index_name):
            logger.info(f"Deleting existing index '{index_name}'...")
            delete_collection(collection=index_name)

        for h in handlers:
            logger.info(f" - {h.entry_name}")

            h.index(mode="recreate", **kwargs)


def recreate_entry(sources: list["INDEX_TYPE_HANDLERS"], **kwargs):
    for handler in sources:
        confirmation = input(
            f"Are you sure you want to RECREATE the entry '{handler.entry_name}'?"
            " This will DELETE all existing data for the entry and reimport it."
            " \nThis action cannot be undone. (yes/no): "
        )
        if confirmation.strip().lower() != "yes":
            logger.info("❌ Entry recreation canceled.")
            return
        logger.info(
            f"\n♻️ Recreating entry '{handler.entry_name}' in index '{handler.index_name}'"
        )
        handler.index(mode="recreate", **kwargs)
        break

    return


def recreate_urls(sources: list["INDEX_TYPE_HANDLERS"], urls: list[str]):
    for s in sources:
        handler = s()
        for url in urls:
            if not check_url_exists(url, handler.index_name):
                logger.error(
                    f"❌ URL '{url}' not found in index '{handler.index_name}'. Skipping..."
                )
                raise ValueError("URL not found in DB!")

        logger.info(
            f"\n♻️ Recreating URLs in entry '{handler.entry_name}' in index '{handler.index_name}'"
        )
        handler.index(mode="recreate", urls=urls)


def delete_indexes(sources: list["INDEX_TYPE_HANDLERS"], indexes_names: list[str] = []):
    delete_indexes = set()

    valid_indexes = set(handler.index_name for handler in sources)
    indexes_to_delete = valid_indexes.copy()
    if indexes_names:
        for index_name in indexes_names:
            if index_name not in valid_indexes:
                logger.info(
                    f"⚠️ Index '{index_name}' is not a valid index name. Valid names are: {valid_indexes}. Skipping."
                )
                raise ValueError("Invalid index name!")
        indexes_to_delete = set(indexes_names)

    for index_name in indexes_to_delete:
        if index_name in delete_indexes:
            continue

        if not check_collection_exists(index_name):
            logger.info(f"⚠️ Index '{index_name}' does not exist in database. Skipping.")
            continue

        confirmation = input(
            f"Are you sure you want to delete the index '{index_name}'? This action cannot be undone. (yes/no): "
        )

        if confirmation.strip().lower() == "yes":
            logger.info(f"🗑️ Deleting index '{index_name}'")
            delete_collection(collection=index_name)
            delete_indexes.add(index_name)
        else:
            logger.info(f"❌ Deletion of index '{index_name}' canceled.")


def delete_entry(entry_name: str, ask_confirmation: bool = True):
    entry_found = False
    db_index = None
    for index_name in get_all_index_names():
        if entry_name not in get_all_entry_names(index_name):
            continue
        entry_found = True
        db_index = index_name

    if not entry_found:
        logger.error(f"❌ Entry '{entry_name}' not found in any index. Skipping...")
        raise ValueError("Entry not found in DB!")

    if ask_confirmation:
        confirmation = input(
            f"Are you sure you want to delete the entry '{entry_name}' from index '{db_index}'? This action cannot be undone. (yes/no): "
        )
        while confirmation.strip().lower() not in ["yes", "no"]:
            confirmation = input("Please enter 'yes' or 'no': ")

    logger.info(f"🗑️ Deleting entry '{entry_name}' from index '{db_index}'")

    delete_urls_from_index(
        db_index, get_entry_urls(db_index, entry_name), ask_confirmation=False
    )

    return


def delete_urls_from_index(
    index_name: str, urls: list[str], ask_confirmation: bool = True
):
    for url in urls:
        if check_url_exists(url, index_name):
            if ask_confirmation:
                confirmation = input(
                    f"Are you sure you want to delete the URL '{url}' from index '{index_name}'? This action cannot be undone. (yes/no): "
                )
                while confirmation.strip().lower() not in ["yes", "no"]:
                    confirmation = input("Please enter 'yes' or 'no': ")

                if confirmation.strip().lower() != "yes":
                    logger.info(f"❌ Deletion of URL '{url}' canceled.")
                    continue

            logger.info(f"🗑️ Deleting URL '{url}' from index '{index_name}'")
            delete_url(
                index_name,
                url,
            )
            logger.info(f"✅ URL '{url}' deleted from index '{index_name}'.")
        else:
            logger.info(
                f"❌ URL '{url}' not found in index '{index_name}'. Skipping..."
            )


def delete_urls(
    sources: list["INDEX_TYPE_HANDLERS"], urls: list[str], ask_confirmation: bool = True
):
    index_urls = {}
    for handler in sources:
        if handler.index_name not in index_urls:
            index_urls[handler.index_name] = []
        index_urls[handler.index_name].extend(
            [
                entry_url
                for entry_url in get_entry_urls(handler.index_name, handler.entry_name)
                if entry_url in urls
            ]
        )

    faulty_urls = []
    for index_name, urls in index_urls.items():
        if not urls:
            logger.info(f"⚠️ No URLs to delete in index '{index_name}'. Skipping...")
            continue
        for url in urls:
            if not check_url_exists(url, index_name):
                logger.warning(
                    f"❌ URL '{url}' not found in index '{index_name}'. Skipping..."
                )
                faulty_urls.append(url)
            if ask_confirmation:
                confirmation = input(
                    f"Are you sure you want to delete the URL '{url}' from index '{index_name}'? This action cannot be undone. (yes/no): "
                )
                while confirmation.strip().lower() not in ["yes", "no"]:
                    confirmation = input("Please enter 'yes' or 'no': ")

                if confirmation.strip().lower() != "yes":
                    logger.info(f"❌ Deletion of URL '{url}' canceled.")
                    continue

            logger.info(f"🗑️ Deleting URL '{url}' from index '{index_name}'")
            delete_url(
                index_name,
                url,
            )
            logger.info(f"✅ URL '{url}' deleted from index '{index_name}'.")

    logger.warning(f"Found {len(faulty_urls)} faulty URLs:")
    for url in faulty_urls:
        logger.warning(f" - {url}")


# DEPRECATED code - But might be useful in the future
def get_index(
    index_name: str,
    streaming: bool = False,
    device: str = "cpu",
):
    vdbclient = get_client()

    embed_model = HuggingFaceEmbedding(
        model_name=get_config().hf_embed_path, device=device
    )
    vector_store = WeaviateVectorStore(
        weaviate_client=vdbclient,
        index_name=index_name,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=embed_model,
        streaming=streaming,
    )

    return index