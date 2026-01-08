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

import weaviate.classes as wvc
from tqdm import tqdm
from weaviate.client import WeaviateClient
from weaviate.collections import Collection

from vdb.weaviate_client import get_client

DB_INDEX_NAME = "DocumentationPage_Index"

"""
Purpose of this script is to migrate/copy a Weaviate collection from one instance to another,
copying both the schema/configuration and the data.
Target instance is assumed to be empty (no existing collections).
"""


def create_collection(
    client_target: WeaviateClient,
    collection_source: Collection,
    target_collection_name: str = None,
):
    """
    Creates a collection on the target client using the schema and configuration
    from an existing source collection.

    Args:
        client_target: The target Weaviate client where the collection will be created
        collection_source: The source collection to copy configuration from
        target_collection_name: Name for the new collection (defaults to source collection name)

    Returns:
        The created collection object
    """
    # Use source collection name if target name not provided
    if target_collection_name is None:
        target_collection_name = collection_source.name

    # Get the source collection's configuration
    source_config = collection_source.config.get()

    print(f"Source config type: {type(source_config)}")
    print(
        f"Available attributes: {[attr for attr in dir(source_config) if not attr.startswith('_')]}"
    )

    # Extract configuration parameters
    raw_properties = (
        source_config.properties if hasattr(source_config, "properties") else None
    )

    # Convert properties to the correct format for collection creation
    properties = None
    if raw_properties:
        properties = []
        for prop in raw_properties:
            # Convert internal _Property objects to wvc.config.Property objects
            # Only include attributes that exist and are not None
            property_kwargs = {
                "name": prop.name,
                "data_type": prop.data_type,
            }

            # Add optional attributes if they exist and are not None
            optional_attrs = [
                "description",
                "vectorize_property_name",
                "tokenization",
                "index_filterable",
                "index_searchable",
                "index_range_filters",
            ]

            for attr in optional_attrs:
                if hasattr(prop, attr):
                    value = getattr(prop, attr)
                    if value is not None:
                        property_kwargs[attr] = value

            property_config = wvc.config.Property(**property_kwargs)
            properties.append(property_config)

    print(
        f"Collection properties: {type(properties)} {type(properties[0]) if properties else 'None'}"
    )

    # Extract and convert other configurations
    # Note: For most configs, we need to extract the underlying values rather than pass the config objects directly
    raw_vectorizer_config = (
        source_config.vectorizer_config
        if hasattr(source_config, "vectorizer_config")
        else None
    )
    print(
        f"Raw vectorizer config: {type(raw_vectorizer_config)}, {raw_vectorizer_config}"
    )

    vectorizer_config = None
    if raw_vectorizer_config and hasattr(raw_vectorizer_config, "vectorizer"):
        # Extract vectorizer type and configuration details
        vectorizer_name = raw_vectorizer_config.vectorizer
        print(f"Vectorizer name: {vectorizer_name}")
        if vectorizer_name == "text2vec-openai":
            vectorizer_config = wvc.config.Configure.Vectorizer.text2vec_openai()
        elif vectorizer_name == "text2vec-huggingface":
            vectorizer_config = wvc.config.Configure.Vectorizer.text2vec_huggingface()
        elif vectorizer_name == "none":
            vectorizer_config = wvc.config.Configure.Vectorizer.none()
        # Add more vectorizer types as needed

    raw_generative_config = (
        source_config.generative_config
        if hasattr(source_config, "generative_config")
        else None
    )
    print(
        f"Raw generative config: {type(raw_generative_config)}, {raw_generative_config}"
    )

    generative_config = None
    if raw_generative_config and hasattr(raw_generative_config, "generative"):
        # Extract generative type and configuration details
        generative_name = raw_generative_config.generative
        print(f"Generative name: {generative_name}")
        if generative_name == "openai":
            generative_config = wvc.config.Configure.Generative.openai()
        elif generative_name == "cohere":
            generative_config = wvc.config.Configure.Generative.cohere()
        # Add more generative types as needed

    raw_multi_tenancy_config = (
        source_config.multi_tenancy_config
        if hasattr(source_config, "multi_tenancy_config")
        else None
    )
    print(
        f"Raw multi-tenancy config: {type(raw_multi_tenancy_config)}, {raw_multi_tenancy_config}"
    )

    multi_tenancy_config = None
    if raw_multi_tenancy_config and hasattr(raw_multi_tenancy_config, "enabled"):
        multi_tenancy_config = wvc.config.Configure.multi_tenancy(
            enabled=raw_multi_tenancy_config.enabled
        )

    raw_replication_config = (
        source_config.replication_config
        if hasattr(source_config, "replication_config")
        else None
    )
    print(
        f"Raw replication config: {type(raw_replication_config)}, {raw_replication_config}"
    )

    replication_config = None
    if raw_replication_config and hasattr(raw_replication_config, "factor"):
        replication_config = wvc.config.Configure.replication(
            factor=raw_replication_config.factor
        )

    # For index configs, we typically don't need to recreate them as they use defaults
    # But we can extract them if needed
    inverted_index_config = None
    vector_index_config = None

    # Create the collection with the extracted configuration
    target_collection = client_target.collections.create(
        name=target_collection_name,
        properties=properties,
        vectorizer_config=vectorizer_config,
        generative_config=generative_config,
        multi_tenancy_config=multi_tenancy_config,
        replication_config=replication_config,
        inverted_index_config=inverted_index_config,
        vector_index_config=vector_index_config,
    )

    return target_collection


def migrate_data(collection_src: Collection, collection_tgt: Collection):
    with collection_tgt.batch.fixed_size(batch_size=1) as batch:
        for obj in tqdm(collection_src.iterator(include_vector=True)):
            # Handle vector data - check if source has named vectors
            vector_data = obj.vector

            # If source has named vectors (dict with "default" key), extract the default vector
            # since target collection is configured without multiple named vectors
            if isinstance(vector_data, dict) and "default" in vector_data:
                vector_data = vector_data["default"]

            batch.add_object(
                properties=obj.properties,
                vector=vector_data,
                uuid=obj.uuid,
            )

    return True


try:
    client_src = get_client(host="localhost", port=3330, grpc_port=50050)

    client_tgt = get_client()

    print("Got clients...")

    # Get source collection first to extract its configuration
    collection_src = client_src.collections.get(DB_INDEX_NAME)
    print("Got source collection")

    # Create collection on target client using source collection's configuration
    create_collection(client_tgt, collection_src, DB_INDEX_NAME)
    print("Created collection on target client")

    collection_tgt = client_tgt.collections.get(DB_INDEX_NAME)
    print("Got target collection")

    print("Starting data migration...")
    migrate_data(collection_src, collection_tgt)

    print("Data migration completed.")
finally:
    client_src.close()
    client_tgt.close()
