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

from typing import TYPE_CHECKING

from weaviate.classes.query import Filter

from vdb.weaviate_client import get_client

if TYPE_CHECKING:
    import weaviate.collections.classes.internal.Object as WeaviateObject
    from llama_index.core.schema import Document, NodeWithScore
    from weaviate.collections.classes.config import _CollectionConfig


def get_all_objects(collection: str) -> list["WeaviateObject"]:
    wclient = get_client()

    try:
        res = wclient.collections.get(collection)
        objects = [r for r in res.iterator()]
    except Exception as e:
        raise Exception from e
    finally:
        wclient.close()

    return objects


def get_all_data(
    collection: str, return_properties: bool = True
) -> list["NodeWithScore"]:
    wclient = get_client()

    try:
        res = wclient.collections.get(collection)
        objects = [r for r in res.iterator()]
    except Exception as e:
        raise Exception from e
    finally:
        wclient.close()
    if return_properties:
        return [{"uuid": str(obj.uuid), **obj.properties} for obj in objects]

    return objects


def check_collection_exists(collection: str) -> bool:
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection).query.fetch_objects(limit=1)
    except Exception:
        return False
    finally:
        vdb_client.close()

    return True


def check_entry_name_exists(entry_name: str, collection: str) -> bool:
    property = "entry_name"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection).query.fetch_objects(
            return_properties=[property],
            filters=Filter.by_property(property).equal(entry_name),
        )
        if len(res.objects) > 0:
            return True

    except Exception as e:
        print(f"Error from check_entry_name_exists: {e}")
    finally:
        vdb_client.close()

    return False


def check_url_subsection_exists(url: str, href: str, collection: str) -> bool:
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection).query.fetch_objects(
            return_properties=["url", "href"],
            filters=Filter.all_of(
                [
                    # Filter.by_property("url").equal(url),
                    Filter.by_property("href").is_none(True),
                ]
            ),
        )
        if len(res.objects) > 0:
            return True

    except Exception as e:
        print(f"Error from check_url_exists: {e}")
    finally:
        vdb_client.close()

    return False


def check_url_exists(url: str, collection: str) -> bool:
    property = "url"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection).query.fetch_objects(
            return_properties=[property],
        )
        if res:
            return True

    except Exception as e:
        print(f"Error from check_url_exists: {e}")
    finally:
        vdb_client.close()

    return False


def check_document_exists(doc: "Document", collection: str) -> bool:
    raise NotImplementedError("Use check_document_exists with list of Nodes instead.")


def get_url_data(url: str, collection: str) -> list["WeaviateObject"]:
    property = "url"
    vdb_client = get_client()
    try:
        # res = vdb_client.collections.get(collection).query.fetch_objects(
        #    ilters=Filter.by_property(property).equal(url),
        # )
        res = vdb_client.collections.get(collection)
        objects = [
            obj for obj in res.iterator() if obj if obj.properties[property] == url
        ]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return objects


def get_urls(collection: str, unique: bool = True) -> list[str]:
    property = "url"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection)
        urls = [obj.properties[property] for obj in res.iterator()]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    if unique:
        return list(set(urls))

    return urls


def get_all_index_names() -> list[str]:
    vdb_client = get_client()
    try:
        collections = list(vdb_client.collections.list_all(simple=False).keys())
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return collections


def get_all_entry_names(collection: str) -> list[str]:
    property = "entry_name"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection)
        entry_names = [obj.properties[property] for obj in res.iterator()]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return list(set(entry_names))


def get_entry(collection: str, entry_name: str) -> list["WeaviateObject"]:
    property = "entry_name"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection)
        entry_data = [
            obj.properties[property]
            for obj in res.iterator()
            if obj.properties[property] == entry_name
        ]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return entry_data


def get_entry_urls(collection: str, entry_name: str) -> list[str]:
    query_property = "entry_name"
    return_property = "url"
    vdb_client = get_client()
    try:
        res = vdb_client.collections.get(collection)
        entry_data = [
            obj.properties[return_property]
            for obj in res.iterator()
            if obj.properties[query_property] == entry_name
        ]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return list(set(entry_data))


def get_collection_info(collection: str) -> "_CollectionConfig":
    vdb_client = get_client()
    try:
        collection_info = vdb_client.collections.list_all(simple=False)[collection]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return collection_info


def get_collection_properties(collection: str) -> list[str]:
    vdb_client = get_client()
    try:
        collection_info = vdb_client.collections.list_all(simple=False)[collection]
        properties = [prop.name for prop in collection_info.properties]
    except Exception as e:
        raise Exception from e
    finally:
        vdb_client.close()

    return properties
