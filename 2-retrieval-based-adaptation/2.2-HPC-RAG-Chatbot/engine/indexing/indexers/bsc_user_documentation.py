import logging
import os
import re
from typing import TYPE_CHECKING, Literal

from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.llms.openai_like.base import OpenAILike

from config.vllm import get_config as vllm_config
from documentation.scrapers.bsc import BSCDocumentationScraper
from documentation.scrapers.urls import bsc as bsc_urls
from engine.indexing.backend import (
    update_index_from_documents,
    update_text_from_documents,
)
from engine.indexing.indexers.base import BaseIndexer
from engine.modules.node_processing import (
    CustomTitleExtractor,
    SentenceWindowNodeParser,
)
from engine.prompts.llama_3 import NODES_TITLE_PROMPT
from vdb.queries.extract import check_url_exists, get_entry_urls

if TYPE_CHECKING:
    from llama_index.core.ingestion import IngestionPipeline


logger = logging.getLogger(__name__)


DB_DOCS_INDEX_NAME = "DocumentationPage_Index"
ENTRY_NAME = "bsc-user_documentation"


class BSCUserDocsIndexer(BaseIndexer):
    def __init__(
        self,
    ):
        self.entry_name = ENTRY_NAME
        self.index_name = DB_DOCS_INDEX_NAME
        self.doc_handler = BSCDocumentationScraper()
        self.docs_dir = os.environ["BSC_USER_DOCUMENTATION"]
        llm = OpenAILike(
            model=vllm_config().model_path,
            api_base=vllm_config().url.rstrip("/") + "/v1",
            api_key="no-api-key",
            temperature=0.9,
            max_tokens=50,
            streaming=False,
        )
        self.pipeline = IngestionPipeline(
            transformations=[
                SentenceWindowNodeParser(
                    window_size=8,
                    window_stride=4,
                    window_metadata_key="neighborhood",
                    original_text_metadata_key="original_sentence",
                ),
                CustomTitleExtractor(
                    nodes=50, llm=llm, node_template=NODES_TITLE_PROMPT
                ),
                # KeywordExtractor(
                #    llm=llm,
                #    prompt_template=KEYWORDS_PROMPT,
                #    keywords=5,
                # ),
            ]
        )

    @staticmethod
    def extract_header_ref(text: str, default="") -> tuple[str, str]:
        match = re.search(r"\[#(.*?)\]", text)
        if not match:
            return text, default
        return text.replace(f"[#{match.group(1)}]", "").strip(), f"#{match.group(1)}"

    def get_urls(self) -> list[str]:
        pages_tree = self.doc_handler.read(self.docs_dir, verbose=False)
        urls = []
        for _, section_urls in pages_tree.items():
            urls.extend(section_urls)
        return urls

    def get_page_docs(
        self,
        page: dict[str, list[dict]],
        url: str,
    ) -> list[Document]:
        documents: list[Document] = []

        page.pop("page_text")
        for header, page_section in page.items():
            header, href = self.extract_header_ref(header)
            section_text = self.doc_handler.reconstruct_page_text(
                {header: page_section}
            )

            metadata = {
                "url": url,
                "header": header,
                "href": href,
                "entry_name": self.entry_name,
            }
            documents.append(Document(text=section_text, metadata=metadata))
        return documents

    def to_docs(
        self,
        urls_to_convert: dict[str, list[str]],
    ) -> list[Document]:
        """
        Accepts a dictionary that comprises a website, where keys are different web sub-pages (sections)
        and values are lists of urls in each section.

        For every url, it reads the corresponding json file in 'pages_dir' and uses the 'handler'
        to parse the json and extract a list of LlamaIndex Documents.
        """
        urls = []
        for section, section_urls in urls_to_convert.items():
            urls.extend(section_urls)

        pages = self.doc_handler.read(self.docs_dir, urls=urls)
        pages_docs = []
        for section, section_urls in pages.items():
            logger.info(f"------- Section: {section} --------")
            for url, p in section_urls.items():
                logger.info(f"Converting context to Document for url: {url}")
                page_docs = self.get_page_docs(
                    page=p,
                    url=url,
                )
                # pages_docs.extend(page_docs)
                pages_docs.append(page_docs)
        return pages_docs

    def index(
        self,
        mode: Literal[
            "create", "update", "recreate", "update-text", "update-embeddings"
        ],
        **kwargs,
    ):
        """
        Modes:
        - create: Create index and add all BSC user documentation pages
        - update: Add new BSC user documentation pages (if not already in index)
        - recreate: Recreate index and add all BSC user documentation pages
                    Also, if 'urls' parameter is provided in kwargs, only re-add those URLs
        - update-text: Update text content of specific URLs in BSC user documentation
          (requires 'urls' parameter in kwargs)
        """
        urls_to_convert = {}

        if mode == "create":
            if len(kwargs) > 0:
                raise ValueError("'create' mode does not accept additional parameters")
            urls_to_convert = bsc_urls.SECTIONS_URLS

        elif mode == "update":
            if len(kwargs) > 0:
                raise ValueError("'update' mode does not accept additional parameters")
            new_urls = []
            for section, urls in bsc_urls.SECTIONS_URLS.items():
                for url in urls:
                    if check_url_exists(url, self.index_name):
                        logger.info(
                            f"URL '{url}' already in DB index {self.index_name}, skipping..."
                        )
                        continue
                    new_urls.append(url)

            urls_to_convert = {
                section: [url for url in url_list if url in new_urls]
                for section, url_list in bsc_urls.SECTIONS_URLS.items()
                if any(url in new_urls for url in url_list)
            }

        elif mode == "recreate":
            urls_to_convert = bsc_urls.SECTIONS_URLS
            if "urls" in kwargs:
                urls = kwargs["urls"]
                urls_corrupted = []
                for url in urls:
                    if not check_url_exists(url, self.index_name):
                        logger.info(
                            f"!WARNING! URL '{url}' not found in index. Skipping..."
                        )
                        urls_corrupted.append(url)
                urls = [u for u in urls if u not in urls_corrupted]

                urls_to_convert = {
                    section: [url for url in url_list if url in urls]
                    for section, url_list in bsc_urls.SECTIONS_URLS.items()
                    if any(url in urls for url in url_list)
                }

        elif mode == "update-text":
            # Update text content of specific URLs in BSC user documentation
            # mode == "update-text"
            if "urls" in kwargs:
                # raise ValueError("'urls' parameter is required for 'update_text' mode")

                urls = kwargs["urls"]
                urls_corrupted = []
                for url in urls:
                    if not check_url_exists(url, self.index_name):
                        logger.info(
                            f"!WARNING! URL '{url}' not found in index. Skipping..."
                        )
                        urls_corrupted.append(url)
                urls = [u for u in urls if u not in urls_corrupted]
            else:
                # If no specific URLs provided, update text for all URLs in the entry
                urls = get_entry_urls(
                    collection=self.index_name, entry_name=self.entry_name
                )

            urls_to_convert = {
                section: [url for url in url_list if url in urls]
                for section, url_list in bsc_urls.SECTIONS_URLS.items()
                if any(url in urls for url in url_list)
            }

        if not urls_to_convert:
            logger.info("No new URLs/documents to load on Vector DB!!")
            return

        bsc_pages_docs = self.to_docs(urls_to_convert=urls_to_convert)

        if mode not in ["update-text", "update-embeddings"]:
            update_index_from_documents(
                documents=bsc_pages_docs,
                pipeline=self.pipeline,
                mode=mode,
                index_name=self.index_name,
            )
            return

        update_text_from_documents(
            documents=bsc_pages_docs,
            pipeline=self.pipeline,
            mode=mode,
            index_name=self.index_name,
        )

        return
