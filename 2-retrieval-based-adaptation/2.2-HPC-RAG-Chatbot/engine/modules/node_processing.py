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
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from llama_index.core.async_utils import run_jobs
from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks import CallbackManager
from llama_index.core.extractors import (
    KeywordExtractor,
    SummaryExtractor,
    TitleExtractor,
)
from llama_index.core.node_parser.interface import NodeParser
from llama_index.core.node_parser.node_utils import (
    build_nodes_from_splits,
    default_id_func,
)
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import (
    BaseNode,
    Document,
    NodeWithScore,
    QueryBundle,
    TextNode,
    TransformComponent,
)
from llama_index.core.utils import get_tqdm_iterable

DEFAULT_WINDOW_SIZE = 3
DEFAULT_WINDOW_METADATA_KEY = "neighborhood"
DEFAULT_OG_TEXT_METADATA_KEY = "original_sentence"


logger = logging.getLogger(__name__)


class CustomMetadataReplacementPostProcessor(BaseNodePostprocessor):
    """Metadata replacement.

    Given a node with metadata keys, add selected metadata into its content.

    """

    target_metadata_keys: List[str] = Field(
        description="List of target metadata keys to combine and replace node content with."
    )
    separator: str = Field(
        default=" ", description="Separator to use when combining metadata values."
    )
    list_join: str = Field(
        default=", ",
        description="Separator to use when joining list items within a metadata value.",
    )

    def __init__(
        self,
        target_metadata_keys: List[str],
        separator: str = " ",
        list_join: str = ", ",
    ) -> None:
        super().__init__(
            target_metadata_keys=target_metadata_keys,
            separator=separator,
            list_join=list_join,
        )

    @classmethod
    def class_name(cls) -> str:
        return "CustomMetadataReplacementPostProcessor"

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """
        Process the nodes by replacing their content with combined metadata.

        Args:
            nodes (List[NodeWithScore]): The nodes to process.
            query_bundle (Optional[QueryBundle]): The query bundle (not used in this method).

        Returns:
            List[NodeWithScore]: The processed nodes with updated content.
        """
        for n in nodes:
            combined_content = self.separator.join(
                self._process_metadata_value(n.node.metadata.get(key, ""))
                for key in self.target_metadata_keys
            )
            n.node.set_content(combined_content)

        return nodes

    def _process_metadata_value(self, value: Any) -> str:
        if isinstance(value, list):
            return self.list_join.join(str(item) for item in value)
        return str(value)


class SentenceWindowNodeParser(NodeParser):
    """Sentence window node parser.

    Splits a document into Nodes, with each node being a sentence.
    Each node contains a window from the surrounding sentences in the metadata
    based on the prev/next relationships where each node has.

    Args:
        sentence_splitter (Optional[Callable]): splits text into sentences
        include_metadata (bool): whether to include metadata in nodes
        include_prev_next_rel (bool): whether to include prev/next relationships
    """

    sentence_splitter: Callable[[str], List[str]] = Field(
        default_factory=split_by_sentence_tokenizer,
        description="The text splitter to use when splitting documents.",
        exclude=True,
    )
    window_size: int = Field(
        default=DEFAULT_WINDOW_SIZE,
        description="The number of sentences on each side of a sentence to capture.",
        ge=0,
    )
    window_metadata_key: str = Field(
        default=DEFAULT_WINDOW_METADATA_KEY,
        description="The metadata key to store the sentence window under.",
    )
    original_text_metadata_key: str = Field(
        default=DEFAULT_OG_TEXT_METADATA_KEY,
        description="The metadata key to store the original sentence in.",
    )

    @classmethod
    def class_name(cls) -> str:
        return "SentenceWindowNodeParser"

    @classmethod
    def from_defaults(
        cls,
        sentence_splitter: Optional[Callable[[str], List[str]]] = None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        window_metadata_key: str = DEFAULT_WINDOW_METADATA_KEY,
        original_text_metadata_key: str = DEFAULT_OG_TEXT_METADATA_KEY,
        include_metadata: bool = True,
        include_prev_next_rel: bool = True,
        callback_manager: Optional[CallbackManager] = None,
        id_func: Optional[Callable[[int, Document], str]] = None,
    ) -> "SentenceWindowNodeParser":
        """
        Create a SentenceWindowNodeParser instance with default settings.

        Args:
            sentence_splitter (Optional[Callable[[str], List[str]]]): Function to split text into sentences.
            window_size (int): Number of sentences to include in the window.
            window_metadata_key (str): Key to use for storing the window in metadata.
            original_text_metadata_key (str): Key to use for storing the original text in metadata.
            include_metadata (bool): Whether to include metadata in nodes.
            include_prev_next_rel (bool): Whether to include previous/next relationships.
            callback_manager (Optional[CallbackManager]): Callback manager to use.
            id_func (Optional[Callable[[int, Document], str]]): Function to generate node IDs.

        Returns:
            SentenceWindowNodeParser: An instance of the parser with the specified settings.
        """
        callback_manager = callback_manager or CallbackManager([])

        sentence_splitter = sentence_splitter or split_by_sentence_tokenizer()

        id_func = id_func or default_id_func

        return cls(
            sentence_splitter=sentence_splitter,
            window_size=window_size,
            window_metadata_key=window_metadata_key,
            original_text_metadata_key=original_text_metadata_key,
            include_metadata=include_metadata,
            include_prev_next_rel=include_prev_next_rel,
            callback_manager=callback_manager,
            id_func=id_func,
        )

    def _parse_nodes(
        self,
        nodes: Sequence[BaseNode],
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[BaseNode]:
        """
        Parse the input nodes into sentence-based nodes with context windows.

        Args:
            nodes (Sequence[BaseNode]): The input nodes to parse.
            show_progress (bool): Whether to show a progress bar.
            **kwargs: Additional keyword arguments.

        Returns:
            List[BaseNode]: The parsed nodes with sentence windows.
        """
        start_time = time.time()

        all_nodes: List[BaseNode] = []
        nodes_with_progress = get_tqdm_iterable(nodes, show_progress, "Parsing nodes")

        for node in nodes_with_progress:
            nodes = self.build_window_nodes_from_documents([node])
            all_nodes.extend(nodes)

        elapsed_time = time.time() - start_time
        print(f"\033[96mNode parsing took {elapsed_time:.2f} secs\033[0m")

        return all_nodes

    def build_window_nodes_from_documents(
        self, documents: Sequence[Document]
    ) -> List[BaseNode]:
        """
        Build window nodes from documents.

        Args:
            documents (Sequence[Document]): The input documents to process.

        Returns:
            List[BaseNode]: The processed nodes with sentence windows.
        """
        all_nodes: List[BaseNode] = []
        for doc in documents:
            text = doc.text
            text_splits = self.sentence_splitter(text)
            nodes = build_nodes_from_splits(
                text_splits,
                doc,
                id_func=self.id_func,
            )

            # add window to each node
            for i, node in enumerate(nodes):
                if self.window_size > 0:
                    window_nodes = nodes[
                        max(0, i - self.window_size) : min(
                            i + self.window_size + 1, len(nodes)
                        )
                    ]
                    node.metadata[self.window_metadata_key] = " ".join(
                        [n.text for n in window_nodes]
                    )
                else:
                    node.metadata[self.window_metadata_key] = node.text

                node.metadata[self.original_text_metadata_key] = node.text

                # exclude window metadata from embed and llm
                node.excluded_embed_metadata_keys.extend(
                    [self.window_metadata_key, self.original_text_metadata_key]
                )
                node.excluded_llm_metadata_keys.extend(
                    [self.window_metadata_key, self.original_text_metadata_key]
                )

            all_nodes.extend(nodes)

        return all_nodes


class CustomNodePostprocessor(BaseNodePostprocessor):
    """Post processor that formats nodes with or without metadata."""

    include_metadata: bool = Field(
        default=True, description="Whether to include metadata in the formatted output"
    )

    def __init__(self, include_metadata: bool = True) -> None:
        super().__init__(include_metadata=include_metadata)

    @classmethod
    def class_name(cls) -> str:
        return "CustomNodePostprocessor"

    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> List[NodeWithScore]:
        for node in nodes:
            # Get content without metadata
            url = node.node.metadata.get("url", "Unknown")
            href = node.node.metadata.get("href", "")
            neighborhood = node.node.metadata.get("neighborhood", "Unknown")
            doc_title = node.node.metadata.get("document_title", "Unkown")
            section_summary = node.node.metadata.get("section_summary", "Unkown")

            # Format with minimal metadata
            formatted_text = ""

            if doc_title != "Unkown":
                formatted_text = (
                    "\n\n====================" + "\nDocument title:\n\t" + doc_title
                )

            if ("no-url" not in url) and (url != "Unknown"):
                formatted_text += "\nSource URL:\n\t" + f"{url}{href}"

            if neighborhood != "Unknown":
                formatted_text += "\n\nNeighborhood text:\n\t" + neighborhood.replace(
                    "\n", "\n\t"
                )

            if section_summary != "Unkown":
                formatted_text += "\n\nSection summary:\n\t" + section_summary.replace(
                    "\n", "\n\t"
                )

            node.node.text = (
                formatted_text
                + "\n\nRetrieved sentence:\n\t"
                + node.node.text.replace("\n", "\n\t")
            )

        return nodes


class CustomSummaryExtractor(SummaryExtractor):
    async def _agenerate_multiple_nodes_summary(self, nodes: Sequence[BaseNode]) -> str:
        """Generate a summary for a list of nodes."""
        context_str = "".join([n.text for n in nodes])

        summary = await self.llm.apredict(
            PromptTemplate(template=self.prompt_template), context_str=context_str
        )
        summary = summary.strip().replace("\n", " ")
        print(f"Summary: {summary}")
        return summary

    async def aextract(self, nodes: Sequence[BaseNode]) -> List[Dict]:
        if not all(isinstance(node, TextNode) for node in nodes):
            raise ValueError("Only `TextNode` is allowed for `Summary` extractor")

        node_summary = await self._agenerate_multiple_nodes_summary(nodes)

        # Extract node-level summary metadata
        metadata_list: List[Dict] = [{} for _ in nodes]
        for i, metadata in enumerate(metadata_list):
            # if i > 0 and self._prev_summary and node_summaries[i - 1]:
            #    metadata["prev_section_summary"] = node_summaries[i - 1]
            # if i < len(nodes) - 1 and self._next_summary and node_summaries[i + 1]:
            #    metadata["next_section_summary"] = node_summaries[i + 1]
            if self._self_summary and node_summary:
                metadata["section_summary"] = node_summary

        return metadata_list


class CustomTitleExtractor(TitleExtractor):
    async def get_title_candidates(self, nodes: List[BaseNode]) -> List[str]:
        context_str = "".join([n.text for n in nodes])
        # title_jobs = [
        #    self.llm.apredict(
        #        PromptTemplate(template=self.node_template),
        #        context_str=cast(TextNode, node).text,
        #    )
        #    for node in nodes
        # ]
        title_jobs = [
            self.llm.apredict(
                PromptTemplate(template=self.node_template),
                context_str=context_str,
            )
        ]
        return await run_jobs(
            title_jobs, show_progress=self.show_progress, workers=self.num_workers
        )

    def clean_title(self, title: str) -> str:
        title = title.strip()
        title = title.replace("'", "")
        title = title.replace('"', "")
        title = title.replace("</assistant", "")
        title = title.replace("</assistant>", "")
        title = title.replace("<|end_header_id|>", "")
        if title.split("\n"):
            title = title.split("\n")[0]
        return title

    async def extract_titles(self, nodes_by_doc_id: Dict) -> Dict:
        titles_by_doc_id = {}
        all_nodes = []
        for _, nodes in nodes_by_doc_id.items():
            all_nodes.extend(nodes)
        title_candidates = await self.get_title_candidates(all_nodes)
        title = self.clean_title(title_candidates[0])
        print(f"URL: {all_nodes[0].metadata['url']}")
        print(f"Title: {title}")
        for key, nodes in nodes_by_doc_id.items():
            # combined_titles = ", ".join(title_candidates)
            # titles_by_doc_id[key] = await self.llm.apredict(
            #    PromptTemplate(template=self.combine_template),
            #    context_str=combined_titles,
            # )
            titles_by_doc_id[key] = title
        return titles_by_doc_id


class CustomKeywordExtractor(KeywordExtractor):
    def clean_keywords(self, keywords: str) -> str:
        keywords = keywords.strip()
        keywords = keywords.replace("'", "")
        keywords = keywords.replace('"', "")
        keywords = keywords.replace("</assistant", "")
        keywords = keywords.replace("</assistant>", "")
        keywords = keywords.replace("<|end_header_id|>", "")
        return keywords

    async def _aextract_keywords_from_node(self, node: BaseNode) -> Dict[str, str]:
        """Extract keywords from a node and return it's metadata dict."""
        if self.is_text_node_only and not isinstance(node, TextNode):
            return {}

        # context_str = node.get_content(metadata_mode=self.metadata_mode)
        keywords = await self.llm.apredict(
            PromptTemplate(template=self.prompt_template).partial_format(
                number_keywords=self.keywords, document_excerpt=node.text
            )
        )
        print(f"Node text: \n{node.text}")
        print(f"Keywords: \n{keywords.strip()}")
        return {"excerpt_keywords": keywords.strip()}

    async def aextract(self, nodes: Sequence[BaseNode]) -> List[Dict]:
        keyword_jobs = []
        for node in nodes:
            keyword_jobs.append(self._aextract_keywords_from_node(node))

        metadata_list: List[Dict] = await run_jobs(
            keyword_jobs, show_progress=self.show_progress, workers=self.num_workers
        )

        return metadata_list


class MN5ModulesKeywordsExtractor(TransformComponent):
    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        for n in nodes:
            lines = [l for l in n.text.split("\n") if l.strip() != ""]
            keywords = [l.split("|")[0].strip() for l in lines if len(l.split("|")) > 1]

            n.metadata["excerpt_keywords"] = ", ".join(keywords)

        return nodes


class NodesTextTemplate(TransformComponent):
    """
    Custom component to set a custom text template for each node.
    """

    template: str = ""

    def __init__(self, template: str = ""):
        super().__init__()
        self.template = template

    @classmethod
    def class_name(cls) -> str:
        return "NodesTextTemplate"

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        try:
            from llama_index.core.schema import MetadataMode

            nodes[0].text_template = self.template
            nodes[0].get_content(metadata_mode=MetadataMode.EMBED)
        except Exception as e:
            logger.error(f"Provided text template is not valid: '{self.template}'")
            logger.error(f"Error getting content for nodes: {e}")
            raise e
        for n in nodes:
            n.text_template = self.template
        return nodes


class NodesMetadataFilter(TransformComponent):
    """
    Custom component to filter node metadata
    """

    metadata_to_exclude: list[str] = []
    metadata_to_include: list[str] = []

    def __init__(
        self, metadata_to_exclude: list[str] = [], metadata_to_include: list[str] = []
    ):
        super().__init__()
        if metadata_to_exclude and metadata_to_include:
            raise ValueError(
                "Cannot specify both metadata_to_exclude and metadata_to_include!"
            )
        if len(set(metadata_to_exclude).intersection(metadata_to_exclude)) != len(
            metadata_to_exclude
        ):
            raise ValueError(
                "Metadata keys to exclude must be unique. Duplicates found!"
            )
        if len(set(metadata_to_include).intersection(metadata_to_include)) != len(
            metadata_to_include
        ):
            raise ValueError(
                "Metadata keys to include must be unique. Duplicates found!"
            )
        self.metadata_to_exclude = metadata_to_exclude
        self.metadata_to_include = metadata_to_include

    @classmethod
    def class_name(cls) -> str:
        return "NodesMetadataFilter"

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        metadata_keys_requested = (
            self.metadata_to_include
            if self.metadata_to_include
            else self.metadata_to_exclude
        )
        for n in nodes:
            diff = set(metadata_keys_requested) - set(
                metadata_keys_requested
            ).intersection(n.metadata.keys())
            if diff:
                raise ValueError(
                    f"Metadata keys to exclude '{diff}' not found in node metadata keys '{n.metadata.keys()}'!"
                )
            if self.metadata_to_exclude:
                n.excluded_embed_metadata_keys.extend(self.metadata_to_exclude)
                continue

            n.excluded_embed_metadata_keys.extend(
                list(set(n.metadata.keys()) - set(self.metadata_to_include))
            )
        return nodes
