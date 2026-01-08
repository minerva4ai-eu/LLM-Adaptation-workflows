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
import os
import readline
from typing import TYPE_CHECKING

import torch
from colored import Fore, Style
from llama_index.core.base.llms.types import (
    ChatMessage,
)
from llama_index.core.chat_engine.types import (
    ChatMode,
)
from llama_index.core.postprocessor import (
    SentenceTransformerRerank,
    SimilarityPostprocessor,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.settings import Settings
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.llms.openai_like.base import OpenAILike

from config.config import get_config as rag_config
from config.vllm import get_config as vllm_config
from engine.indexing.backend import get_index
from engine.modules.chat import CustomChatEngine
from engine.modules.node_processing import CustomNodePostprocessor
from engine.prompts.llama_3 import CONTEXT_PROMPT, REFINE_CONTEXT_PROMPT, SYSTEM

if TYPE_CHECKING:
    pass

RETRIEVER_TOP = 50
RERANKER_TOP = 10
CHAT_HISTORY_LEN = 2 * 6
SIMILARITY_THRESHOLD = 0.7
DB_INDEX_NAME = "DocumentationPage_Index"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s |  %(levelname)s | %(name)s : %(message)s",
    handlers=[logging.FileHandler(os.environ["RAG_API_LOGS_PATH"])],
    force=True,
)

logger = logging.getLogger(__name__)


def chat(query_engine: CustomChatEngine):
    chat_history: list[ChatMessage] = []
    prev_source_nodes = None
    while True:
        query = input(f"{Fore.yellow}Q: {Style.reset}")
        readline.add_history(query)

        # query_engine.get_prompt(query, chat_history)

        response = query_engine.stream_chat(
            query, chat_history[-CHAT_HISTORY_LEN:], prev_source_nodes
        )

        if len(response.source_nodes) != 0:
            prev_source_nodes = response.source_nodes

        assistant_content = []
        response_text = ""

        print(f"{Fore.blue}A: {Style.reset}", end="")
        for token in response.response_gen:
            response_text += token
            print(token, end="", flush=True)
            assistant_content.append(token)

        print()
        chat_history.extend(
            [
                ChatMessage(role="user", content=query),
                ChatMessage(role="assistant", content="".join(assistant_content)),
            ]
        )


if __name__ == "__main__":
    use_streaming = True
    use_async = False
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"

    index = get_index(
        index_name=DB_INDEX_NAME,
        streaming=use_streaming,
        device=device,
    )
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=RETRIEVER_TOP,
        device=device,
        vector_store_query_mode=VectorStoreQueryMode.SEMANTIC_HYBRID,
        use_async=use_async,
        alpha=0.7,
    )

    llm = OpenAILike(
        model=vllm_config().model_path,
        api_base=vllm_config().url.rstrip("/") + "/v1",
        api_key="no-api-key",
        temperature=0.8,
        max_tokens=500,
        streaming=use_streaming,
    )
    Settings.llm = llm

    reranker = SentenceTransformerRerank(
        model=rag_config().hf_reranker_path,
        top_n=RERANKER_TOP,
        device=device,
        keep_retrieval_score=True,
    )
    similarity_threshold = SimilarityPostprocessor(
        similarity_cutoff=SIMILARITY_THRESHOLD
    )

    chat_engine = CustomChatEngine.from_defaults(
        retriever=retriever,
        node_postprocessors=[similarity_threshold, reranker, CustomNodePostprocessor()],
        verbose=True,
        chat_mode=ChatMode.CONTEXT,
        system_prompt=SYSTEM,
        context_template=PromptTemplate(CONTEXT_PROMPT),
        context_refine_template=PromptTemplate(REFINE_CONTEXT_PROMPT),
        streaming=True,
        use_async=use_async,
        on_empty_context="No context was found related to you query. Try again, by rephrasing or asking for something different!",
    )
    try:
        chat(chat_engine)
    except Exception as e:
        raise Exception from e
    finally:
        index.vector_store.client.close()
