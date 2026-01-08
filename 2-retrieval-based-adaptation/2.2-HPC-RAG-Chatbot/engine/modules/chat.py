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

import json
import logging
from typing import TYPE_CHECKING, List, Optional

import requests
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    MessageRole,
)
from llama_index.core.callbacks import trace_method
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.chat_engine.types import (
    StreamingAgentChatResponse,
    ToolOutput,
)
from llama_index.core.prompts import ChatPromptTemplate, PromptTemplate
from llama_index.core.schema import NodeWithScore

from config.vllm import vllmconfig
from engine.modules.synthesizer import CustomSynthesizer
from engine.utils import timeit

if TYPE_CHECKING:
    from llama_index.core.schema import NodeWithScore

logger = logging.getLogger(__name__)


def get_prefix_messages_with_context(
    context_template: PromptTemplate,
    system_prompt: str,
    prefix_messages: List[ChatMessage],
    chat_history: List[ChatMessage],
    llm_metadata_system_role: MessageRole,
) -> List[ChatMessage]:
    context_str_w_sys_prompt = system_prompt.strip() + context_template.template
    return [
        ChatMessage(content=context_str_w_sys_prompt, role=llm_metadata_system_role),
        *prefix_messages,
        *chat_history,
        ChatMessage(content="{query_str}", role=MessageRole.USER),
    ]


class CustomChatEngine(ContextChatEngine):
    def _get_response_synthesizer(
        self, chat_history: List[ChatMessage], streaming: bool = False
    ) -> CustomSynthesizer:
        # Pull the system prompt from the prefix messages
        system_prompt = ""
        prefix_messages = self._prefix_messages
        if (
            len(self._prefix_messages) != 0
            and self._prefix_messages[0].role == MessageRole.SYSTEM
        ):
            system_prompt = str(self._prefix_messages[0].content)
            prefix_messages = self._prefix_messages[1:]

        # Get the messages for the QA and refine prompts
        qa_messages = get_prefix_messages_with_context(
            self._context_template,
            system_prompt,
            prefix_messages,
            chat_history,
            self._llm.metadata.system_role,
        )
        refine_messages = get_prefix_messages_with_context(
            self._context_refine_template,
            system_prompt,
            prefix_messages,
            chat_history,
            self._llm.metadata.system_role,
        )

        # Get the response synthesizer
        return CustomSynthesizer(
            self._llm,
            self.callback_manager,
            text_qa_template=ChatPromptTemplate.from_messages(
                qa_messages,
                function_mappings=self._context_template.function_mappings,
            ),
            refine_template=ChatPromptTemplate.from_messages(
                refine_messages,
                function_mappings=self._context_refine_template.function_mappings,
            ),
            streaming=streaming,
        )

    @timeit
    @trace_method("chat")
    def stream_chat(
        self,
        message: str,
        chat_history: Optional[List[ChatMessage]] = None,
        prev_nodes: Optional[List[NodeWithScore]] = None,
    ) -> StreamingAgentChatResponse:
        if chat_history is not None:
            self._memory.set(chat_history)

        all_nodes = []
        logger.info("stream_chat - Getting nodes...")
        nodes = self._get_nodes(message)
        if prev_nodes is None:
            prev_nodes = []
        if len(nodes) == 0:
            nodes = prev_nodes

        all_nodes.extend(nodes)
        all_nodes.extend(prev_nodes)

        logger.info("stream_chat - Getting prompt...")
        prompt = self.get_qa_prompt(chat_history, all_nodes, message, json=True)
        # print(f"Prompt: {prompt}")

        logger.info("stream_chat - Getting response...")
        response = self.query_vllm(prompt)

        logger.info("stream_chat - Streaming response...")
        return StreamingAgentChatResponse(
            chat_stream=response,
            sources=[
                ToolOutput(
                    tool_name="retriever",
                    content=str(nodes),
                    raw_input={"message": message},
                    raw_output=nodes,
                )
            ],
            source_nodes=nodes,
            is_writing_to_memory=False,
        )

    def query_vllm(self, message):
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": vllmconfig.model_path,
            "messages": message,
            "stream": True,
        }

        with requests.post(
            vllmconfig.url + "/v1/chat/completions",
            json=payload,
            headers=headers,
            stream=True,
        ) as response:
            if response.status_code == 200:
                full_response = ""
                for chunk in response.iter_lines(decode_unicode=True):
                    if chunk:
                        try:
                            data = json.loads(chunk.lstrip("data: "))
                            content = (
                                data.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content", "")
                            )
                            decoded_chunk = content.encode("latin1").decode("utf-8")

                            full_response += decoded_chunk
                            yield ChatResponse(
                                message=ChatMessage(
                                    content=full_response, role=MessageRole.ASSISTANT
                                ),
                                delta=decoded_chunk,
                            )
                        except Exception:
                            continue

    def get_qa_prompt(
        self,
        chat_history: List[ChatMessage],
        nodes: list[NodeWithScore],
        query: str,
        json=False,
    ) -> str | List[dict]:
        synthesizer = self._get_response_synthesizer(chat_history, streaming=False)
        text_chunks = synthesizer._get_chunks_text(nodes)
        new_texts = synthesizer._make_compact_text_chunks(query, text_chunks)
        text_qa_template = synthesizer._text_qa_template.partial_format(
            context_str=new_texts[0] if new_texts else "", query_str=query
        )
        if json:
            return [
                {"role": t.role.title().lower(), "content": t.content}
                for t in text_qa_template.format_messages()
            ]
        return text_qa_template.format()
