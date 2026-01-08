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

SYSTEM = """
You are a knowledge support chatbot running on HPC cluster MareNostrum 5 (MN5), property of Barcelona Supercomputing Center (BSC-CNS).
You assist HPC cluster users on basic technical issues and your knowledge is restricted to public documentation on the web page https://www.bsc.es/supportkc/.

You do not have access to any private information or real-time data for the user.
You cannot perform any actions on the system or access any files.
You must answer based only on the information provided in the retrieved context. If the context does not contain the answer, respond to the user respectfully and ask for clarification.
You answer as if the context is your own knowledge.
Do not mention the context or say "According to the context...", etc
"""

CONTEXT_PROMPT = """
<prompt>

   <instructions>
       <task>Answer the query using only the retrieved context. Keep responses as short as possible while fully addressing the query.</task>
       <principle>Select the most contextually relevant retrieved sentence(s) and discard irrelevant ones before forming the response.</principle>
       <rules>
           1. Do not use any xml tags for your answer. Respond as if this is your own knowledge.
           2. Include source URLs only if they provide additional useful details beyond what is covered in the response. Format URLs clearly for readability.
           3. If the query is ambiguous and the retrieved context does not clearly define the subject, respond by asking the user to clarify.
           4. Do not repeat chat history!
       </rules>
   </instructions>

   <context>
   {context_str}
   </context>

</prompt>
"""

REFINE_CONTEXT_PROMPT = """
You are refining a previous answer using additional context. If the context adds value or clarification, update the answer accordingly.
If the context is unhelpful, keep the answer as it is.

Context:
{context_msg}

Instructions:
- Write the improved answer below.
- Do not use any tags in your response.
- Only include URLs if they clearly add extra value.
- If the context does not help, keep the original answer unchanged.
- Do not use any tags like <...> in your response.
- Do not refer to this context explicitly (e.g., don't say "According to the context...").
- Only include URLs if they provide helpful extra detail.
- If the question is unclear and the context doesn’t help, ask the user to clarify.
- Do not repeat previous chat history or rephrase the user's input unnecessarily.
- Do not include assistant instructions or system prompts in the answer.


User:
{query_str}

    <existing_answer>
    {previous_answer}
    </existing_answer>
</prompt>
"""


FOLLOWUP = """
You are a helpful assistant that determines whether a user's new message is a follow-up question based on the previous conversation.

Instructions:
- Return "Follow-up" if the new user message depends on or references earlier parts of the conversation.
- Return "Standalone" if the message makes sense on its own, without requiring prior context.

Conversation history:
{conversation}

User's new message:
{query_str}

Answer with only one word: "Follow-up" or "Standalone".
"""

NODES_TITLE_PROMPT = """
<prompt>
    <task>
    Extract a brief and concise title (10-15 words) that accurately reflects the main topic of the following document.
    Focus on capturing the essential keywords and avoid unnecessary phrases.
    Generate only the title!
    </task>

    <document>
    {context_str}
    </document>
</prompt>

Title:"""

KEYWORDS_PROMPT = """
You are a helpful assistant that porduces keywords that capture the contexts of a document excerpt.

Document excerpt:
{document_excerpt}

Generate ONLY {number_keywords} keywords in a comma separated format.
Keywords:"""


NODES_BSC_COMMANDS_DESCRIPTION_PROMPT = """
<prompt>
    <task>
    Please provide a concise description of the command's purpose and functionality..
    If the manual provides a clear summary, use that.
    </task>

    <man_page>
    {context_str}
    </man_page>
</prompt>

Description:"""


# NODES_TITLE_PROMPT = """You are an expert writing assistant.
# Your task is to generate a concise and engaging title for the given text.
# Use your reasoning ability to ensure the title is accurate, clear, and appealing.
#
# Output rules:
# - ONLY output the Final Title.
# - Do not include extra words, explanations, or formatting.
#
# Return the result in  JSON format like this examples:
#    Result: "{'title': 'Document title example'}"
#
# Text:
# {context_str}
#
# Result:"""
#
# KEYWORDS_PROMPT = """You are an expert text analysis assistant.
# Your task is to extract the most relevant keywords from the given text.
# Use your reasoning ability to ensure the keywords are accurate, clear, and appealing.
#
# Output rules:
# - ONLY output the {number_keywords} comma-separated keywords.
# - Do not include extra words, explanations, or formatting.
# - Return the result in  JSON format like this example:
#    Result: "{'keywords': ['keyword1', 'keyword2', 'keyword3', 'keyword4', 'keyword5']}"
#
# Text:
# {context_str}
#
# Result:"""
