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

import os

import pandas as pd
import seaborn as sns
import torch
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from matplotlib import pyplot as plt

from config.config import get_config
from vdb.queries import extract


def plot(df, x, y, title, outdir, outname):
    fig, ax = plt.subplots(figsize=(10, 10))  # Set size here
    fig.suptitle(title)
    sns.barplot(df, x=x, y=y, ax=ax)
    ax.set_xticklabels(rotation=90)
    # ax.save(os.path.join(outdir, outname))
    plt.show()

DB_DOCS_INDEX_NAME = "DocumentationPage_Index"

data = extract.get_all_data(DB_DOCS_INDEX_NAME)

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
embds_model = HuggingFaceEmbedding(model_name=get_config().hf_embed_path, device=device)
tokenizer = embds_model._model.tokenizer

sentences_tokens = [len(tokenizer(d.properties["text"])) for d in data]

df_data = pd.DataFrame(columns=["text", "num_tokens"])
unique_tokens = dict()
for i, d in enumerate(data):
    df_data.loc[i, "text"] = d.properties["text"]
    tokens = tokenizer.tokenize(d.properties["text"])
    df_data.loc[i, "num_tokens"] = len(tokens)
    for token in tokens:
        if token not in unique_tokens:
            unique_tokens[token] = 1
            continue
        unique_tokens[token] += 1

outdir = "./plots"
outname = "num_tokens_distribution.png"
if not os.path.exists(outdir):
    os.makedirs(outdir)
plot(
    df_data.groupby("num_tokens")
    .count()
    .sort_values(by="text", ascending=False)
    .reset_index(),
    y="text",
    x="num_tokens",
    outdir=outdir,
    outname=outname,
    title="Distribution of sentence token length",
)
