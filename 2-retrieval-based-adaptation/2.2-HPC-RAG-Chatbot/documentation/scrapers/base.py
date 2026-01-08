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

from abc import ABC, abstractmethod
from typing import Any


class WebDocumentationHandler(ABC):
    """
    Abstract base class for handling web-based documentation.

    Must implement methods to scrape all pages and save into disk.
    """

    def __init__(self, urls: list[str] | dict[str, list[str]]):
        self.urls = urls
        self.crawl_tree = {}

    def __str__(self):
        return f"{self.__class__.__name__}"

    def __repr__(self):
        return self.__str__()

    @abstractmethod
    def scrape_page(self, url: str, **kwargs) -> Any:
        """Scrape a single page and return its parsed content."""
        raise NotImplementedError

    @abstractmethod
    def extract_text(self, soup: Any, **kwargs) -> dict:
        """Extract structured text from parsed HTML soup."""
        raise NotImplementedError

    @abstractmethod
    def crawl(self, urls: list[str], **kwargs):
        """Crawl all URLs and populate crawl_tree."""
        raise NotImplementedError

    @abstractmethod
    def save(self, outdir: str, type: str, **kwargs):
        """Save crawled data to disk under 'outdir' and with specified 'type'."""
        raise NotImplementedError

    @abstractmethod
    def read(self, dirpath: str, **kwargs) -> dict:
        """Read existing scraped documentation from disk."""
        raise NotImplementedError
