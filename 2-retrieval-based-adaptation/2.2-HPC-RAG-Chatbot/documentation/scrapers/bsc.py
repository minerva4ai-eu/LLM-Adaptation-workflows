import json
import logging
import os
import re
import urllib.parse
from time import sleep
from typing import Literal

import requests
from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

from documentation.scrapers.base import WebDocumentationHandler
from documentation.scrapers.urls.bsc import SECTIONS_URLS as URLS

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def replace_in_dictionary(d, old, new):
    if isinstance(d, dict):
        return {
            replace_in_dictionary(k, old, new): replace_in_dictionary(v, old, new)
            for k, v in d.items()
        }
    elif isinstance(d, list):
        return [replace_in_dictionary(i, old, new) for i in d]
    elif isinstance(d, str):
        return d.replace(old, new)
    else:
        return d


class BSCDocumentationScraper(WebDocumentationHandler):
    def __init__(self, urls: dict[str, list[str]] = {}):
        self.urls = urls
        self.visited = set()
        self.crawl_tree: dict[str, list] = {}

        self.divCodeContainerClassess = ["codeBlockContainer_Ckt0", "theme-code-block"]
        self.divCodeContentClass = "codeBlockContent_biex"
        self.tabs_container = "tabs-container"
        self.divAlertClass = "alert"
        # self.crawl_content: dict[str, BeautifulSoup] = {}

    @property
    def elements_to_remove(self):
        return [
            "nav",
            # "header",
            "footer",
            "aside",
            "menu",  # Structural elements
            "button",
            "form",
            "input",  # Interactive elements
            "img",
            "video",
            "audio",
            "iframe",
            "embed",  # Media and ads
            "script",
            "style",
            # "link",  # Scripts and styles
            "meta",
            "noscript",
            "svg",
            "canvas",  # Miscellaneous
            "comment",  # Comments
        ]

    @property
    def text_tonations(self):
        return ["em", "strong"]

    @staticmethod
    def clean_text(text: str) -> str:
        # Extract text from the main content

        # Clean the text (optional)
        # clean_text = " ".join(text.split())
        clean_text = text.encode("ascii", "ignore").decode("utf-8")

        return clean_text

    def parse_listItem(self, item: Tag) -> dict:
        li_elements = {"li": []}
        for it in item.children:
            if not (isinstance(it, Tag) or isinstance(it, NavigableString)):
                continue

            if it.name in ["ul", "ol"]:
                li_elements["li"].append({"sublist": self.parse_list((it))["list"]})
                continue

            li_elements["li"].append(self.parse_element(it))
        if not li_elements:
            li_elements = {"li": self.clean_text(item.get_text(separator=" "))}
        return li_elements

    def parse_list(self, list_tag: Tag) -> dict:
        res = {"list": []}

        for li in list_tag.find_all("li", recursive=False):  # Get direct <li> children
            # Find nested lists (only direct children inside the <li>)
            item_text = self.parse_listItem(li)
            res["list"].append(item_text)
        return res

    def is_header(self, tag: Tag) -> bool:
        if tag.name in [
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "header",
        ]:
            return True
        return False

    @property
    def elements_to_parse(self):
        return [
            "header",
            "p",
            "table",
            "ul",
            "ol",
            "div",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "code",
            "br",
            "link",
        ]

    def parse_paragraph(self, element: Tag) -> dict:
        if len(list(element.children)) > 1:
            return {"p": [self.parse_element(el) for el in element.children]}
        return {"p": self.clean_text(element.get_text(separator=" "))}

    def parse_heading(self, element: Tag) -> dict:
        if len(list(element.children)) > 2:
            return {"h": [self.parse_element(el) for el in element.children]}
        parsed_element = {"h": self.clean_text(element.get_text(separator=" "))}
        if element.find("a"):
            parsed_element["h"] += (
                f" [{self.clean_text(element.find('a').get('href'))}]"
            )
        return parsed_element

    def parse_span(self, element: Tag) -> dict:
        return {"span": self.clean_text(element.get_text(separator=" "))}

    def parse_newline(
        self,
    ) -> dict:
        return {"br": "\n"}

    def parse_link(self, element: Tag) -> dict:
        return {
            "link": f"{self.clean_text(element.get_text(separator=' '))}[{self.clean_text(element.get('href'))}]"
        }

    def parse_text_tonations(self, element: Tag) -> dict:
        return {"em": self.clean_text(element.get_text(separator=" "))}

    def parse_table(self, element: Tag) -> dict:
        table_data = []
        rows = element.find_all("tr")
        for row in rows:
            cells = [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
            table_data.append(cells)
        return {"table": table_data}

    def parse_codeContentDiv(self, element: Tag) -> dict:
        if element.find("span", "br", recursive=True):
            parsed_element = {
                "code-block": [
                    self.parse_element(el) for el in element.find(["span", "br"])
                ]
            }
        else:
            parsed_element = {
                "code-block": self.clean_text(
                    element.find("code").get_text(separator=" ")
                )
            }
        return parsed_element

    def parse_codeContainerDiv(self, element: Tag) -> dict:
        spanned_code = element.find("code", {"class": "codeBlockLines_e6Vv"}).find_all(
            ["span", "br"], recursive=True
        )
        # spanned_code_classes = [el.get("class") for el in spanned_code]
        if len(list(spanned_code)) > 1:
            parsed_element = {
                "code-block": [
                    self.parse_element(el)
                    for el in spanned_code
                    if el.get("class", [""])[0] != "token-line"
                ]
            }
        else:
            parsed_element = {
                "code-block": self.clean_text(
                    element.find("code").get_text(separator=" ")
                )
            }
        return parsed_element

    def parse_codeInline(self, element: Tag) -> dict:
        return {"code-inline": self.clean_text(element.get_text(separator=" "))}

    def parse_element(self, element: Tag | NavigableString) -> dict:
        if isinstance(element, NavigableString):
            return {"navstr": self.clean_text(element.get_text(separator=" "))}
        parsed_element = {}
        codeDivContentCondition = (element.name == "div") and (
            self.divCodeContentClass in element.get("class", "")
            and all(
                [
                    c not in element.parent.get("class", "")
                    for c in self.divCodeContainerClassess
                ]
            )
        )
        codeDivContainerCondition = (element.name == "div") and (
            any([c in element.get("class", "") for c in self.divCodeContainerClassess])
        )
        codeInline = (element.name == "code") and (element.parent.name in ["p", "li"])

        if element.name == "p":  # Capture paragraphs
            parsed_element = self.parse_paragraph(element)
        if element.name in ["h1", "h2", "h3", "h4", "h5"]:  # Capture headings
            parsed_element = self.parse_heading(element)
        elif element.name == "br":  # break lines
            parsed_element = self.parse_newline()
        elif element.name == "span":  # Capture paragraphs
            parsed_element = self.parse_span(element)
        elif element.name == "a":  # Capture paragraphs
            parsed_element = self.parse_link(element)
        elif element.name in self.text_tonations:
            parsed_element = self.parse_text_tonations(element)
        elif element.name == "table":  # Handle tables
            parsed_element = self.parse_table(element)
        elif codeDivContentCondition:
            parsed_element = self.parse_codeContentDiv(element)
        elif codeDivContainerCondition:
            parsed_element = self.parse_codeContainerDiv(element)
        elif codeInline:
            parsed_element = self.parse_codeInline(element)
        elif element.name == "li":
            parsed_element = self.parse_listItem(element)
        elif element.name in ["ul", "ol"]:
            parsed_element = self.parse_list(element)
        elif (element.name == "div") and (
            self.divAlertClass in " ".join(element.get("class", [""]))
        ):
            parsed_element = {
                "div-alert": [self.parse_element(el) for el in element.children]
            }
        elif element.name == "div":
            parsed_element = {
                "div": [self.parse_element(el) for el in element.children]
            }

        return parsed_element

    def parse_tabs_container(self, tabsDiv: Tag, heading: str = "") -> dict:
        parsed_element = []
        tabs = [
            li.text
            for li in tabsDiv.select("li")
            if "tabs__item" in li.get("class", "")
        ]
        tabs_items = [
            d for d in tabsDiv.select("div") if "tabItem" in " ".join(d.get("class"))
        ]
        for t, ti in zip(tabs, tabs_items):
            parsed_element.append({"h": f"{heading}: {t}"})
            parsed_element.append(self.parse_element(ti))

        return parsed_element

    def reconstruct_tag(self, item: dict | str, prefix="") -> str:
        if isinstance(item, str):
            return item

        text = ""
        if not isinstance(item, dict):
            return text

        if "list" in item:
            # text += "\n\t*  " + "\n\t*  ".join(
            #    [self.reconstruct_tag(it) for it in item["list"]]
            # )
            text += self.reconstruct_list(item)
            return text

        if "div-alert" in item:
            text += "!IMPORTANT!" + " ".join(
                [self.reconstruct_tag(it) for it in item["div-alert"]]
            )
            return text
        if "div" in item:
            text += " ".join([self.reconstruct_tag(it) for it in item["div"]])
            return text
        if "navstr" in item:
            text += item["navstr"]
        if "h" in item:
            if isinstance(item["h"], str):
                item["h"] = [item["h"]]
            text += (
                "\n\n" + "".join([self.reconstruct_tag(it) for it in item["h"]]) + "\n"
            )
        if "p" in item:
            if isinstance(item["p"], str):
                item["p"] = [item["p"]]
            text += "".join([self.reconstruct_tag(it) for it in item["p"]])
        for t in self.text_tonations:
            if t in item:
                text += item[t]
        if "span" in item:
            text += item["span"]
        if "link" in item:
            text += "<link>" + item["link"] + "</link>"
        if "br" in item:
            text += item["br"]
        if "code-block" in item:
            if isinstance(item["code-block"], list):
                text += " " + " ".join(
                    [prefix + self.reconstruct_tag(it) for it in item["code-block"]]
                )
                ret_text = f"\n{prefix}```\n{text}\n{prefix}```\n"
                return ret_text.replace("\t", "")
            # reconstructed_text += "\n" + f"<code> {item['code']} <\code>"
            text += f"\n{prefix}```\n{item['code-block']}\n{prefix}```\n".replace(
                "\t", ""
            )
        if "code-inline" in item:
            text += f" ``` {item['code-inline']} ``` "
        if "table" in item:
            text += f"\n\n{prefix}<table>"
            for row in item["table"]:
                text += f"\n{prefix}\t" + " | ".join(row)
            text += f"\n{prefix}</table>\n\n"
        if "li" in item:
            if isinstance(item["li"], list):
                for it in item["li"]:
                    text += self.reconstruct_tag(it, prefix="\t")
                return text
            # reconstructed_text += "\n" + f"<code> {item['code']} <\code>"
            text = item["li"]
        return text

    def reconstruct_tags(self, items: list[dict] | dict, joinner: str = " ") -> str:
        text = ""
        if isinstance(items, dict):
            return self.reconstruct_tag(items)

        for it in items:
            text += joinner + self.reconstruct_tag(it)
        return text.strip()

    def reconstruct_sublist(self, slist: dict) -> str:
        text = ""
        dsublist_title = slist["sublist"][0]
        # dsublist = [
        #    _subit["li"]
        #    if isinstance(_subit["li"], str)
        #    else self.reconstruct_tags(_subit["li"])
        #    for _subit in dlist["sublist"][1]["list"]
        # ]
        dsublist = []
        for _subit in slist["sublist"][1]["list"]:
            if "sublist" in _subit:
                dsublist.append(self.reconstruct_sublist(_subit))
                continue
            if isinstance(_subit, list):
                dsublist.append(self.reconstruct_list(_subit))
                continue
            if isinstance(_subit["li"], str):
                dsublist.append((_subit["li"]))
                continue
            dsublist.append(self.reconstruct_tags(_subit["li"], "\t"))
        if dsublist_title != "":
            text += "\n\t*  " + dsublist_title
        for _subit in dsublist:
            text += "\n\t\t**  " + _subit
        return text

    def reconstruct_list(self, dlist: dict[str, list]) -> str:
        text = ""

        if "sublist" in dlist:
            text += self.reconstruct_sublist(dlist)

        if "list" in dlist:
            for li in dlist["list"]:
                # text += "\n\t*  "
                item_text = ""
                for i, li_el in enumerate(li["li"]):
                    if i == 0:
                        if li_el == "\n":
                            continue
                        if "br" in li_el:
                            continue
                        if "navstr" in li_el:
                            if li_el["navstr"] == "\n":
                                continue
                    if "sublist" in li_el:
                        if not isinstance(li_el["sublist"][0], str):
                            li_el["sublist"] = ["", {"list": li_el["sublist"]}]
                        item_text += self.reconstruct_sublist(li_el)
                        continue

                    # item_text += " " + self.reconstruct_tag(li_el, prefix="\t")
                    item_text += self.reconstruct_tag(li_el, prefix="\t")

                if item_text.startswith("\n\t"):
                    item_text = item_text[2:]
                text += "\n\t*  " + item_text.strip()
            return text.replace("\n\n", "\n")

        return text.replace("\n\n\n", "\n\n")

    def reconstruct_page_text(self, context: dict) -> str:
        reconstructed_text = ""
        for title, items in context.items():
            reconstructed_text += f"\n\n{title}\n"
            for item in items:
                if not item:
                    continue

                if "list" in item and isinstance(item, dict):
                    reconstructed_text += "\n" + self.reconstruct_list(item)
                    continue

                reconstructed_text += "\n" + self.reconstruct_tags(item)
        reconstructed_text = re.sub(r"\n{3,}", "\n\n", reconstructed_text)
        return reconstructed_text.strip()

    def modify_text(self, structured_data: dict, url: str) -> str:
        """
        Apply any additional modifications to the extracted page text.
        Customize this method as needed.
        """
        # Special cases.
        # if "https://www.bsc.es/supportkc/docs/bsc_commands" in url:
        #     json_file="./scraper/scrapers/extra_files/bsc/user_documentation/BSC_COMMANDS/bsc_commands_extra.json"
        #     txt_file="./scraper/scrapers/extra_files/bsc/user_documentation/BSC_COMMANDS/bsc_commands_extra.txt"
        #     with open(json_file, 'r') as file:
        #         new_extra_data = json.load(file)
        #
        #     structured_data = structured_data | new_extra_data

        if "https://www.bsc.es/supportkc/docs/dtmachines" in url:
            structured_data = replace_in_dictionary(
                structured_data,
                "Data management: General",
                "MareNostrum 5 - Data management: General",
            )
            structured_data = replace_in_dictionary(
                structured_data,
                "Data management: StarLife",
                "StarLife Machine - Data management: StarLife",
            )

        # Replacements to all documentation
        structured_data = replace_in_dictionary(
            structured_data, "MareNostrum 5", "MareNostrum 5 (mn5)"
        )
        structured_data = replace_in_dictionary(
            structured_data, "MareNostrum 5 (mn5) NG-GRACE", "NG-GRACE"
        )

        return structured_data

    def extract_text(self, soup: BeautifulSoup, url: str = None):
        main_content = [
            a
            for a in soup.find_all("div")
            if "theme-doc-markdown" in a.get("class", "")
        ]
        if len(main_content) == 0:
            # FAQ page
            main_content = [soup.find("article")]

        main_content = main_content[0]

        if not main_content:
            logger.info("Main content not found on the page.")
            return {}

        for element in main_content(self.elements_to_remove):
            element.decompose()  # Remove the element from the HTML

        # Dictionary to store structured content
        structured_data = {}
        current_heading = ""  # Default section name

        processed_elements = set()
        children = []
        for child in main_content.children:
            children.append(child)

        # children = [c for c in children]
        for element in children:
            if not isinstance(element, Tag):
                continue

            if (element.name not in self.elements_to_parse) or (
                element in processed_elements
            ):
                continue

            if self.is_header(element):  # Capture headings
                if element.name == "header":
                    element = element.next
                current_heading = self.clean_text(element.get_text(strip=True))
                if element.find("a"):
                    current_heading += (
                        f" [{self.clean_text(element.find('a').get('href'))}]"
                    )
                structured_data[current_heading] = []  # Create a new section
                continue

            if element.name in [
                "ul",
                "ol",
            ]:  # Capture lists
                structured_data.setdefault(current_heading, []).append(
                    self.parse_list(element)
                )
                processed_elements.update(element.find_all(True))
                continue

            if current_heading == "":
                continue

            if element.name == "table":
                parsed_element = self.parse_element(element)
                processed_elements.update(element)
                structured_data.setdefault(current_heading, []).append(parsed_element)
                continue

            if self.tabs_container in element.get("class", ""):
                parsed_element = self.parse_tabs_container(element, current_heading)
                processed_elements.update(element.find_all(True))
                structured_data.setdefault(current_heading, []).append(parsed_element)
                continue

            if len(list(element.children)) > 1:
                parsed_element = []
                for el in element.children:
                    parsed_element.append(self.parse_element(el))
                processed_elements.update(element.find_all(True))
            else:
                parsed_element = self.parse_element(element)
                processed_elements.update(element)

            structured_data.setdefault(current_heading, []).append(parsed_element)

        # Additional modifications to the structured data dictionary.
        structured_data = self.modify_text(structured_data=structured_data, url=url)

        # Get all the text data and combine it into 'page_text.
        page_text = self.reconstruct_page_text(structured_data)

        # Add page_text to the structured_data dictionary.
        structured_data.update({"page_text": page_text})

        return structured_data

    def scrape_page(self, url: str) -> BeautifulSoup:
        logger.info(f"Scraping url: '{url}'")
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Content-Type": "text/html",
            "charset": "utf-8",
        }
        MAX_RETRIES = 10
        tries = 0
        maxedout = False
        response_code = -100
        while (tries < MAX_RETRIES) and (response_code != 200):
            try:
                response = requests.get(url, headers=headers, timeout=30)
                response_code = response.status_code
            except requests.exceptions.Timeout as err:
                tries += 1
                logger.info(err)
                sleep(5)

        if maxedout:
            logger.info(
                f"Scrape request on '{url}' was unsuccessful! RESPONSE CODE: {response.status_code}"
            )
            self.crawl_tree[url] = ["non-scrapable"]
            return None
        soup = BeautifulSoup(response.text, "html.parser")

        logger.info(f"Response {response.status_code}")
        # self.crawl_content[url] = soup
        return soup

    def _crawl(self, url: str):
        soup = self.scrape_page(url)

        if not soup:
            logger.info(f"Page {url} has no content to scrape. Skiping...")
            return

        page_text = self.extract_text(url=url, soup=soup)
        return page_text

    # Function to crawl and scrape links
    def crawl_section(
        self,
        section: str,
        urls: list[str],
    ):
        logger.info(f"Beginning of crawling for section: {section}")
        for url in urls:
            self.crawl_tree.setdefault(section, {})
            if url not in self.crawl_tree:
                self.crawl_tree[section][url] = self._crawl(url)

    def crawl(self):
        for section, lurls in self.urls.items():
            self.crawl_section(section, lurls)
        return

    @staticmethod
    def url_to_filename(url: str) -> str:
        # Encode all unsafe characters
        return urllib.parse.quote(url, safe="")

    @staticmethod
    def filename_to_url(filename: str) -> str:
        # Remove file extension and decode
        return urllib.parse.unquote(filename)

    def save(self, outdir: str, type: Literal["json", "txt"] = "txt"):
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        for section, pages in self.crawl_tree.items():
            section_outdir = os.path.join(outdir, section)
            if not os.path.exists(section_outdir):
                os.makedirs(section_outdir)
            for page_url, content in pages.items():
                page_outpath = self.url_to_filename(page_url) + ".txt"
                if type == "txt":
                    page_outpath = os.path.join(section_outdir, page_outpath)
                    with open(page_outpath, "w") as f:
                        f.write(content["page_text"])
                if type == "json":
                    page_outpath = self.url_to_filename(page_url) + ".json"
                    page_outpath = os.path.join(section_outdir, page_outpath)
                    with open(page_outpath, "w") as f:
                        json.dump(content, f, indent=2)
        return

    def read(self, dirpath: str, urls: list[str] = [], verbose: bool = True) -> dict:
        crawl_tree = {}
        for section in os.listdir(dirpath):
            crawl_tree[section] = {}
            for url_file in os.listdir(os.path.join(dirpath, section)):
                if url_file.endswith(".json"):
                    url = self.filename_to_url(url_file.replace(".json", ""))
                    if urls and url not in urls:
                        continue
                    url_filepath = os.path.join(dirpath, section, url_file)
                    with open(url_filepath, "r") as f:
                        if verbose:
                            logger.info(f"Reading file: {url_filepath}")
                        crawl_tree[section][url] = json.load(f)
            if not crawl_tree[section]:
                crawl_tree.pop(section)
        return crawl_tree


if __name__ == "__main__":
    # Ran only on local pc or alogin4

    documentation_dir = os.getenv(
        "BSC_USER_DOCUMENTATION", "scraper/scraped_pages/bsc/user_documentation/"
    )

    scraper = BSCDocumentationScraper(urls=URLS)
    scraper.crawl()
    scraper.save(documentation_dir, "json")
    scraper.save(documentation_dir, "txt")  # Save also as txt for easier human reading

    # webpage_content = scraper.read(documentation_dir)
    pass
