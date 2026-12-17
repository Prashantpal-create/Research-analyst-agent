import os
import requests

from langchain.tools import tool
from bs4 import BeautifulSoup
from tavily import TavilyClient
from rich import print

from dotenv import load_dotenv
load_dotenv(override=True)

tavily = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

#Travily API Web Search Tool
@tool
def web_search(query : str) -> str:
    """Search the web for recent and reliable information on a topic. Return Titles, URLs and snippets."""
    results = tavily.search(query = query, max_results = 1)

    out = []
    for r in results['results']:
        out.append(f"title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n")

    return "\n---------\n".join(out)

#Beautiful Web Scaping Tool
@tool
def scrape_url(url:str)-> str:
    """Scrape and return clear text content from a given URL for deeper reading."""

    try:
        resp = requests.get(url, timeout = 8, headers = {"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "nav", "header","footer"]):
            tag.decompose()
        return soup.get_text(separator= "\n", strip = True)[:500]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"

