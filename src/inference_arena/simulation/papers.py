"""Opt-in public literature search. Never send prompts or agent-supplied free text."""

import asyncio
import time
from typing import Literal
from xml.etree import ElementTree

import aiohttp
from pydantic import BaseModel, ConfigDict

TOPICS = {
    "batching": "chunked prefill",
    "cache": "prefix caching",
    "scheduling": "LLM serving",
    "decoding": "speculative decoding",
}
LOCK = asyncio.Lock()
CACHE = {}
last_request = 0.0


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Literal["batching", "cache", "scheduling", "decoding"]


def abstracts(raw):
    ns = "{http://www.w3.org/2005/Atom}"
    entries = ElementTree.fromstring(raw).findall(ns + "entry")

    def field(entry, key):
        return " ".join(entry.findtext(ns + key, "").split())

    return [
        {
            "title": field(e, "title")[:300],
            "url": field(e, "id").replace("http://arxiv.org/", "https://arxiv.org/"),
            "published": field(e, "published")[:10],
            "abstract": field(e, "summary")[:2200],
        }
        for e in entries[:5]
    ]


async def search(args):
    global last_request
    async with LOCK:
        cached = CACHE.get(args.topic)
        if cached and time.monotonic() - cached[0] < 3600:
            return cached[1]
        await asyncio.sleep(max(0, last_request + 3.1 - time.monotonic()))
        params = {
            "search_query": f'all:"{TOPICS[args.topic]}"',
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": "5",
        }
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=12),
                headers={"User-Agent": "InferenceArena/0.1 (research tool)"},
            ) as client:
                async with client.get(
                    "https://export.arxiv.org/api/query",
                    params=params,
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    result = abstracts(await response.read())
        finally:
            last_request = time.monotonic()
        CACHE[args.topic] = (last_request, result)
        return result
