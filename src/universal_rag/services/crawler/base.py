"""Official website crawler interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CrawledPage:
    """Standardized representation of a crawled web page."""

    url: str
    title: str
    html_content: str
    cleaned_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseWebCrawler(ABC):
    """Abstract interface for safe, controlled official website ingestion."""

    @abstractmethod
    async def crawl_site(
        self,
        base_url: str,
        allowed_domains: list[str],
        max_depth: int = 2,
        max_pages: int = 20,
    ) -> list[CrawledPage]:
        """Crawl approved URLs respecting robots.txt, rate limits, and allowed domain rules."""
