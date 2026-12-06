"""Document loaders: turn the cleaned tables into LangChain `Document`s."""
from typing import Iterator

import pandas as pd
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class PaperDocumentLoader(BaseLoader):
    """One `Document` per paper.

    page_content = the text that is embedded (title twice + abstract + keywords + OpenAlex
    topics, lower-cased; the title is repeated to up-weight it in TF-IDF).
    metadata     = idx (row in the papers table), paper_id, title, year, venue, citations, doi.
    """

    def __init__(self, papers: pd.DataFrame):
        self.papers = papers

    def texts(self):
        p = self.papers
        return (p["title"] + ". " + p["title"] + ". " + p["abstract"] + " "
                + p["keywords"].str.replace(";", " ") + " "
                + p["topics"].str.replace(";", " ")).str.lower().tolist()

    def lazy_load(self) -> Iterator[Document]:
        p = self.papers
        for i, text in enumerate(self.texts()):
            yield Document(page_content=text, metadata={
                "idx": i, "paper_id": p["paper_id"].iat[i], "title": p["title"].iat[i],
                "year": int(p["year"].iat[i]), "venue": p["venue"].iat[i],
                "citations": int(p["citations"].iat[i]), "doi": p["doi"].iat[i]})


class AuthorDocumentLoader(BaseLoader):
    """One `Document` per researcher (built from the profile table)."""

    def __init__(self, profiles: pd.DataFrame):
        self.profiles = profiles

    def lazy_load(self) -> Iterator[Document]:
        for i, r in enumerate(self.profiles.itertuples(index=False)):
            kws = "; ".join(r.top_keywords[:8])
            yield Document(
                page_content=f"{r.name} ({r.affiliation}). Keywords: {kws}",
                metadata={"idx": i, "author_id": r.author_id, "name": r.name,
                          "affiliation": r.affiliation, "n_papers": int(r.n_papers),
                          "last_year": int(r.last_year)})
