"""Data Agent: cleans and normalises the bibliographic dataset.

Input : long-format CSV, one row per (researcher, paper)
Output: papers, authors, paper_authors, coauthor_edges tables + quality report
(first stage of the LCEL pipeline: a Runnable that reads the CSV path from the state)
"""
import itertools
import os
import re
import unicodedata

import pandas as pd

from .base import AgentRunnable

REQUIRED_COLS = [
    "researcher_id", "researcher_name", "paper_id", "paper_title", "abstract",
    "keywords", "publication_year", "publication_date", "doi", "affiliations",
    "citations", "venue", "cs_domain", "openalex_topics",
]

PLACEHOLDER_RE = re.compile(
    r"^(abstract\W+)?(not available|no abstract|n/?a|none|null|unavailable)\b", re.I)

# Venues that are repositories/aggregators: their "publication year" is often the
# deposit date, not the real publication date, which corrupts trend analysis.
REPO_RE = re.compile(
    r"zenodo|dspace|ssrn|doaj|\bhal\b|institutional|repositor|figshare|\btib\b|"
    r"publica\b|escholarship|calhoun|digital library of|research insight", re.I)

# Overly generic OpenAlex concepts: they say nothing about a person's interests.
GENERIC_KEYWORDS = {
    "computer science", "engineering", "mathematics", "science", "business",
    "physics", "psychology", "biology", "medicine", "chemistry", "geography",
    "economics", "philosophy", "sociology", "political science", "law", "art",
    "humanities", "materials science", "environmental science", "geology",
    "history", "mathematical optimization", "operations research",
}

# OpenAlex concept names carry a disambiguating qualifier: "Margin (machine
# learning)" is useful, "Closure (psychology)" is noise. Keep only CS-like ones.
CS_QUALIFIERS = {
    "machine learning", "computing", "computer science", "mathematics",
    "abstract data type", "programming language", "statistics", "graph theory",
    "signal processing", "computer graphics", "information retrieval", "database",
    "software", "operating system", "networking", "telecommunications",
    "genetic algorithm", "uml", "set theory", "mathematical analysis",
    "geometry", "group theory", "cybernetics", "data mining", "computer network",
    "computer security", "algorithm", "cryptography", "robotics",
}


# ------------------------------------------------------------------ helpers
def norm_text(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    x = unicodedata.normalize("NFKC", str(x))
    return re.sub(r"\s+", " ", x).strip()


def name_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[-.]", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return " ".join(s.split())


def doi_key(doi: str) -> str:
    d = norm_text(doi).lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    return d


def clean_keyword_list(raw: str):
    out, seen = [], set()
    for k in str(raw).split(";"):
        k = norm_text(k).lower()
        if not k:
            continue
        m = re.search(r"\(([^)]*)\)\s*$", k)
        base = re.sub(r"\s*\([^)]*\)\s*$", "", k)
        if m and m.group(1).strip() not in CS_QUALIFIERS:
            continue                       # off-domain sense of the word
        if base in GENERIC_KEYWORDS or k in GENERIC_KEYWORDS:
            continue
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


class _UnionFind:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ------------------------------------------------------------------ agent
class DataAgent(AgentRunnable):
    name = "DataAgent"

    # ---------- public entry point ----------
    def run(self, state: dict) -> dict:
        path = state.get("data_path", self.cfg.data_path)
        self.log.info("Loading %s", path)
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        report = []

        def snap(step, d):
            report.append({"step": step, "rows": len(d),
                           "papers": d["paper_id"].nunique(),
                           "researchers": d["researcher_id"].nunique()})

        snap("raw", df)
        df = self._normalise(df)
        df = self._drop_invalid(df)
        snap("after_validation", df)

        if self.cfg.sample_papers:                       # dev/test shortcut: random paper subset
            ids = df["paper_id"].drop_duplicates()
            keep = ids.sample(min(self.cfg.sample_papers, len(ids)), random_state=self.cfg.random_state)
            df = df[df["paper_id"].isin(set(keep))].copy()
            snap("after_sampling", df)

        if self.cfg.drop_repository_records:
            is_repo = df["venue"].str.contains(REPO_RE, na=False)
            df = df[~is_repo].copy()
            snap("after_dropping_repository_records", df)

        df, n_paper_merges = self._merge_duplicate_papers(df)
        snap("after_paper_deduplication", df)

        n_author_merges = 0
        if self.cfg.merge_duplicate_authors:
            df, n_author_merges = self._merge_duplicate_authors(df)
            snap("after_author_merging", df)

        df["keywords"] = df["keywords"].map(lambda s: "; ".join(clean_keyword_list(s)))
        df["openalex_topics"] = df["openalex_topics"].map(
            lambda s: "; ".join(t for t in (norm_text(x) for x in s.split(";")) if t))
        df = df[df["keywords"].str.len() + df["openalex_topics"].str.len() > 0].copy()
        snap("after_keyword_cleaning", df)

        tables = self.tables_from_long(df)
        summary = {
            "duplicate_paper_ids_merged": n_paper_merges,
            "duplicate_author_ids_merged": n_author_merges,
            "final_papers": len(tables["papers"]),
            "final_authors": len(tables["authors"]),
            "final_rows": len(df),
            "authors_with_>=2_papers": int((tables["authors"]["n_papers"] >= 2).sum()),
            "authors_with_>=3_papers": int((tables["authors"]["n_papers"] >= 3).sum()),
            "coauthor_edges": len(tables["edges"]),
            "median_papers_per_author": float(tables["authors"]["n_papers"].median()),
            "year_min": int(tables["papers"]["year"].min()),
            "year_max": int(tables["papers"]["year"].max()),
        }
        self._save(tables, report, summary)
        return {"long": df, **tables, "data_report": report, "data_summary": summary}

    # ---------- cleaning steps ----------
    def _normalise(self, df):
        text_cols = ["researcher_id", "researcher_name", "paper_id", "paper_title",
                     "abstract", "keywords", "publication_date", "doi",
                     "affiliations", "venue", "cs_domain", "openalex_topics"]
        for c in text_cols:
            df[c] = df[c].map(norm_text)
        df["researcher_id"] = df["researcher_id"].str.replace(
            r"^https?://openalex\.org/", "", regex=True)
        df["paper_id"] = df["paper_id"].str.replace(
            r"^https?://openalex\.org/", "", regex=True)
        df["publication_year"] = pd.to_numeric(df["publication_year"], errors="coerce")
        df["citations"] = pd.to_numeric(df["citations"], errors="coerce").fillna(0).clip(lower=0).astype(int)
        return df

    def _drop_invalid(self, df):
        n_words = df["abstract"].str.split().str.len()
        ok = (
            (df["researcher_id"] != "") & (df["paper_id"] != "")
            & (df["researcher_name"] != "") & (df["paper_title"] != "")
            & df["publication_year"].between(1950, 2100)
            & (n_words >= self.cfg.min_abstract_words)
            & ~df["abstract"].str.match(PLACEHOLDER_RE)
        )
        df = df[ok].copy()
        df["publication_year"] = df["publication_year"].astype(int)
        return df.drop_duplicates(["researcher_id", "paper_id"])

    def _merge_duplicate_papers(self, df):
        """Same DOI, or same (long) title plus a shared author / same abstract start."""
        pp = df.drop_duplicates("paper_id")[["paper_id", "doi", "paper_title", "abstract"]].copy()
        pp["dkey"] = pp["doi"].map(doi_key)
        pp["tkey"] = pp["paper_title"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        pp["akey"] = pp["abstract"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True).str[:120]
        authors_of = df.groupby("paper_id")["researcher_id"].agg(set).to_dict()

        uf = _UnionFind(pp["paper_id"])
        for _, g in pp[pp["dkey"] != ""].groupby("dkey"):
            ids = g["paper_id"].tolist()
            for other in ids[1:]:
                uf.union(ids[0], other)
        long_title = pp["paper_title"].str.len() >= self.cfg.min_title_chars_for_dedup
        for _, g in pp[long_title].groupby("tkey"):
            rows = g.to_dict("records")
            for a, b in itertools.combinations(rows, 2):
                if (authors_of[a["paper_id"]] & authors_of[b["paper_id"]]) or a["akey"] == b["akey"]:
                    uf.union(a["paper_id"], b["paper_id"])

        # canonical = paper with most citations, then longest abstract
        meta = df.drop_duplicates("paper_id").set_index("paper_id")
        roots = {}
        for pid in pp["paper_id"]:
            roots.setdefault(uf.find(pid), []).append(pid)
        canon = {}
        for members in roots.values():
            best = max(members, key=lambda p: (meta.at[p, "citations"], len(meta.at[p, "abstract"])))
            for m in members:
                canon[m] = best
        n_merged = sum(1 for k, v in canon.items() if k != v)
        if n_merged == 0:
            return df, 0

        paper_cols = ["paper_title", "abstract", "keywords", "publication_year",
                      "publication_date", "doi", "citations", "venue", "openalex_topics"]
        df = df.copy()
        df["canon"] = df["paper_id"].map(canon)
        domains = df.groupby("canon")["cs_domain"].agg(
            lambda s: "; ".join(sorted({x.strip() for v in s for x in v.split(";") if x.strip()})))
        for c in paper_cols:
            df[c] = df["canon"].map(meta[c])
        df["cs_domain"] = df["canon"].map(domains)
        df["paper_id"] = df["canon"]
        df = df.drop(columns="canon").drop_duplicates(["researcher_id", "paper_id"])
        return df, n_merged

    def _merge_duplicate_authors(self, df):
        """Merge OpenAlex IDs that are very likely the same person: identical
        normalised name, a shared affiliation, and never listed on the same paper
        (two people on the same paper cannot be one person)."""
        df = df.copy()
        df["name_key"] = df["researcher_name"].map(name_key)
        df["aff_set"] = df["affiliations"].map(
            lambda s: {a.strip().lower() for a in s.split(";") if a.strip()})
        info = df.groupby("researcher_id").agg(
            name_key=("name_key", "first"),
            papers=("paper_id", lambda s: set(s)),
            affs=("aff_set", lambda s: set().union(*s)),
        )
        alias = {}
        for _, grp in info.groupby("name_key"):
            if len(grp) < 2:
                continue
            groups = []
            grp = grp.assign(n=grp["papers"].map(len)).sort_values("n", ascending=False)
            for aid, row in grp.iterrows():
                for g in groups:
                    if (g["affs"] & row["affs"]) and not (g["papers"] & row["papers"]):
                        alias[aid] = g["ids"][0]
                        g["ids"].append(aid)
                        g["papers"] |= row["papers"]
                        g["affs"] |= row["affs"]
                        break
                else:
                    groups.append({"ids": [aid], "papers": set(row["papers"]), "affs": set(row["affs"])})
        if alias:
            df["researcher_id"] = df["researcher_id"].map(lambda a: alias.get(a, a))
            df = df.drop_duplicates(["researcher_id", "paper_id"])
        return df.drop(columns=["name_key", "aff_set"]), len(alias)

    # ---------- table construction (also used for the temporal cutoff) ----------
    @staticmethod
    def tables_from_long(df: pd.DataFrame) -> dict:
        df = df.copy()
        df["first_aff"] = df["affiliations"].map(lambda s: s.split(";")[0].strip() if s else "")
        papers = df.groupby("paper_id").agg(
            title=("paper_title", "first"), abstract=("abstract", "first"),
            keywords=("keywords", "first"), topics=("openalex_topics", "first"),
            year=("publication_year", "first"), venue=("venue", "first"),
            citations=("citations", "first"), doi=("doi", "first"),
            domains=("cs_domain", "first"), n_authors=("researcher_id", "nunique"),
        ).reset_index()

        def mode(s):
            s = s[s != ""]
            return s.mode().iat[0] if len(s) else ""

        authors = df.groupby("researcher_id").agg(
            name=("researcher_name", mode), affiliation=("first_aff", mode),
            n_papers=("paper_id", "nunique"), first_year=("publication_year", "min"),
            last_year=("publication_year", "max"), total_citations=("citations", "sum"),
        ).reset_index().rename(columns={"researcher_id": "author_id"})

        pa = df[["paper_id", "researcher_id", "publication_year"]].rename(
            columns={"researcher_id": "author_id", "publication_year": "year"}
        ).drop_duplicates(["paper_id", "author_id"]).reset_index(drop=True)

        edge_rows = {}
        for _, g in pa.groupby("paper_id"):
            yr = int(g["year"].iat[0])
            for a, b in itertools.combinations(sorted(set(g["author_id"])), 2):
                e = edge_rows.get((a, b))
                if e is None:
                    edge_rows[(a, b)] = [1, yr, yr]
                else:
                    e[0] += 1
                    e[1] = min(e[1], yr)
                    e[2] = max(e[2], yr)
        edges = pd.DataFrame(
            [{"author_a": a, "author_b": b, "weight": v[0], "first_year": v[1], "last_year": v[2]}
             for (a, b), v in edge_rows.items()],
            columns=["author_a", "author_b", "weight", "first_year", "last_year"])
        return {"papers": papers, "authors": authors, "paper_authors": pa, "edges": edges}

    @classmethod
    def restrict_to_year(cls, long_df: pd.DataFrame, cutoff: int) -> dict:
        """Everything the other agents may see when only papers <= cutoff exist."""
        sub = long_df[long_df["publication_year"] <= cutoff]
        return {"long": sub, **cls.tables_from_long(sub)}

    # ---------- persistence ----------
    def _save(self, tables, report, summary):
        out = os.path.join(self.cfg.out_dir, "clean")
        os.makedirs(out, exist_ok=True)
        for k, v in tables.items():
            v.to_csv(os.path.join(out, f"{k}.csv"), index=False)
        pd.DataFrame(report).to_csv(os.path.join(out, "data_quality_report.csv"), index=False)
        pd.Series(summary).to_csv(os.path.join(out, "data_summary.csv"), header=["value"])
