"""Command-line interface.

    python cli.py ingest docs/*.pdf          # index PDFs (and classify them)
    python cli.py docs                       # list indexed documents
    python cli.py search "parental leave"    # hybrid retrieval only, no LLM
    python cli.py chat                       # interactive Q&A with history
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from kb_assistant import KnowledgeAssistant


def main() -> None:
    p = argparse.ArgumentParser(description="Enterprise AI Knowledge Assistant")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("paths", nargs="+")
    ing.add_argument("--no-classify", action="store_true")
    sub.add_parser("docs")
    se = sub.add_parser("search")
    se.add_argument("query")
    ch = sub.add_parser("chat")
    ch.add_argument("--conversation", help="resume an existing conversation id")
    args = p.parse_args()

    kb = KnowledgeAssistant()

    if args.cmd == "ingest":
        files = [f for pattern in args.paths for f in glob.glob(pattern)] or args.paths
        for f in files:
            try:
                r = kb.ingest_pdf(Path(f).name, Path(f).read_bytes(),
                                  classify=not args.no_classify)
            except Exception as exc:
                print(f"✗ {f}: {exc}")
                continue
            status = "duplicate, skipped" if r.duplicate else f"{r.num_chunks} chunks"
            print(f"✓ {f}: {status} [{r.document.category or 'unclassified'}]")
            if r.warning:
                print(f"  ! {r.warning}")

    elif args.cmd == "docs":
        for d in kb.store.list_documents():
            print(f"{d.id[:8]}  {d.filename:40.40}  {d.num_pages:>4}p  {d.category or '-'}")

    elif args.cmd == "search":
        for n, h in enumerate(kb.search(args.query), start=1):
            rr = "-" if h.rerank_score is None else f"{h.rerank_score:.2f}"
            print(f"#{n} {h.chunk.filename} p.{h.chunk.page}  dense={h.dense_rank} "
                  f"bm25={h.sparse_rank} rrf={h.rrf_score:.4f} rerank={rr}")
            print("   " + h.chunk.text[:200].replace("\n", " ") + "…\n")

    elif args.cmd == "chat":
        cid = args.conversation or kb.store.create_conversation()
        print(f"Conversation {cid}. Empty line to quit.\n")
        while q := input("you> ").strip():
            res = kb.ask(cid, q)
            print(f"\nassistant> {res.answer.text}\n")
            for c in res.answer.citations:
                print(f"  [{c.number}] {c.filename} p.{c.page}: “{c.cited_text[:120]}”")
            print()


if __name__ == "__main__":
    main()
