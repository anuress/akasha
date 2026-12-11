"""MCP surface: thin wrappers over the same core functions the CLI calls.

Deleting is deliberately absent. An unattended agent should not hold a delete button;
rm, restore and purge stay at the CLI.
"""
from __future__ import annotations

import contextvars
import dataclasses
import itertools
import json
import sqlite3
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from akasha import feed as feed_core
from akasha import fsck
from akasha import knowledge as kb
from akasha import links as lk
from akasha import vectors
from akasha.config import Config, load_config
from akasha.config_edit import ConfigWriteError
from akasha.db import SchemaMismatch, connect
from akasha.events import emit
from akasha.features import show as feature_show_core
from akasha.gitctx import resolve_repo
from akasha.markdown import outline, section_numbers, sections_of, strip_data_uris
from akasha.markdown import parse_frontmatter as read_frontmatter
from akasha.search import iso_date, link_candidates, search as do_search
from akasha.security import redact, scrub_injection
from akasha.splitters import FeedSettings, Unit


def _ctx():
    cfg = load_config()
    return connect(cfg.db_path), cfg


def _resolved_repo(cfg: Config, args: dict) -> str | None:
    return resolve_repo(cfg, Path.cwd(), args.get("repo"))[0]


# The caller is an agent with a context window, so how much a tool returns is part of its
# contract. These ceilings only bite on the pathological case (a single chunk can be
# megabytes); ordinary results pass untouched.
MAX_HIT_CHARS = 2000
MAX_DOC_CHARS = fsck.MAX_READ_CHARS

# Under this the whole document costs less context than the extra round trip an outline
# costs; most documents are well under it.
OUTLINE_OVER = 8000
# The opening is usually short; the cap stops a long preamble becoming the next big read.
OPENING_CHARS = 1500
# Append logs can have over a hundred headings; the outline must not become a big read.
OUTLINE_CHARS = 3000
# Enough for the sections a search pointed at, and under a third of the old 20k read.
MATCHED_CHARS = 6000
# A search older than this probably belonged to an earlier question.
RECENT_SECONDS = 1800

# Search memory is per session: each client process spawns its own server, so this dies
# with the session and is never shared between agents.
_remembering = False
_recent: dict[str, tuple[float, list[int]]] = {}


MAX_FINDINGS = 50
FSCK_LIMIT = 10
TIMELINE_LIMIT = 15
# A near-duplicate a few places down the list is common: recall at 15 is noticeably
# better than at 10 for a few dozen extra tokens.
FOLD_LIMIT = 15

# A dataset cell is stored and read whole, but one may be megabytes; this is more than any
# cell worth quoting and still bounded. The change list is capped for the same reason.
MAX_CELL_CHARS = 4000
FEED_QUERY_LIMIT = 20
MAX_FEED_CHANGES = feed_core.CHANGE_LINE_CAP
# A query answer is a list of rows, so it needs its own ceiling on top of the per-cell one.
MAX_FEED_RESPONSE_CHARS = 60_000
# A refusal out of a dataset tool can quote export text (an unknown column names every
# header), so these tools' error messages cross the same boundary as their output.
DATASET_TOOLS = frozenset({"knowledge_feed", "knowledge_feed_get", "knowledge_feed_query"})


def remember_searches(transport: str) -> None:
    """Remember which sections a search hit, for the reads that follow in this session."""
    if transport != "stdio":
        raise ValueError("search memory is per session and needs the stdio transport")
    global _remembering
    _remembering = True


def _section_index(conn, hits) -> dict[str, int]:
    """Chunk id to section number, in one query for the whole result set.

    A hit carries the section it sits in, so the caller can ask for that section. The
    number comes from the index while `knowledge_get` numbers the file.
    """
    prose = [h for h in hits if h.unit is None]
    if not prose:
        return {}
    ids = sorted({h.document_id for h in prose})
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, document_id, heading FROM chunks WHERE document_id IN ({marks}) "
        "ORDER BY document_id, ord", ids).fetchall()
    per_doc: dict[str, list[tuple[str, str]]] = {}
    for row in rows:
        per_doc.setdefault(row["document_id"], []).append((row["id"], row["heading"]))
    index: dict[str, int] = {}
    for chunk_rows in per_doc.values():
        numbers = section_numbers([heading for _id, heading in chunk_rows])
        for (chunk_id, _heading), number in zip(chunk_rows, numbers):
            index[chunk_id] = number
    return index


def _remember(hits, sections: dict[str, int]) -> None:
    """Record per document the sections this search hit, in rank order, without
    duplicates. Section numbers rather than chunk ids: a reindex gives new ids.
    """
    now = time.monotonic()
    for doc_id in {h.document_id for h in hits if h.unit is None}:
        numbers: list[int] = []
        for h in hits:
            if h.unit is None and h.document_id == doc_id:
                # A reindex can land between the search and this lookup; a hit it renamed
                # has no number, and there is none to invent.
                number = sections.get(h.id)
                if number is not None and number not in numbers:
                    numbers.append(number)
        _recent[doc_id] = (now, numbers)
    for doc_id, (seen, _numbers) in list(_recent.items()):
        if now - seen > RECENT_SECONDS:
            del _recent[doc_id]


def _cap(text: str, limit: int, offset: int = 0) -> tuple[str, int]:
    """At most `limit` characters from `offset`, and how many were withheld. The count is
    returned rather than implied by a marker: "there is more" is something a caller can
    act on."""
    text = text or ""
    window = text[offset:offset + limit] if limit > 0 else ""
    return window, max(len(text) - offset - len(window), 0)


def _at_least(args: dict, name: str, default: int, low: int = 1, high: int | None = None) -> int:
    value = args.get(name, default)
    if not isinstance(value, int) or value < low or (high is not None and value > high):
        bound = f"{low} to {high}" if high is not None else f"at least {low}"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


def _knowledge_search(args: dict):
    limit = _at_least(args, "limit", 5)
    if args.get("as_of") is not None:
        iso_date(args["as_of"])
    conn, cfg = _ctx()
    repo = _resolved_repo(cfg, args)
    hits = do_search(
        conn, args["q"], cfg=cfg, repo=repo, feature=args.get("feature"),
        source=args.get("source"), kind=args.get("kind"), limit=limit,
        include_archived=args.get("include_archived", False),
        all_repos=args.get("all_repos", False), match_mode=args.get("match_mode", "auto"),
        as_of=args.get("as_of"))
    max_chars = args.get("max_chars", MAX_HIT_CHARS)

    sections = _section_index(conn, hits)

    # A Hit has no source, so one lookup covers every hit.
    sources: dict[str, str] = {}
    if hits:
        ids = [h.document_id for h in hits]
        marks = ",".join("?" * len(ids))
        sources = {r["id"]: r["source"] for r in conn.execute(
            f"SELECT id, source FROM documents WHERE id IN ({marks})", ids)}

    out = []
    for h in hits:
        # Chunks indexed before the scan existed sit raw in the table, so the body is
        # scrubbed on the way out: a live instruction-shaped span must not reach the caller.
        text, fired = scrub_injection(h.text)
        if fired:
            emit(conn, "security.injection", document=h.document_id, path=h.path, rules=fired)
        text, withheld = _cap(text, max_chars)
        hit = dataclasses.replace(h, text=text).as_dict(withheld)
        if h.unit is None:
            # Set after as_dict, which drops falsy values: section 0 is real. A reindex
            # between the search and the index lookup renames the chunks, so a hit can have
            # no number: it still stands, just without one.
            if h.id in sections:
                hit["section"] = sections[h.id]
        if kb.readonly_hint(sources.get(h.document_id, "native")) is not None:
            hit["writable"] = False
        out.append(hit)

    if _remembering:
        _remember(hits, sections)

    # The query is user text, so it passes through the same redaction as other output.
    query_text, _ = redact(args["q"])
    emit(conn, "knowledge.searched", query=query_text, ids=[h.document_id for h in hits],
         count=len(hits),
         mode="all_repos" if args.get("all_repos") else ("repo" if repo else "default"),
         match_mode=args.get("match_mode", "auto"))
    return out


def _matched_sections(doc_id: str, secs: list) -> list[dict]:
    """The sections this session's last search of the document hit, in rank order."""
    entry = _recent.get(doc_id)
    if not _remembering or entry is None or time.monotonic() - entry[0] > RECENT_SECONDS:
        return []
    by_number = {s.number: s for s in secs}
    matched: list[dict] = []
    used = 0
    for number in entry[1]:
        section = by_number.get(number)
        # Section 0 is the opening, which the outline response already carries as text.
        if number == 0 or section is None:
            continue
        if used >= MATCHED_CHARS:
            break
        piece, withheld = _cap(section.text, MATCHED_CHARS - used)
        item = {"section": number, "heading": section.heading, "text": piece}
        if withheld:
            item["withheld_chars"] = withheld
        matched.append(item)
        used += len(piece)
    return matched


def _knowledge_get(args: dict):
    conn, cfg = _ctx()
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (args["id"],)).fetchone()
    if row is None:
        return {"error": kb.unknown_document_message(args["id"])}
    text, redacted, fired = kb.readable(row["path"], cfg)
    if fired:
        emit(conn, "security.injection", document=row["id"], path=row["path"], rules=fired)
    explicit = args.get("max_chars") is not None or args.get("offset") is not None
    max_chars = MAX_DOC_CHARS if args.get("max_chars") is None else _at_least(
        args, "max_chars", MAX_DOC_CHARS)
    offset = 0 if args.get("offset") is None else _at_least(args, "offset", 0, low=0)
    section = args.get("section")
    secs = sections_of(text)
    withheld = 0
    tail_key = None

    if section is not None:
        if not secs:
            return {"error": "this document has no sections; omit section to read it"}
        picked = next((s for s in secs if s.number == section), None)
        if picked is None:
            return {"error": f"section {section} not found; this document has "
                             f"sections {secs[0].number}..{secs[-1].number}"}
        body, withheld = _cap(picked.text, max_chars, offset)
        result = {"id": row["id"], "title": row["title"], "path": row["path"],
                  "status": row["status"], "section": picked.number,
                  "heading": picked.heading, "text": body}
        mode = "section"
    elif not explicit and len(text) > OUTLINE_OVER and any(s.number >= 1 for s in secs):
        opening = next((s for s in secs if s.number == 0), None)
        body, _cut = _cap(opening.text if opening else "", OPENING_CHARS)
        matched = _matched_sections(row["id"], secs)
        result = {"id": row["id"], "title": row["title"], "path": row["path"],
                  "status": row["status"], "text": body,
                  "outline": outline(secs, OUTLINE_CHARS)}
        if matched:
            result["sections"] = matched
        body_len = len(strip_data_uris(read_frontmatter(text)[1]))
        withheld = max(body_len - len(body) - sum(len(m["text"]) for m in matched), 0)
        result["withheld_chars"] = withheld
        tail_key = "Outline only: knowledge_get(id, section=N) for a section's text"
        mode = "outline"
    else:
        body, withheld = _cap(text, max_chars, offset)
        result = {"id": row["id"], "title": row["title"], "path": row["path"],
                  "status": row["status"], "text": body}
        mode = "text"

    # Every mode carries the same extra fields text mode always has.
    for name, value in (("redacted", redacted), ("injection", fired),
                        ("withheld_chars", withheld), ("offset", offset)):
        if value:
            result[name] = value
    hint = kb.readonly_hint(row["source"])
    if hint is not None:
        result["writable"] = False
        result["readonly_hint"] = hint
    if tail_key is not None:
        result["next"] = tail_key

    chars = len(result.get("text") or "") + len(result.get("outline") or "")
    chars += sum(len(s["text"]) for s in result.get("sections") or [])
    if chars:
        payload = {"document": row["id"], "source": row["source"], "mode": mode,
                   "chars": chars}
        if offset:
            payload["offset"] = offset
        emit(conn, "knowledge.read", **payload)
    return result


def _fold_candidates(conn, cfg, title: str, body: str) -> dict:
    """Documents the new one may belong in. Looked up before the write: once the document
    exists, a query drawn from its own text matches itself and starves the real neighbours.

    A failure here must neither lose the document nor claim the base held no near
    duplicate, so the reason is returned for the response to carry."""
    try:
        hits = link_candidates(conn, cfg, title, body, limit=FOLD_LIMIT)
    except Exception as exc:
        return {"fold_candidates_unavailable": f"{type(exc).__name__}: {exc}"}
    ranked: list[str] = []
    for h in hits:
        if h.document_id not in ranked:
            ranked.append(h.document_id)
    if not ranked:
        return {}
    titles = {r["id"]: r["title"] for r in conn.execute(
        f"SELECT id, title FROM documents WHERE id IN ({','.join('?' * len(ranked))})", ranked)}
    return {"fold_candidates": [{"id": d, "title": titles.get(d, "")} for d in ranked]}


def _refuse_convention(kind: str | None) -> None:
    # A convention is injected into every session brief for its repo as an instruction.
    if (kind or "").lower() == "convention":
        raise PermissionError(
            "kind='convention' is CLI-only: it becomes a standing instruction in every "
            "session. Record findings with kind='finding' instead.")


def _refuse_convention_edit(conn, doc_id: str) -> None:
    # Reading the kind from the row, not the argument: the target is what matters.
    row = conn.execute("SELECT kind FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is not None and row["kind"] == "convention":
        raise PermissionError(
            f"{doc_id} is a convention: conventions are CLI-only, because each is a "
            "standing instruction in every session. Record new findings with "
            "knowledge_write instead.")


def _written(conn, tool: str, doc_id: str, **extra) -> None:
    emit(conn, "knowledge.written", tool=tool, document=doc_id, **extra)


def _knowledge_write(args: dict):
    conn, cfg = _ctx()
    kind = args.get("kind", "reference")
    _refuse_convention(kind)
    for old_id in args.get("supersedes") or []:
        _refuse_convention_edit(conn, old_id)
    repo = _resolved_repo(cfg, args)
    fold = _fold_candidates(conn, cfg, args["title"], args["body"])
    doc_id = kb.write(conn, cfg, args["title"], args["body"], repo=repo,
                      feature=args.get("feature"), kind=kind,
                      supersedes=args.get("supersedes"),
                      new_kind=args.get("new_kind", False))
    _written(conn, "knowledge_write", doc_id, repo=repo)
    # repo is echoed because it is derived, not always what the caller typed.
    return {"id": doc_id, "repo": repo, **fold}


def _knowledge_update(args: dict):
    conn, cfg = _ctx()
    _refuse_convention(args.get("kind"))
    _refuse_convention_edit(conn, args["id"])
    kb.update(conn, cfg, args["id"], expected_updated=args.get("expected_updated"),
              body=args.get("body"), match=args.get("match"),
              replacement=args.get("replacement"), title=args.get("title"),
              kind=args.get("kind"), status=args.get("status"))
    _written(conn, "knowledge_update", args["id"])
    return {"id": args["id"]}


def _knowledge_append(args: dict):
    conn, cfg = _ctx()
    _refuse_convention_edit(conn, args["id"])
    kb.append(conn, cfg, args["id"], args["text"], heading=args.get("heading"))
    _written(conn, "knowledge_append", args["id"])
    row = conn.execute("SELECT path, source FROM documents WHERE id = ?",
                       (args["id"],)).fetchone()
    result = {"id": args["id"]}
    if row["source"] == "native":
        path = Path(row["path"])
        try:
            file_stat = path.stat()
        except FileNotFoundError:
            pass  # The append and event succeeded; a concurrent deletion leaves no size to report.
        except OSError as exc:
            result["size_check_unavailable"] = (
                f"append succeeded, but {type(exc).__name__} prevented the size check")
        else:
            if file_stat.st_size > fsck.MAX_READ_CHARS:
                try:
                    chars = len(path.read_text(errors="replace"))
                except FileNotFoundError:
                    pass  # The append and event succeeded; a concurrent deletion leaves no size to report.
                except OSError as exc:
                    result["size_check_unavailable"] = (
                        f"append succeeded, but {type(exc).__name__} prevented the size check")
                else:
                    if chars > fsck.MAX_READ_CHARS:
                        result["size_warning"] = (
                            f"{chars} chars, over the {fsck.MAX_READ_CHARS}-char knowledge_get window; "
                            f"write a summary with supersedes=[{args['id']}] instead of appending further")
    return result


def _knowledge_archive(args: dict):
    conn, cfg = _ctx()
    _refuse_convention_edit(conn, args["id"])
    doc_id = kb.archive(conn, cfg, args["id"])
    _written(conn, "knowledge_archive", doc_id)
    return {"id": doc_id}


def _knowledge_fsck(args: dict):
    limit = _at_least(args, "limit", FSCK_LIMIT)
    conn, cfg = _ctx()
    return fsck.report(conn, cfg, limit)


def _knowledge_timeline(args: dict):
    limit = _at_least(args, "limit", TIMELINE_LIMIT)
    conn, cfg = _ctx()
    return kb.timeline(conn, feature=args.get("feature"), repo=_resolved_repo(cfg, args),
                       limit=limit)


def _knowledge_related(args: dict):
    depth = _at_least(args, "depth", 1, high=5)
    conn, _ = _ctx()
    if depth > 1:
        return lk.graph(conn, args["id"], depth=depth)
    return lk.related(conn, args["id"])


def _feature_show(args: dict):
    conn, _ = _ctx()
    return feature_show_core(conn, args["slug"])


def _feed_settings(name: str, raw) -> FeedSettings | None:
    """`None` reuses the settings the last feed stored. Anything else is one object keyed
    by `FeedSettings` fields; an unknown key is refused with the allowed ones named,
    because a silently ignored setting would feed the wrong columns."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"settings must be an object, got {type(raw).__name__}")
    allowed = list(FeedSettings.__dataclass_fields__)
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(f"unknown settings {', '.join(map(repr, unknown))}; "
                         f"allowed: {', '.join(allowed)}")
    # Validated through the stored-settings rule, so the two cannot drift apart.
    return feed_core._settings_from({"settings": raw}, name)


def _defuse(cfg, text: str) -> tuple[str, list[str]]:
    """Redaction, when the policy is on, then the injection scrub — the order knowledge_get
    uses. A row fed while scanning was off is still raw in the table, so this boundary is
    the only thing between it and a caller."""
    if cfg.scan_secrets:
        text, _hits = redact(text)
    return scrub_injection(text)


def _scrub_out(cfg, text: str | None, fired: set[str]) -> str | None:
    """One returned string, defused. Rules collect into `fired` so a whole response records
    one event instead of one per cell."""
    if not text:
        return text
    cleaned, rules = _defuse(cfg, text)
    fired.update(rules)
    return cleaned


def _flag_injection(conn, cfg, dataset: str, rules) -> None:
    if not rules:
        return
    path = feed_core._dataset_doc(cfg, dataset)
    row = (conn.execute("SELECT id FROM documents WHERE path = ? AND deleted_at IS NULL",
                        (str(path),)).fetchone() if path else None)
    emit(conn, "security.injection", dataset=dataset,
         document=row["id"] if row else None, path=str(path) if path else None,
         rules=sorted(rules))


def _capped_cell(cfg, value: str | None, fired: set[str]) -> tuple[str | None, int]:
    """One string, defused before it is cut: a span straddling the boundary would
    otherwise escape the scrub. A missing value stays missing, not empty."""
    if value is None:
        return None, 0
    return _cap(_scrub_out(cfg, value, fired), MAX_CELL_CHARS)


def _capped_key(cfg, key: str | None, fired: set[str]) -> tuple[str | None, int]:
    """A key the scan policy hides is no longer the identity that pairs a row across
    imports — the write path drops it for the same reason — so the locator takes over."""
    if key is None:
        return None, 0
    if cfg.scan_secrets and redact(key)[0] != key:
        return None, 0
    return _capped_cell(cfg, key, fired)


def _unique_field_name(name: str, taken: set[str]) -> str:
    """A dict cannot hold one name twice. Defusing two headers can land them on one name —
    the scrub strips an invisible character between them, and two secrets redact to one
    placeholder — so the later column is numbered, as the splitter numbers duplicates."""
    base, number = name, 2
    while name.casefold() in taken:
        name = f"{base} ({number})"
        number += 1
    taken.add(name.casefold())
    return name


def _unit_json(cfg, unit: Unit, fired: set[str]) -> dict:
    """One row as the caller reads it: every string defused, every long one capped, and
    what was cut said per name. A header, a label and a key are export text too."""
    fields: dict[str, str] = {}
    withheld: dict[str, int] = {}
    taken: set[str] = set()
    for field, value in unit.fields.items():
        name = _unique_field_name(_scrub_out(cfg, field, fired), taken)
        fields[name], cut = _capped_cell(cfg, value, fired)
        if cut:
            withheld[name] = cut
    key, key_cut = _capped_key(cfg, unit.key, fired)
    label, label_cut = _capped_cell(cfg, unit.label, fired)
    out = {"locator": unit.locator, "key": key, "label": label, "fields": fields}
    if withheld:
        out["withheld_chars"] = withheld
    # Outside withheld_chars, where a column named `key` or `label` would take the name.
    if key_cut:
        out["withheld_key"] = key_cut
    if label_cut:
        out["withheld_label"] = label_cut
    return out


def _stored_settings(cfg: Config, name: str) -> tuple[FeedSettings | None, bool]:
    """The settings the last feed stored, and whether an unreadable document counted as none.
    Unreadable still counts as none, because feed() reports an invalid dataset and refusing
    here would block the repair re-feed that fixes it; the replace is said out loud."""
    path = feed_core._dataset_doc(cfg, name)
    if path is None:
        return None, False
    try:
        return feed_core._settings_from(read_frontmatter(path.read_text())[0], name), False
    except (ValueError, OSError):
        return None, True


def _settings_replaced(old: FeedSettings, new: FeedSettings) -> list[str]:
    """Which settings a re-feed overwrote. A partial object replaces the rest, key
    included, and that changes how every row is addressed, so it cannot be silent."""
    changed = []
    for field in dataclasses.fields(FeedSettings):
        before, after = getattr(old, field.name), getattr(new, field.name)
        if before != after:
            changed.append(f"{field.name}: {json.dumps(before)} -> {json.dumps(after)}")
    return changed


def _refuse_first_feed_without_key(cfg: Config, name: str, settings: FeedSettings | None):
    """A key is what pairs a row across imports, so a first feed without one leaves the
    next import nothing to compare against: the caller hears it before a dataset exists."""
    if (settings is not None and settings.key is None
            and feed_core._dataset_doc(cfg, name) is None):
        raise ValueError(f"first feed of '{name}' needs settings.key")


def _change_json(cfg, identity: str, label: str, fields, fired: set[str]) -> dict:
    """One change-log entry. Identity, label and field names all come from the export, so
    they are defused like a cell before an agent reads the report."""
    return {"identity": _scrub_out(cfg, identity, fired),
            "label": _scrub_out(cfg, label, fired),
            "fields": [_scrub_out(cfg, field, fired) for field in sorted(fields)]}


def _change_rows(diff) -> list[tuple]:
    """The diff as the report's rows, added then removed then changed, stopping at the cap
    without building the rest: a large re-feed can change thousands of rows."""
    rows = itertools.chain(
        ((_identity(u), u.label, u.fields) for u in diff.added),
        ((_identity(u), u.label, u.fields) for u in diff.removed),
        ((c.identity, c.label, c.fields) for c in diff.changed))
    return list(itertools.islice(rows, MAX_FEED_CHANGES))


def _identity(unit: Unit) -> str:
    return f"key:{unit.key}" if unit.key is not None else unit.locator


def _knowledge_feed(args: dict):
    name = args["name"]
    settings = _feed_settings(name, args.get("settings"))
    conn, cfg = _ctx()
    path = Path(args["path"]).expanduser().resolve()
    if not path.is_file():
        # A FileNotFoundError is an OSError, which call_tool reports as infrastructure
        # trouble; a mistyped path is the caller's to fix.
        raise ValueError(f"{path} does not exist")
    # A key must exist before the first feed writes anything, and a re-feed that replaces
    # the settings has to say so; both read the dataset this name would land on.
    stored, unreadable = ((None, False) if settings is None
                          else _stored_settings(cfg, name))
    _refuse_first_feed_without_key(cfg, name, settings)
    # feed() owns repo resolution for the CLI and here alike, `*` refusal included.
    try:
        result = feed_core.feed(conn, cfg, path, name, settings, args.get("repo"))
    except FileNotFoundError as exc:
        # Only the export vanishing is the caller's to retry. Anything else missing (the
        # copy, a staging file) is infrastructure trouble, and its message carries paths.
        if exc.filename != str(path):
            raise
        message = f"{path.name} vanished before it could be fed; retry the feed"
        raise ValueError(message) from None
    if settings is not None:
        replaced = _settings_replaced(stored, settings) if stored is not None else []
        if replaced:
            result.warnings.append(f"settings replaced: {', '.join(replaced)}")
        elif unreadable:
            result.warnings.append("stored settings were unreadable and were replaced")
    if not result.unchanged:
        _written(conn, "knowledge_feed", result.doc_id, dataset=name)
    diff = result.diff
    fired: set[str] = set()
    changes = ([_change_json(cfg, *row, fired) for row in _change_rows(diff)]
               if diff is not None else [])
    counts = (len(diff.added), len(diff.removed), len(diff.changed)) if diff else (0, 0, 0)
    renamed = [[_scrub_out(cfg, old, fired), _scrub_out(cfg, new, fired)]
               for old, new in result.renamed]
    warnings = [_scrub_out(cfg, warning, fired) for warning in result.warnings]
    _flag_injection(conn, cfg, name, fired)
    return {
        "name": result.name, "repo": result.repo, "doc_id": result.doc_id,
        "copy": str(result.copy), "units": result.units, "unchanged": result.unchanged,
        "added": counts[0], "removed": counts[1], "changed": counts[2],
        "changes": changes,
        "withheld": max(sum(counts) - len(changes), 0),
        "renamed": renamed, "warnings": warnings,
        "redacted": result.redacted,
    }


def _knowledge_feed_get(args: dict):
    conn, cfg = _ctx()
    name = args["name"]
    fired: set[str] = set()
    row = _unit_json(cfg, feed_core.get_unit(conn, name, args["locator"]), fired)
    _flag_injection(conn, cfg, name, fired)
    return _shrink_to(row, MAX_FEED_RESPONSE_CHARS)


def _shrink_to(item: dict, budget: int) -> dict:
    """Make one row fit the ceiling: cut its cells in order, then drop whole fields when even
    empty ones overflow (a header name is a dict key, not a value) and count them. Only a
    pathological row gets here: one cell per field, each already at the cell cap."""
    for name in list(item["fields"]):
        excess = len(_json(item)) - budget
        if excess <= 0:
            return item
        value = item["fields"][name]
        keep = max(len(value) - excess, 0)
        item["fields"][name] = value[:keep]
        if keep < len(value):
            item.setdefault("withheld_chars", {})
            item["withheld_chars"][name] = (item["withheld_chars"].get(name, 0)
                                            + len(value) - keep)
    # Measured after each drop and its marker: `withheld_fields` is part of the row, so a
    # row that fits just before it is added does not fit after. Reversed, so the columns cut
    # first are the ones kept when any can stay.
    while item["fields"] and len(_json(item)) > budget:
        name = list(item["fields"])[-1]
        del item["fields"][name]
        item.get("withheld_chars", {}).pop(name, None)
        if not item.get("withheld_chars"):
            item.pop("withheld_chars", None)
        item["withheld_fields"] = item.get("withheld_fields", 0) + 1
    return item


def _knowledge_feed_query(args: dict):
    limit = _at_least(args, "limit", FEED_QUERY_LIMIT)
    conn, cfg = _ctx()
    name = args["name"]
    found = feed_core.query_units(conn, name, where=args.get("where") or (),
                                 fields=args.get("fields"), limit=limit)
    units: list[dict] = []
    fired: set[str] = set()
    used = 0
    # Every part of the answer counts against the ceiling, including what is added after the
    # size checks: the envelope, the comma before a second row, and `withheld_units`.
    envelope = len(_json({"units": []}))
    marker = len(',"withheld_units":') + len(str(len(found)))
    budget = MAX_FEED_RESPONSE_CHARS - envelope - marker
    for unit in found:
        item = _unit_json(cfg, unit, fired)
        size = len(_json(item)) + (1 if units else 0)
        # A first row is capped rather than dropped: an answer that says nothing is worse
        # than one that says little.
        if used + size > budget:
            if units:
                break
            item = _shrink_to(item, budget)
            size = len(_json(item))
        units.append(item)
        used += size
    _flag_injection(conn, cfg, name, fired)
    out: dict = {"units": units}
    if len(units) < len(found):
        out["withheld_units"] = len(found) - len(units)
    return out


def doctor_report(findings: list, limit: int = MAX_FINDINGS) -> dict:
    """Degraded and noteworthy findings, errors first so the cap cannot bury them. Healthy
    counts are the report, not the signal."""
    from akasha.doctor import exit_code

    actionable = sorted((f for f in findings if f.severity != "info"),
                        key=lambda f: 0 if f.severity == "error" else 1)
    return {"exit_code": exit_code(findings), "total": len(actionable),
            "findings": [{"kind": f.kind, "severity": f.severity, "detail": f.detail}
                         for f in actionable[:limit]],
            "withheld": max(len(actionable) - limit, 0)}


def _doctor(args: dict):
    from akasha.doctor import check

    limit = _at_least(args, "limit", MAX_FINDINGS)
    conn, cfg = _ctx()
    return doctor_report(check(cfg, conn), limit)


TOOLS = {
    "knowledge_search": _knowledge_search,
    "knowledge_get": _knowledge_get,
    "knowledge_write": _knowledge_write,
    "knowledge_update": _knowledge_update,
    "knowledge_append": _knowledge_append,
    "knowledge_archive": _knowledge_archive,
    "knowledge_fsck": _knowledge_fsck,
    "knowledge_timeline": _knowledge_timeline,
    "knowledge_related": _knowledge_related,
    "feature_show": _feature_show,
    "doctor": _doctor,
    "knowledge_feed": _knowledge_feed,
    "knowledge_feed_get": _knowledge_feed_get,
    "knowledge_feed_query": _knowledge_feed_query,
}

# Written for the agent that reads them in every session: short, and about what to pass.
DESCRIPTIONS = {
    "knowledge_search": (
        "Search the knowledge base; returns ranked chunks. Prefers the current repo but "
        "falls back to all repos (cross_repo marks those); pass all_repos=true when the "
        "question is not about this checkout. A strict match that finds nothing is retried "
        "as OR (relaxed marks those). Text is capped at max_chars; withheld_chars says how "
        "much was cut. neighbours counts linked documents: when above 0, knowledge_related "
        "may help. as_of (YYYY-MM-DD) answers from what was valid then."),
    "knowledge_get": (
        "Fetch one document by id. Over 8000 chars: its opening, an outline and the "
        "sections your last search hit; pass section=N for one section, or "
        "max_chars/offset for raw text."),
    "knowledge_write": (
        "Write a new document. Search first and use knowledge_append on an existing "
        "document rather than writing a near-duplicate. Record the decision rule, the "
        "numbers, what was ruled out and why, not a summary of what you read. If an earlier "
        "conclusion proved wrong, pass its id in supersedes. kind: reference, plan, spec, "
        "finding, review, progress, decision, gotcha, log. Set new_kind=true to register a "
        "new kind. The response lists "
        "fold_candidates, documents this may belong in; read them before treating the write "
        "as done. repo defaults to the current checkout and the response says which."),
    "knowledge_update": (
        "Correct a document in place; for new results use knowledge_append. To change one "
        "span, pass match (must occur exactly once) and replacement instead of the whole "
        "body. A match found zero or several times changes nothing and reports the count."),
    "knowledge_append": "Append a dated section to a document. Cheap and cannot overwrite.",
    "knowledge_archive": "Hide a document from default search. Reversible.",
    "knowledge_fsck": (
        "Integrity check of the knowledge base; changes nothing. Returns counts per kind, "
        "the first `limit` findings, and withheld, the number not listed."),
    "knowledge_timeline": (
        "Documents in the order they were written, optionally for one feature. repo "
        "defaults to the current checkout; '*' means every repo."),
    "knowledge_related": (
        "Documents linked to this one: citations and backlinks. depth above 1 walks further."),
    "knowledge_feed": (
        "feed a .csv/.xlsx export as a searchable dataset; reports changes; first feed "
        "needs settings.key"),
    "knowledge_feed_get": (
        "one dataset row by locator row:N or key:V, as search hits suggest"),
    "knowledge_feed_query": (
        "filter dataset rows: where F=v (exact) or F~v (contains)"),
    "feature_show": "How many documents carry a feature.",
    "doctor": (
        "What is degraded about this installation. exit_code 0 means healthy; findings are "
        "the errors and notes, errors first."),
}

# A handler failure the caller can act on is returned as a message; anything else is a
# bug and propagates (the framework reports it) after being recorded.
EXPECTED_ERRORS = (ValueError, KeyError, PermissionError, ConfigWriteError, kb.StaleWrite,
                   kb.ReadOnlySource, kb.DriftRefusal)

# Set by the validate middleware before the call and mutated in place by
# _record_tool_failure, so a failure recorded in a handler is not counted again when the
# framework turns it into an error result. A dict rather than a bool because the call runs
# in a worker thread, where a ContextVar.set() would not be visible to the caller.
_CURRENT_TOOL_CALL: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "akasha_current_tool_call", default=None)

def _field_names(error: object) -> str:
    """What a validate-phase event may keep of a framework error. The message echoes the
    offending argument values, so an exception reduces to its class and a message to its
    unindented lines, which are the field names; the indented detail is dropped."""
    if isinstance(error, BaseException):
        return type(error).__name__
    return "\n".join(line for line in str(error).splitlines() if line and not line[0].isspace())


def _record_tool_failure(tool: str, phase: str, error: object, **extra) -> None:
    """Best-effort audit of a failed call. Never raises: a broken counter must not mask
    the real error."""
    marker = _CURRENT_TOOL_CALL.get()
    if marker is not None:
        marker["recorded"] = True
    try:
        conn, _cfg = _ctx()
        text, _ = redact(_field_names(error) if phase == "validate" else str(error))
        emit(conn, "tool.failed", tool=tool, phase=phase, error=text, **extra)
    except Exception:                                          # noqa: BLE001
        pass


def _defused_refusal(tool: str, args: dict, message: str) -> str:
    """A dataset refusal quotes export text: an unknown column error names every header, and
    the caller had only seen them defused. Redact and scrub it like a cell, so filtering by a
    scrubbed header cannot hand the original instruction or secret back."""
    try:
        conn, cfg = _ctx()
        message, fired = _defuse(cfg, message)
        if fired and isinstance(args.get("name"), str):
            _flag_injection(conn, cfg, args["name"], fired)
    except Exception as exc:                                   # noqa: BLE001
        # A refusal must not become a traceback, and the fallback still fails closed: redact
        # needs no config, so a secret-shaped header cannot ride out on a broken boundary.
        _record_tool_failure(tool, "handler", exc)
        return scrub_injection(redact(message)[0])[0]
    return message


def _is_infrastructure(exc: Exception) -> bool:
    """Disk, database or schema trouble: not something the caller can fix, and its message
    carries paths. An OSError without an errno is a refusal of ours, not the OS's."""
    return (isinstance(exc, (sqlite3.Error, SchemaMismatch))
            or (isinstance(exc, OSError) and exc.errno is not None))


def call_tool(name: str, args: dict):
    if name not in TOOLS:
        raise KeyError(f"unknown tool: {name}")
    try:
        result = TOOLS[name](args)
    except Exception as exc:
        if _is_infrastructure(exc):
            _record_tool_failure(name, "handler", f"{type(exc).__name__}: {exc}")
            return {"error": f"{name} failed ({type(exc).__name__}); run akasha doctor"}
        if isinstance(exc, EXPECTED_ERRORS):
            message = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
            if name in DATASET_TOOLS:
                message = _defused_refusal(name, args, message)
            _record_tool_failure(name, "result", message)
            return {"error": message}
        _record_tool_failure(name, "handler", exc)
        raise
    if isinstance(result, dict) and "error" in result:
        _record_tool_failure(name, "result", result["error"])
    return result


def _is_error_result(result) -> bool:
    # The result a middleware sees is the wire dict (camelCase isError), though a typed
    # model is possible too.
    if isinstance(result, Mapping):
        return bool(result.get("isError", False))
    return bool(getattr(result, "is_error", False))


def _error_text(result) -> str:
    content = (result.get("content") if isinstance(result, Mapping)
               else getattr(result, "content", None))
    parts = []
    for block in content or []:
        text = block.get("text") if isinstance(block, Mapping) else getattr(block, "text", None)
        if text:
            parts.append(text)
    return " ".join(parts) or "tool call failed"


# One spelling per concept: a wrong spelling fails loudly naming the right one, instead of
# being silently aliased. Checked on the raw arguments, before the framework builds the
# tool's model; the schema error alone names only the field it wanted, not the one sent.
_WRONG_SPELLINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "knowledge_write": {"body": ("content", "text")},
    "knowledge_update": {"body": ("content", "text")},
    "knowledge_append": {"body": ("text", "content")},
    "knowledge_get": {"id": ("document_id",)},
    "knowledge_search": {"query": ("q",)},
}


def _wrong_spelling_refusal(tool: str, arguments: Mapping) -> str | None:
    complaints = []
    for canonical, wrongs in _WRONG_SPELLINGS.get(tool, {}).items():
        sent = [w for w in wrongs if w in arguments]
        if sent:
            listed = ", ".join(f"`{w}`" for w in sent)
            complaints.append(f"{listed} {'is' if len(sent) == 1 else 'are'} not a "
                              f"parameter; the parameter is `{canonical}`")
    return f"{tool}: " + ". ".join(complaints) + "." if complaints else None


async def _validate_failure_middleware(ctx, call_next):
    """Records request-side failures that die inside the framework before any handler
    runs, and refuses known wrong spellings. Notifications are never failed tool calls."""
    is_tool_call = ctx.request_id is not None and ctx.method == "tools/call"
    tool, arg_names, marker, token = "", [], None, None
    if is_tool_call:
        params = ctx.params if isinstance(ctx.params, Mapping) else {}
        tool = params.get("name", "")
        arguments = params.get("arguments")
        arg_names = sorted(arguments) if isinstance(arguments, Mapping) else []
        if isinstance(arguments, Mapping):
            refusal = _wrong_spelling_refusal(tool, arguments)
            if refusal is not None:
                _record_tool_failure(tool, "validate", refusal, args=arg_names)
                return {"content": [{"type": "text", "text": refusal}], "isError": True}
        marker = {"recorded": False}
        token = _CURRENT_TOOL_CALL.set(marker)
    try:
        try:
            result = await call_next(ctx)
        except Exception as exc:
            if is_tool_call:
                _record_tool_failure(tool, "validate", exc, args=arg_names)
            raise
    finally:
        if token is not None:
            _CURRENT_TOOL_CALL.reset(token)
    if is_tool_call and not marker["recorded"] and _is_error_result(result):
        _record_tool_failure(tool, "validate", _error_text(result), args=arg_names)
    return result


def _json(result) -> str:
    # Compact: whitespace is tokens with no reader.
    return json.dumps(result, separators=(",", ":"), default=str)


def _strip_titles(node):
    """Drop the `title` keyword pydantic generates for every property. A property that is
    itself named title is a key of `properties`, so it is kept."""
    if isinstance(node, dict):
        for key in [k for k, v in node.items() if k == "title" and isinstance(v, str)]:
            del node[key]
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for sub in value.values():
                    _strip_titles(sub)
            else:
                _strip_titles(value)
    elif isinstance(node, list):
        for item in node:
            _strip_titles(item)


INSTRUCTIONS = "Local knowledge base. Search before investigating; record findings unprompted."


def build_server():
    """The MCP server with every tool declared by an explicit signature: the generated
    input schema is how an agent learns what to pass."""
    from mcp.server import MCPServer

    server = MCPServer("akasha", version="0.0.1", instructions=INSTRUCTIONS,
                       middleware=[_validate_failure_middleware])

    @server.tool(description=DESCRIPTIONS["knowledge_search"])
    def knowledge_search(query: str, repo: str | None = None, feature: str | None = None,
                         source: str | None = None, kind: str | None = None,
                         limit: int = 5, include_archived: bool = False,
                         all_repos: bool = False, match_mode: str = "auto",
                         max_chars: int = MAX_HIT_CHARS, as_of: str | None = None) -> str:
        return _json(call_tool("knowledge_search", {
            "q": query, "repo": repo, "feature": feature, "source": source, "kind": kind,
            "limit": limit, "include_archived": include_archived, "all_repos": all_repos,
            "match_mode": match_mode, "max_chars": max_chars, "as_of": as_of}))

    @server.tool(description=DESCRIPTIONS["knowledge_get"])
    def knowledge_get(id: str, max_chars: int | None = None, offset: int | None = None,
                      section: int | None = None) -> str:
        return _json(call_tool("knowledge_get", {
            "id": id,
            "max_chars": max_chars,
            "offset": offset,
            "section": section}))

    @server.tool(description=DESCRIPTIONS["knowledge_write"])
    def knowledge_write(title: str, body: str, repo: str | None = None,
                        feature: str | None = None, kind: str = "reference",
                        supersedes: list[str] | None = None, new_kind: bool = False) -> str:
        return _json(call_tool("knowledge_write", {
            "title": title, "body": body, "repo": repo, "feature": feature, "kind": kind,
            "supersedes": supersedes, "new_kind": new_kind}))

    @server.tool(description=DESCRIPTIONS["knowledge_update"])
    def knowledge_update(id: str, body: str | None = None, match: str | None = None,
                         replacement: str | None = None, title: str | None = None,
                         kind: str | None = None, status: str | None = None,
                         expected_updated: str | None = None) -> str:
        return _json(call_tool("knowledge_update", {
            "id": id, "body": body, "match": match, "replacement": replacement,
            "title": title, "kind": kind, "status": status,
            "expected_updated": expected_updated}))

    @server.tool(description=DESCRIPTIONS["knowledge_append"])
    def knowledge_append(id: str, body: str, heading: str | None = None) -> str:
        # Exposed as `body`, the name every other content-taking tool uses; the core
        # function calls it `text`.
        return _json(call_tool("knowledge_append", {"id": id, "text": body,
                                                    "heading": heading}))

    @server.tool(description=DESCRIPTIONS["knowledge_archive"])
    def knowledge_archive(id: str) -> str:
        return _json(call_tool("knowledge_archive", {"id": id}))

    @server.tool(description=DESCRIPTIONS["knowledge_fsck"])
    def knowledge_fsck(limit: int = FSCK_LIMIT) -> str:
        return _json(call_tool("knowledge_fsck", {"limit": limit}))

    @server.tool(description=DESCRIPTIONS["knowledge_timeline"])
    def knowledge_timeline(feature: str | None = None, repo: str | None = None,
                           limit: int = TIMELINE_LIMIT) -> str:
        return _json(call_tool("knowledge_timeline", {
            "feature": feature, "repo": repo, "limit": limit}))

    @server.tool(description=DESCRIPTIONS["knowledge_related"])
    def knowledge_related(id: str, depth: int = 1) -> str:
        return _json(call_tool("knowledge_related", {"id": id, "depth": depth}))

    @server.tool(description=DESCRIPTIONS["feature_show"])
    def feature_show(feature: str) -> str:
        return _json(call_tool("feature_show", {"slug": feature}))

    @server.tool(description=DESCRIPTIONS["doctor"])
    def doctor(limit: int = MAX_FINDINGS) -> str:
        return _json(call_tool("doctor", {"limit": limit}))

    @server.tool(description=DESCRIPTIONS["knowledge_feed"])
    def knowledge_feed(path: str, name: str, settings: dict | None = None,
                       repo: str | None = None) -> str:
        return _json(call_tool("knowledge_feed", {
            "path": path, "name": name, "settings": settings, "repo": repo}))

    @server.tool(description=DESCRIPTIONS["knowledge_feed_get"])
    def knowledge_feed_get(name: str, locator: str) -> str:
        return _json(call_tool("knowledge_feed_get", {"name": name, "locator": locator}))

    @server.tool(description=DESCRIPTIONS["knowledge_feed_query"])
    def knowledge_feed_query(name: str, where: list[str] | None = None,
                             fields: list[str] | None = None,
                             limit: int = FEED_QUERY_LIMIT) -> str:
        return _json(call_tool("knowledge_feed_query", {
            "name": name, "where": where, "fields": fields, "limit": limit}))

    # Reaches into the framework's private tool registry; losing it only makes schemas
    # larger, so it degrades instead of stopping the server.
    try:
        tools = server._tool_manager.list_tools()
    except AttributeError:
        print("akasha: warning: could not strip schema titles; the framework's internals "
              "changed, so tool schemas are larger than intended", file=sys.stderr)
    else:
        for tool in tools:
            _strip_titles(tool.parameters)
    return server


def _warm_embedder() -> threading.Thread | None:
    """Load the embedding model in the background so the first hybrid search does not pay
    for it. The checks run in the thread too: the server's first response never waits."""
    def load() -> None:
        try:
            conn, cfg = _ctx()
            if vectors.available(conn):
                vectors._encoder()
        except Exception:                                      # noqa: BLE001
            pass                    # search degrades visibly through doctor, not here

    try:
        cfg = load_config()
    except Exception:                                          # noqa: BLE001
        return None
    if not vectors.enabled(cfg):
        return None
    thread = threading.Thread(target=load, name="akasha-warm", daemon=True)
    thread.start()
    return thread


def serve() -> None:
    """Run the stdio MCP server."""
    transport = "stdio"
    remember_searches(transport)
    server = build_server()
    _warm_embedder()
    server.run(transport)
