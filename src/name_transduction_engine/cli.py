import argparse
import sys

from name_transduction_engine.datasets.dataset_provider import (
    WikidataBuildOptions,
    build_wikidata_compact,
    download_wikidata_raw,
    ensure_datasets,
    fetch_wikidata_dataset,
    publish_wikidata_dataset,
    refresh_wikidata_classes,
    WikidataPublishAttention,
    WikidataPublishError,
    WikidataPublishOptions,
)
from name_transduction_engine.datasets.wikidata.classes import (
    DEFAULT_SPARQL_ENDPOINT,
    ClassFileError,
)
from name_transduction_engine.datasets.wikidata.dump_source import DEFAULT_MIRROR
from name_transduction_engine.datasets.wikidata.build import BuildError
from name_transduction_engine.datasets.wikidata.download import FetchError
from name_transduction_engine.language_packs.language_pack_provider import (
    ensure_builtin_packs,
)
from name_transduction_engine.models.model_provider import ensure_models
from name_transduction_engine.datasets.maintenance import (
    collect_data_status,
    format_data_status,
    clean_data,
    format_clean_report,
)

from name_transduction_engine.datasets.availability import (
    DataBusy,
    clear_stale_notice,
    data_lock,
)
from name_transduction_engine.datasets.update import DEFAULT_MAX_AGE_DAYS, run_update
from name_transduction_engine.transduction.lookup.lookup_name import LookupName

from name_transduction_engine.transduction.service import (
    get_romanization_result,
    get_lookup_result,
    get_language_list_result,
    get_language_search_result,
    get_language_result,
    DataMissing,
    InvalidInput,
    UnknownLanguageError,
    LookupOutcome,
    RomanizeOutcome,
    LanguageResult,
    RelatedLanguage,
    DEFAULT_RADIUS_KM,
    PLACE_KINDS,
)

# --------------------------------------------------------------------------- #
# Command handlers
#
# Exit codes:
#   0  -> success or no result
#   1  -> error
#   2  -> reserved by argparse for usage errors
#   3  -> data being rebuilt by `nte update` (DataUnavailable, handled in main)
# --------------------------------------------------------------------------- #


def cmd_init(args: argparse.Namespace) -> int:
    try:
        with data_lock():
            clear_stale_notice()
            ensure_datasets(args.force)
            # Models are learned from the datasets, so they come after them
            ensure_models(args.force)
            ensure_builtin_packs()
    except DataBusy as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    try:
        return run_update(max_age_days=args.max_age, check=args.check)
    except DataBusy as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_data_fetch(args: argparse.Namespace) -> int:
    if args.source == "wikidata":
        try:
            fetch_wikidata_dataset(
                args.tag, all_groups=args.all_groups, force=args.force
            )
        except FetchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print("Run `nte init` to load it into names.sqlite.")
    elif args.source == "wikidata-raw":
        download_wikidata_raw(args.force, mirror=args.mirror, url=args.url)
    return 0


def cmd_data_build(args: argparse.Namespace) -> int:
    if args.target == "wikidata-compact":
        options = WikidataBuildOptions(
            source=args.source,
            mirror=args.mirror,
            restart=args.restart,
            stop_after_gb=args.stop_after_gb,
            partial=args.partial,
            refinalize=args.refinalize,
            refresh_classes=not args.keep_classes,
            checkpoint_minutes=args.checkpoint_minutes,
        )
        try:
            return build_wikidata_compact(options)
        except (ClassFileError, BuildError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.target == "wikidata-classes":
        try:
            refresh_wikidata_classes(endpoint=args.endpoint, forecast=args.forecast)
        except ClassFileError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    elif args.target == "models":
        ensure_models(args.force)
    return 0


def cmd_data_publish(args: argparse.Namespace) -> int:
    """Exit codes: 0 published or nothing to do, 1 failed (try again later),
    2 needs attention (token, conflicting release, local data)"""
    options = WikidataPublishOptions(
        keep=args.keep, replace=args.replace, dry_run=args.dry_run
    )
    try:
        publish_wikidata_dataset(options)
    except WikidataPublishAttention as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except WikidataPublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_data_status(args: argparse.Namespace) -> int:
    print(format_data_status(collect_data_status()))
    return 0


def cmd_data_clean(args: argparse.Namespace) -> int:
    report = clean_data(include_raw=args.raw, preview=args.preview)
    print(format_clean_report(report))
    return 0


def cmd_lookup(args: argparse.Namespace) -> int:
    try:
        result = get_lookup_result(
            args.to,
            args.name,
            entity_id=args.entity_id,
            country=args.country,
            near=args.near,
            radius_km=args.radius,
            kinds=args.kind,
        )
    except (InvalidInput, UnknownLanguageError) as exc:
        # An unknown language's message already carries did-you-mean suggestions
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except DataMissing as exc:
        print(f"error: {exc}; run `nte init`", file=sys.stderr)
        return 1

    places = result.places
    query = f"name={args.name!r}" if args.name is not None else f"id={args.entity_id}"
    filters = ""
    if result.country:
        filters += f" country={result.country}"
    if result.near is not None:
        lat, lon = result.near
        filters += f" near=({lat:.5f}, {lon:.5f}) radius={result.radius_km:g}km"
    if result.kinds is not None:
        filters += f" kind={','.join(result.kinds)}"
    print(
        f"[lookup] {query} "
        f"to={result.language.tag}"
        f"{filters} "
        f"places={len(places)}"
    )

    for note in result.language.notes:
        print(f"[note] {note}")

    if result.outcome is LookupOutcome.NO_MATCH:
        print("[result] no match")
        return 0

    for place in places:
        if place.outcome is LookupOutcome.NO_TARGET_NAME and not args.all:
            continue

        entities = place.entities
        countries = ", ".join(f"{c.name} ({c.code})" for c in place.countries)

        if not countries:
            countries = "unknown, unverified" if result.country else "unknown"

        preferred = ""
        if place.preferred_name is not None:
            preferred = f" preferred={_format_name(place.preferred_name)}"
        distance = ""
        if place.distance_km is not None:
            distance = f" distance={place.distance_km:.1f}km"
        print(
            f"[place] id={place.place_id} countries={countries} "
            f"kind={place.kind} sitelinks={place.sitelinks} "
            f"population={place.population}{distance}{preferred}"
        )

        for entity in entities:
            if entity.outcome is LookupOutcome.NO_TARGET_NAME and not args.all:
                continue

            location = ""
            if entity.latitude is not None and entity.longitude is not None:
                location = f"coords=({entity.latitude:.5f}, {entity.longitude:.5f})"

            print(
                f"\t[entity] source={entity.source} "
                f"id={entity.entity_id} "
                f"type={entity.entity_type} "
                f"{location}"
            )

            if entity.outcome is LookupOutcome.NO_TARGET_NAME:
                print(f"\t\t[name] no name for language={result.language.tag}")
                continue

            for name in entity.names:
                print(f"\t\t[name] {_format_name(name)} lang={name.language_code}")

    return 0


def _point(text: str) -> tuple[float, float]:
    """--near LAT,LON; the range is checked by the service"""
    try:
        lat, lon = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected LAT,LON in degrees, e.g. 48.14,11.58"
        ) from None
    return lat, lon


def _kinds(text: str) -> list[str]:
    """--kind settlement,admin (also repeatable)"""
    return [k for k in text.split(",") if k.strip()]


def _format_name(name: LookupName) -> str:
    """Native form first; the romanization only when it adds something (not for
    names already in Latin), flagged when its confidence is low"""
    romanization = name.romanization
    if romanization is None or romanization.transform == "identity":
        return name.name

    text = f"{name.name} ({romanization.text})"
    if romanization.confidence == "low":
        text += " [low-confidence romanization]"
    return text


# Language information


_MATCHED_VIA = {
    "iso639_1": "ISO 639-1 code",
    "iso639_2": "ISO 639-2 code",
    "iso639_3": "ISO 639-3 code",
    "retired": "retired code",
    "name": "language name",
}


def cmd_lang(args: argparse.Namespace) -> int:
    try:
        if args.list:
            lang_list = get_language_list_result()
            if not lang_list.sources:
                print("error: no dataset built; run `nte init`", file=sys.stderr)
                return 1
            print(f"[languages] {len(lang_list.languages)} languages have names")
            width = max((len(lang.code) for lang in lang_list.languages), default=4)
            for lang in lang_list.languages:
                counts = _format_counts(lang.counts, lang_list.sources)
                print(f"  {lang.code:<{width}}  {counts}  {lang.name or '?'}")
            return 0
        if args.search is not None:
            matches = get_language_search_result(args.search).matches
            if not matches:
                print(f"[search] no language code or name contains {args.search!r}")
                return 0

            print(f"[search] {args.search!r}: {len(matches)} match(es)")
            width = max(len(m.code) for m in matches)
            for m in matches:
                via = f"  (as {m.matched!r})" if m.matched else ""
                print(f"  {m.code:<{width}}  {m.name}{via}  [{m.names:,} names]")
            return 0

        if args.query is None:
            print(
                "error: give a language to resolve, or use --search / --list",
                file=sys.stderr,
            )
            return 2
        _print_language(get_language_result(args.query))
        return 0
    except UnknownLanguageError as exc:
        # The message already carries did-you-mean suggestions
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except DataMissing as exc:
        print(f"error: {exc}; run `nte init`", file=sys.stderr)
        return 1


def cmd_romanize(args: argparse.Namespace) -> int:
    try:
        result = get_romanization_result(args.lang, args.text)
    except UnknownLanguageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except DataMissing as exc:
        print(
            f"error: {exc}; run `nte init`",
            file=sys.stderr,
        )
        return 1

    print(f"[romanize] {args.text!r} from {str(result.language.tag)}.")

    for note in result.language.notes:
        print(f"[note] {note}")

    if result.outcome is RomanizeOutcome.UNTRANSDUCIBLE:
        print("[result] untransducible: nothing to romanize")
        return 0

    for warning in result.romanization.warnings:
        print(f"[warning] {warning}")

    print(
        f"[result] {result.romanization.text} confidence={result.romanization.confidence}"
    )

    return 0


def _print_language(result: LanguageResult) -> None:
    language, rec = result.language, result.record
    tag = language.tag
    print(f"[language] {language.input!r} -> {tag}  {rec.name}")
    print(
        f"  matched   : {_MATCHED_VIA.get(language.matched_via, language.matched_via)}"
    )
    for note in language.notes:
        print(f"  note      : {note}")

    codes = [
        f"639-1 {rec.iso639_1}" if rec.iso639_1 else None,
        f"639-2/B {rec.iso639_2b}" if rec.iso639_2b else None,
        f"639-2/T {rec.iso639_2t}" if rec.iso639_2t else None,
        f"639-3 {rec.iso639_3}",
    ]
    print(f"  codes     : {' · '.join(c for c in codes if c)}")
    if rec.aliases:
        # "; " because a single alias can contain commas ("Greek, Modern (1453-)")
        print(f"  also named: {'; '.join(rec.aliases)}")
    print(f"  scope     : {rec.scope}")
    if tag.script or tag.region or tag.variant:
        parts = [
            f"script {tag.script}" if tag.script else None,
            f"region {tag.region}" if tag.region else None,
            f"variant {tag.variant}" if tag.variant else None,
        ]
        print(
            f"  narrowed  : {', '.join(p for p in parts if p)} "
            "(only names carrying these subtags are returned)"
        )

    # Coverage: what `nte lookup --to <query>` can actually return
    if not result.sources:
        print("  names     : unknown (no dataset built; run `nte init`)")
    else:
        print(f"  names     : {_format_counts(result.counts, result.sources)}")
        if result.tags:
            shown = ", ".join(
                f"{t.raw.source}:{t.raw.raw_tag!r} ({t.raw.rows:,})"
                + (f" = {t.raw.tag}" if str(t.raw.tag) != tag.lang else "")
                + ("" if t.counted else " [excluded]")
                for t in result.tags[:8]
            )
            more = f" … +{len(result.tags) - 8} more" if len(result.tags) > 8 else ""
            print(f"  from tags : {shown}{more}")

    # Macrolanguage relations, with coverage so the user can see where names are
    if result.macrolanguage:
        print(
            f"  part of   : {_describe(result.macrolanguage)} "
            f"[{result.macrolanguage.names:,} names]"
        )
    if result.members:
        with_data = [m for m in result.members if m.names]
        listed = ", ".join(f"{m.code} [{m.names:,}]" for m in with_data[:10])
        print(
            f"  members   : {len(result.members)} languages, "
            f"{len(with_data)} with names"
            + (f": {listed}" if listed else "")
            + (" …" if len(with_data) > 10 else "")
        )

    # The hint: nothing here, but a related language has names
    if result.sources and not result.total:
        best = result.suggestion
        if best:
            print(
                f"[hint] no names are tagged {tag}; try `--to {best.code}` "
                f"({best.name}, {best.names:,} names)"
            )
        else:
            print(f"[hint] no names are tagged {tag} in either dataset")


def _describe(language: RelatedLanguage) -> str:
    return f"{language.code} ({language.name})" if language.name else language.code


def _format_counts(counts: dict[str, int], sources: tuple[str, ...]) -> str:
    return " · ".join(f"{source} {counts.get(source, 0):,}" for source in sources)


def cmd_explain(args: argparse.Namespace) -> int:
    # TODO: print the pipeline trace: normalize -> lookup hit/miss -> ...
    print(f"[explain] name={args.name!r} to={args.to}")
    return 0


# Parser construction
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nte",
        description="Name Transduction Engine — convert and generate "
        "culturally plausible names.",
    )
    # Global options apply to every subcommand.
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase log verbosity (repeatable: -v, -vv)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress non-error output",
    )

    # Ensure that bare 'nte' with no verb errors out
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    # Initialization
    p_init = sub.add_parser(
        "init",
        help="fetch lookup data, build names.sqlite and the models learned from it",
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="rebuild even if a valid DB and models already exist",
    )
    p_init.set_defaults(func=cmd_init)

    p_update = sub.add_parser(
        "update",
        help="refresh the data sources and rebuild what changed",
        description=(
            "Download the language-code lists and GeoNames again when the "
            "local copy is older than --max-age days (GeoNames exports a new "
            "dump daily), fetch the newest published Wikidata dataset, then "
            "rebuild whatever in names.sqlite and the models changed. While "
            "it rebuilds, NTE reports itself unavailable. Does nothing when "
            "nothing changed, so it can run on a schedule."
        ),
    )
    p_update.add_argument(
        "--max-age",
        type=int,
        default=DEFAULT_MAX_AGE_DAYS,
        metavar="DAYS",
        help=f"refresh GeoNames and the language codes when older than this "
        f"(default {DEFAULT_MAX_AGE_DAYS})",
    )
    p_update.add_argument(
        "--check",
        action="store_true",
        help="only report what would be downloaded and rebuilt",
    )
    p_update.set_defaults(func=cmd_update)

    # data <subcommand>
    p_data = sub.add_parser("data", help="manage raw and built datasets")
    data_sub = p_data.add_subparsers(
        dest="data_command",
        required=True,
        metavar="<subcommand>",
    )

    p_fetch = data_sub.add_parser(
        "fetch",
        help="download a published dataset or a raw dump",
        description=(
            "wikidata: the newest published compact Wikidata dataset (GitHub "
            "release wikidata-YYYYMMDD); `nte init` then loads it. "
            "wikidata-raw: a dated Wikidata JSON dump (~100 GB), only needed "
            "to build from a local file."
        ),
    )
    # Ensure the parser rejects anything that isn't a known source
    p_fetch.add_argument("source", choices=["wikidata", "wikidata-raw"])
    p_fetch.add_argument(
        "--force", action="store_true", help="download again even if present"
    )
    wf = p_fetch.add_argument_group("wikidata")
    wf.add_argument(
        "--tag", help="a specific release, e.g. wikidata-20260928 (default: newest)"
    )
    wf.add_argument(
        "--all-groups",
        action="store_true",
        help="also download the groups not loaded into names.sqlite yet "
        "(people, dynasties, name items, ...)",
    )
    wr = p_fetch.add_argument_group("wikidata-raw")
    wr.add_argument(
        "--mirror",
        default=DEFAULT_MIRROR,
        help=f"dump mirror to take the newest dated dump from (default {DEFAULT_MIRROR})",
    )
    wr.add_argument("--url", help="download this dated dump URL instead")
    p_fetch.set_defaults(func=cmd_data_fetch)

    p_build = data_sub.add_parser(
        "build",
        help="build the compact Wikidata dataset (streamed from the dump), "
        "its class file, or the models learned from the datasets",
        description=(
            "wikidata-compact: stream the newest dated Wikidata dump and extract "
            "places, historical places and name data into data/build/wikidata/"
            "compact, the copy to publish as a release (`nte init` never loads "
            "it). Resumable: interrupt it any time (Ctrl-C) and run the same "
            "command again. "
            "wikidata-classes: regenerate the class file the build classifies "
            "entities with (SPARQL, a few minutes). "
            "models: the models learned from the datasets."
        ),
    )
    p_build.add_argument(
        "target", choices=["wikidata-compact", "wikidata-classes", "models"]
    )
    p_build.add_argument(
        "--force",
        action="store_true",
        help="models: rebuild even if they are up to date",
    )
    wd = p_build.add_argument_group("wikidata-compact")
    wd.add_argument(
        "--source",
        help="a dated dump URL or a local .json.bz2 file "
        "(default: the newest dated dump on the mirror)",
    )
    wd.add_argument(
        "--mirror",
        default=DEFAULT_MIRROR,
        help=f"dump mirror (default {DEFAULT_MIRROR})",
    )
    wd.add_argument(
        "--restart", action="store_true", help="discard progress and start over"
    )
    wd.add_argument(
        "--stop-after-gb",
        type=float,
        metavar="N",
        help="stop (resumably) after reading N GB of the compressed dump",
    )
    wd.add_argument(
        "--partial",
        action="store_true",
        help="with --stop-after-gb: also write a compact dataset from what was "
        "read so far, to inspect or load it",
    )
    wd.add_argument(
        "--refinalize",
        action="store_true",
        help="rewrite the compact dataset from the build shards with the "
        "current final gates, without reading the dump",
    )
    wd.add_argument(
        "--keep-classes",
        action="store_true",
        help="use the class file as it is instead of regenerating it when a "
        "new run starts",
    )
    wd.add_argument(
        "--checkpoint-minutes",
        type=float,
        default=10.0,
        metavar="M",
        help="save progress every M minutes (default 10)",
    )
    wc = p_build.add_argument_group("wikidata-classes")
    wc.add_argument(
        "--endpoint",
        default=DEFAULT_SPARQL_ENDPOINT,
        help=f"SPARQL endpoint (default {DEFAULT_SPARQL_ENDPOINT})",
    )
    wc.add_argument(
        "--forecast",
        action="store_true",
        help="also print rough item counts per kind",
    )
    p_build.set_defaults(func=cmd_data_build)

    p_publish = data_sub.add_parser(
        "publish",
        help="publish the built Wikidata dataset as a GitHub release",
        description=(
            "wikidata: upload data/build/wikidata/compact as the release "
            "wikidata-YYYYMMDD (a draft until every file is uploaded and "
            "checked), then delete releases older than the newest --keep. "
            "Interrupted uploads continue on the next run; a dataset already "
            "published is not uploaded again. Needs a token with write access "
            "to the repository's contents in GITHUB_TOKEN (or the systemd "
            "credential nte-github-token). Exit code 2: needs attention, 1: try "
            "again later."
        ),
    )
    p_publish.add_argument("target", choices=["wikidata"])
    p_publish.add_argument(
        "--keep",
        type=int,
        default=2,
        metavar="N",
        help="published Wikidata releases to keep (default 2)",
    )
    p_publish.add_argument(
        "--replace",
        action="store_true",
        help="replace a release of the same dump published with another "
        "dataset (e.g. after --refinalize)",
    )
    p_publish.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be uploaded and deleted without changing anything",
    )
    p_publish.set_defaults(func=cmd_data_publish)

    p_status = data_sub.add_parser("status", help="show dataset state")
    p_status.set_defaults(func=cmd_data_status)

    p_clean = data_sub.add_parser("clean", help="remove temp/partial files")
    p_clean.add_argument(
        "--raw", action="store_true", help="also delete downloaded raw dumps"
    )
    p_clean.add_argument(
        "--preview",
        action="store_true",
        help="show what would be removed without deleting",
    )
    p_clean.set_defaults(func=cmd_data_clean)

    # Transduction
    # Lookup
    p_lookup = sub.add_parser("lookup", help="look up a name from available sources")
    p_lookup.add_argument(
        "name",
        nargs="?",
        help="the name to convert (use -- before names that start with a dash); "
        "omit with --entity-id",
    )
    p_lookup.add_argument(
        "--to",
        required=True,
        metavar="LANG",
        help="target language: ISO 639-1/2/3 code or exact English name, "
        "optionally with subtags, e.g. 'os', 'oss', 'ossetian', 'zh-Hant'",
    )
    p_lookup.add_argument(
        "--all",
        action="store_true",
        help="also show matched entities that have no name in the target language",
    )
    p_lookup.add_argument(
        "--entity-id",
        metavar="ID",
        help="look up one entity instead of a name: a Wikidata QID or a GeoNames ID",
    )
    p_lookup.add_argument(
        "--country",
        metavar="CODE",
        help="keep entities in this country (ISO 3166-1 alpha-2, e.g. 'DE'), "
        "then those whose country is unknown",
    )
    p_lookup.add_argument(
        "--near",
        metavar="LAT,LON",
        type=_point,
        help="keep places within --radius of this point, in their ranked order; "
        "write a negative latitude as --near=-33.9,18.4",
    )
    p_lookup.add_argument(
        "--radius",
        metavar="KM",
        type=float,
        help=f"radius for --near in km (default {DEFAULT_RADIUS_KM:g})",
    )
    p_lookup.add_argument(
        "--kind",
        metavar="KIND",
        type=_kinds,
        action="extend",
        help=f"keep places of these kinds ({', '.join(sorted(PLACE_KINDS))}); "
        "comma-separated or repeated",
    )
    p_lookup.set_defaults(func=cmd_lookup)

    # Language information
    p_lang = sub.add_parser(
        "lang",
        aliases=["language"],
        help="show what a language code or name resolves to, and how many names it has",
        description="Resolve a language and show its "
        "codes, names, macrolanguage relations and name counts per dataset.",
    )
    p_lang.add_argument(
        "query",
        nargs="?",
        metavar="LANG",
        help="code or exact English name, e.g. 'os', 'oss', 'ossetian', 'zh-Hant'",
    )
    p_lang_mode = p_lang.add_mutually_exclusive_group()
    p_lang_mode.add_argument(
        "--search",
        metavar="TEXT",
        help="list languages whose code or name contains TEXT",
    )
    p_lang_mode.add_argument(
        "--list",
        action="store_true",
        help="list the languages that have names in the database, most names first",
    )
    p_lang.set_defaults(func=cmd_lang)

    # Romanization
    p_romanization = sub.add_parser(
        "romanize",
        help="romanize a name from a given language",
        description="Romanize TEXT using the conventions of its language. "
        "Prints the romanization and its confidence (high, normal or low); low means part of the reading was guessed.",
    )
    p_romanization.add_argument(
        "--lang",
        metavar="LANG",
        help="code or exact English name, e.g. 'uk', 'persian', 'ko-KP', 'zh-Hant'",
        required=True,
    )
    p_romanization.add_argument(
        "text",
        metavar="TEXT",
        help="the name to romanize (use -- before text that starts with a dash)",
    )

    p_romanization.set_defaults(func=cmd_romanize)

    # Explain
    p_ex = sub.add_parser("explain", help="show the transduction pipeline trace")
    p_ex.add_argument("name")
    p_ex.add_argument("--to", required=True, metavar="LANG")
    p_ex.set_defaults(func=cmd_explain)

    return parser
