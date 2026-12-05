# Name Transduction Engine (NTE)

NTE finds what a place is called in another language. Give it a name in any
language and a target language, and it returns the matching places with
their attested names in that language, in native script and romanized, with
each place's country.

The names come from GeoNames and Wikidata.

## Setup

NTE needs Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run nte init
```

`nte init` downloads the language codes, GeoNames, the country names and
NTE's Wikidata dataset, builds `data/names.sqlite` (about 7 GB) and trains romanization models.

## Usage

```bash
uv run nte lookup Istanbul --to es             # Istanbul in Spanish
uv run nte lookup Moscow --to ja --country US  # only the Moscows in the US
uv run nte lookup --entity-id Q406 --to os     # one place by Wikidata or GeoNames ID
uv run nte romanize 평양 --lang ko-KP           # P’yŏngyang
uv run nte lang polish                         # a language's codes and coverage
uv run nte update                              # refresh the data
uv run nte data status
```

Languages can be given as ISO 639 codes, English names or BCP 47 tags
(`os`, `oss`, `ossetian`, `zh-Hant`).

## Data sources

NTE builds on the following data.

- **[GeoNames](https://www.geonames.org/)**: place names, alternate names,
  coordinates, country codes and the language list `iso-languagecodes.txt`.
  Licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `nte init`
  downloads the data from GeoNames. NTE changes it when loading: names are
  normalized for matching, language tags are split into language, script,
  region and variant, and pseudo-codes are dropped. NTE's romanization models are trained on GeoNames names. GeoNames provides its
  data as is, without warranty of accuracy, timeliness or completeness.
- **[Wikidata](https://www.wikidata.org/)**: place names in many languages,
  historical names, coordinates and country links. Wikidata content is
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). NTE
  publishes a compact extract as releases of this repository
  (`wikidata-YYYYMMDD`), also under CC0 1.0.
- **[IANA Language Subtag Registry](https://www.iana.org/assignments/language-subtag-registry)**:
  language, script and region codes.
- **[Unicode CLDR](https://cldr.unicode.org/)**: English country names,
  from release 49.0.0 of
  [cldr-json](https://github.com/unicode-org/cldr-json). Licensed under the
  Unicode License V3; its notice is reproduced below.

<details>
<summary>Unicode License V3 (CLDR)</summary>

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 2015-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.

SPDX-License-Identifier: Unicode-3.0
```

</details>

The Python packages NTE depends on are installed by uv under their own licences; NTE does
not bundle them.

## Licence

NTE's code is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md): you may use, change and
share it for any noncommercial purpose, such as personal and hobby
projects, modding, research and education. Commercial use needs permission;
ask through GitHub.