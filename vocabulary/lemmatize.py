from collections import Counter
from pathlib import Path
import gc
import re
import sys
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import spacy
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LDS_ROOT = PROJECT_ROOT
TRANSCRIPT_DIR = PROJECT_ROOT / "data" / "transcripts"
DEREWO_PATH = PROJECT_ROOT / "data" / "derewo-v-ww-bll-320000g-2012-12-31-1.0" / "derewo-v-ww-bll-320000g-2012-12-31-1.0.txt"
OUTPUT_PATH = PROJECT_ROOT / "data" / "lemmatized_transcripts.parquet"
BATCH_SIZE = 32
N_PROCESS = 8
FLUSH_EVERY = 25

# this might not be needed depending on local env; this might need manual adjustment based on python installation and OS
sys.path.insert(0, str(LDS_ROOT / ".venv" / "Lib" / "site-packages"))
from HanTa import HanoverTagger as ht


def expand_headword(headword):
    variants = set()
    for part in re.split(r",(?![^(]*\))", headword.lower()):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"([^(]*)\(([^)]*)\)", part)
        if match:
            base, suffixes = match.group(1).strip(), match.group(2)
            if base:
                variants.add(base)
            for suffix in suffixes.split(","):
                suffix = suffix.strip()
                if suffix:
                    variants.add(base + suffix)
        else:
            variants.add(part)
    return variants


def load_derewo_rank_map(path):
    rank_map = {}
    rank = 0
    for line in path.read_text(encoding="latin1").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rank += 1
        for variant in expand_headword(line.split()[0]):
            rank_map.setdefault(variant, rank)
    return rank_map


def main():
    transcript_paths = sorted(path for path in TRANSCRIPT_DIR.rglob("*.txt"))
    lemma_rank = load_derewo_rank_map(DEREWO_PATH)
    nlp = spacy.load("de_core_news_sm", disable=["parser", "ner"])
    tagger = ht.HanoverTagger(str(LDS_ROOT / ".venv" / "Lib" / "site-packages" / "HanTa" / "morphmodel_ger.pgz"))

    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    schema = pa.schema(
        [
            ("podcast", pa.string()),
            ("episode", pa.string()),
            ("lemma", pa.string()),
            ("count", pa.int64()),
        ]
    )

    writer = None
    buffer = []
    start_time = time.perf_counter()

    for index, (path, doc) in enumerate(
        tqdm(
            zip(
                transcript_paths,
                nlp.pipe(
                    (path.read_text(encoding="utf-8") for path in transcript_paths),
                    batch_size=BATCH_SIZE,
                    n_process=N_PROCESS,
                ),
            ),
            total=len(transcript_paths),
            desc="Lemmatizing",
            unit="episode",
        ),
        start=1,
    ):
        counter = Counter()
        for token in doc:
            if token.is_space or token.is_punct or token.like_num:
                continue

            lemma = (token.lemma_ or token.text).strip().lower()
            if not re.search(r"[^\W\d_]", lemma, re.UNICODE):
                continue

            if lemma not in lemma_rank:
                analysis = tagger.analyze(token.text.lower())
                if analysis:
                    lemma = analysis[0].lower()

            if lemma not in lemma_rank:
                for suffix in ("r", "er"):
                    if lemma.endswith(suffix):
                        candidate = lemma[: -len(suffix)]
                        if len(candidate) >= 3 and candidate in lemma_rank:
                            lemma = candidate
                            break

            counter[lemma] += 1

        for lemma, count in counter.items():
            buffer.append(
                {
                    "podcast": path.parent.name,
                    "episode": path.stem,
                    "lemma": lemma,
                    "count": int(count),
                }
            )

        if index % FLUSH_EVERY == 0:
            table = pa.Table.from_pandas(pd.DataFrame(buffer), schema=schema, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(OUTPUT_PATH, schema=schema, compression="zstd")
            writer.write_table(table)
            buffer.clear()
            gc.collect()

    if buffer:
        table = pa.Table.from_pandas(pd.DataFrame(buffer), schema=schema, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_PATH, schema=schema, compression="zstd")
        writer.write_table(table)

    if writer is not None:
        writer.close()

    print(f"Finished {len(transcript_paths):,} transcripts in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
