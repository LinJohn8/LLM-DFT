from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from .config import ATTRIBUTE_MAPPING, NEGATIVE_COLUMNS
from .data_processing import AGE_TO_RESOURCE, preprocess_data

FEATURES = sorted({column for columns in ATTRIBUTE_MAPPING.values() for column in columns})
SCHEMA = dict(identifiers=['subject_id'], categories=['AGE', 'GENDER', 'prior_group'], features=FEATURES,
              scores=['prior_certainty_score', 'WORK_LIFE_BALANCE_SCORE'], metadata=['Timestamp'])


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')


def canonical(value):
    return json.dumps(value, sort_keys=True, default=json_default, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def random_stream(seed, stream, *keys):
    return np.random.default_rng(int(digest([seed, stream, *keys])[:32], 16))


def research_subject_ids(frame, duplicate_row_ids="reject"):
    if "subject_id" in frame:
        return frame["subject_id"].astype("string"), 0
    columns = sorted(frame.columns)
    records = frame[columns].astype("string").fillna("").itertuples(index=False, name=None)
    ids = pd.Series(["row-" + digest([columns, row])[:24] for row in records], index=frame.index, dtype="string")
    duplicate = ids.duplicated(keep=False)
    if duplicate_row_ids == "source_order" and duplicate.any():
        sequence = ids.groupby(ids, sort=False).cumcount().add(1).astype("string")
        ids.loc[duplicate] = ids.loc[duplicate] + "-" + sequence.loc[duplicate]
    return ids, int(duplicate.sum())


def preprocess_for_research(raw, mode, *, source_hash=None, reference=None, duplicate_row_ids="reject"):
    if mode == 'legacy':
        result = preprocess_data(raw)
        ids = result['subject_id']
        if ids.isna().any() or (ids % 1 != 0).any() or ids.duplicated().any():
            raise ValueError('Legacy mode requires unique integral subject IDs')
        return result, {'version': 'legacy', 'source_hash': source_hash}
    if mode != 'corrected':
        raise ValueError(f'Unknown data protocol: {mode}')
    result = raw.copy()
    result.columns = result.columns.str.strip()
    if result.columns.duplicated().any():
        raise ValueError('Duplicate input columns')
    ids, duplicate_rows = research_subject_ids(result, duplicate_row_ids)
    if ids.isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
        raise ValueError('Nonempty, unique subject IDs are required. Duplicate records require explicit IDs.')
    result['subject_id'] = ids
    if 'prior_certainty_score' in result:
        raw_score = result['prior_certainty_score']
        score = pd.to_numeric(raw_score, errors='coerce')
        if (raw_score.notna() & (~np.isfinite(score) | ~score.between(0, 1))).any():
            raise ValueError('prior_certainty_score must be finite and in [0, 1]')
        result['prior_certainty_score'] = score
    if 'AGE_RESOURCE' not in result and 'AGE' in result:
        result['AGE_RESOURCE'] = result['AGE'].astype('string').str.strip().str.lower().map(AGE_TO_RESOURCE)
    stats, quality = {}, {}
    for col in FEATURES:
        original = result[col] if col in result else pd.Series(np.nan, index=result.index)
        values = pd.to_numeric(original, errors='coerce').replace([np.inf, -np.inf], np.nan)
        finite = values.dropna()
        if reference is not None:
            scale = reference[col]
        elif finite.empty:
            scale = dict(min=.5, max=.5, median=.5)
        else:
            scale = dict(min=float(finite.min()), max=float(finite.max()), median=float(finite.median()))
        lo, hi, median = (scale[key] for key in ('min', 'max', 'median'))
        if not np.isfinite([lo, hi, median]).all() or not lo <= median <= hi:
            raise ValueError(f'Invalid normalization scale for {col}')
        stats[col] = scale
        quality[col] = dict(missing=int(original.isna().sum()), invalid=int((original.notna() & values.isna()).sum()),
                            clipped=int(((values < lo) | (values > hi)).sum()))
        result[col] = np.clip((values.fillna(median) - lo) / (hi - lo), 0, 1) if hi > lo else .5
        if col in NEGATIVE_COLUMNS:
            result[col] = 1 - result[col]
    return result, dict(version='corrected_v1', schema=SCHEMA, source_hash=source_hash, normalization=stats,
                        quality=quality, duplicate_row_ids=duplicate_row_ids, duplicate_rows=duplicate_rows,
                        scope='reference' if reference is not None else 'full_input')


def sample_batches(frame, *, mode='fixed', size=None, batches=1, seed=42, strata='prior_group'):
    size = len(frame) if size is None else size
    if not 1 <= size <= len(frame) or type(batches) is not int or batches < 1:
        raise ValueError('Sample size or batch count outside its valid range')
    if mode == 'stratified' and (strata not in frame or frame[strata].isna().any()):
        raise ValueError(f'Stratified sampling requires complete {strata}')
    if mode == 'fixed' and batches != 1:
        raise ValueError('Fixed sampling supports one batch')
    samples = []
    for batch in range(batches):
        rng = random_stream(seed, 'sampling', batch)
        if mode == 'fixed':
            sample = frame.iloc[:size]
        elif mode == 'random':
            sample = frame.iloc[rng.choice(len(frame), size, replace=False)]
        elif mode == 'stratified':
            groups = [group for _, group in frame.groupby(strata, sort=True)]
            expected = np.array([len(group) / len(frame) * size for group in groups])
            counts = np.floor(expected).astype(int)
            order = np.argsort(-(expected - counts), kind='stable')
            counts[order[:size - counts.sum()]] += 1
            sample = pd.concat([group.iloc[rng.choice(len(group), n, replace=False)]
                                for group, n in zip(groups, counts)])
        else:
            raise ValueError(f'Unknown sampling mode: {mode}')
        samples.append(sample)
    ids = [set(sample['subject_id']) for sample in samples]
    counts = Counter(subject for batch in ids for subject in batch)
    return samples, dict(unique_subjects=len(counts), appearances=sum(counts.values()),
                         repeated_subjects=sum(count > 1 for count in counts.values()),
                         overlap=[[len(left & right) for right in ids] for left in ids])
