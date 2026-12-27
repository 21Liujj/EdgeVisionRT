"""Score frozen RoboReward predictions on the original 1..5 scale.

Reference JSONL: {"sample_id":"a","reward":4}
Prediction JSONL: {"sample_id":"a","prediction":4} or prediction "UNKNOWN".
Join by exact sample ID. Matrix rows are rewards, columns are predictions.
Abstentions stay in the denominator for overall accuracy. No binary threshold.
"""
import argparse
import hashlib
import json
from pathlib import Path


LEVELS = (1, 2, 3, 4, 5)


def index_rows(rows, field):
    values = {}
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != {'sample_id', field}:
            raise ValueError(f'{field} line {line}: expected only sample_id and {field}')
        key, value = row['sample_id'], row[field]
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f'{field} line {line}: expected nonempty string sample_id')
        if key in values:
            raise ValueError(f'{field} line {line}: duplicate sample_id {key!r}')
        if not (field == 'prediction' and value == 'UNKNOWN'):
            if type(value) is not int or value not in LEVELS:
                raise ValueError(f'{field} line {line}: invalid rating')
        values[key] = value
    if not values:
        raise ValueError(f'empty {field} input')
    return values


def evaluate(reference, predictions):
    truth = index_rows(reference, 'reward')
    guesses = index_rows(predictions, 'prediction')
    if truth.keys() != guesses.keys():
        missing = truth.keys() - guesses.keys()
        extra = guesses.keys() - truth.keys()
        raise ValueError(f'sample_id mismatch: missing={len(missing)}, unexpected={len(extra)}')
    matrix = [[0] * len(LEVELS) for _ in LEVELS]
    support = [0] * len(LEVELS)
    refused = [0] * len(LEVELS)
    correct = error = 0
    for key, reward in truth.items():
        guess = guesses[key]
        support[reward - 1] += 1
        if guess == 'UNKNOWN':
            refused[reward - 1] += 1
            continue
        matrix[reward - 1][guess - 1] += 1
        correct += int(guess == reward)
        error += abs(guess - reward)

    total, abstained = len(truth), sum(refused)
    answered = total - abstained
    return {
        'levels': list(LEVELS), 'matrix_axes': ['reward', 'prediction'],
        'confusion_matrix': matrix, 'support_by_reward': support, 'abstentions_by_reward': refused,
        'total': total, 'answered': answered, 'abstained': abstained, 'all_abstained': answered == 0,
        'correct': correct, 'absolute_error_sum': error, 'coverage': answered / total,
        'answered_mae': error / answered if answered else 'NA',
        'answered_accuracy': correct / answered if answered else 'NA',
        'overall_accuracy': correct / total,
    }


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate JSON field')
    return row


def read_jsonl(path, digest):
    with path.open('rb') as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                yield json.loads(raw.decode('utf-8-sig' if line == 1 else 'utf-8'),
                                 object_pairs_hook=unique_fields)
            except ValueError as exc:
                raise ValueError(f'{path} line {line}: {exc}') from exc


def run(reference, predictions, out):
    hashes = {name: hashlib.sha256() for name in ('reference', 'predictions')}
    report = evaluate(read_jsonl(reference, hashes['reference']),
                      read_jsonl(predictions, hashes['predictions']))
    report['input_sha256'] = {k: h.hexdigest() for k, h in hashes.items()}
    with out.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'predictions', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.reference, args.predictions, args.out), allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))
