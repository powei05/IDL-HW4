"""Supervised prompt/response examples for HW4P2."""
import re

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from ..utils.webnlg import format_webnlg_prompt


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_NUMBER = re.compile(
    r"[+−-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?|\.\d+)"
    r"(?:e[+-]?\d+)?\s*%?",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\d{4}-\d{2}(?:-\d{2})?(?:t\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:z|[+-]\d{2}:?\d{2})?)?|\d{1,4}/\d{1,2}/\d{1,4}"
    r"|\d{1,2}-\d{1,2}-\d{2,4}",
    re.IGNORECASE,
)
_MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_NAMED_DATE = re.compile(
    rf"(?:(?:{_MONTH})\.? \d{{1,2}}|\d{{1,2}} (?:{_MONTH})\.?)"
    r"(?:,? \d{4})?",
    re.IGNORECASE,
)


def _entity_text(value: str) -> str:
    text = " ".join(value.translate(_QUOTES).replace("_", " ").split())
    if len(text) >= 2 and text[0] in "\"'" and text[0] == text[-1]:
        return text[1:-1].strip()
    return text


def delexicalize_triples(triples: list[str]) -> tuple[list[str], dict[str, str]]:
    """Replace graph entities in first-appearance order and return their surface forms."""
    placeholders = {}
    entities = {}
    rewritten = []
    for triple in triples:
        subject, relation, object_ = (part.strip() for part in triple.split("|"))
        endpoints = []
        for value in (subject, object_):
            text = _entity_text(value)
            lexical_value = _entity_text(value.partition("^^")[0])
            if (
                not text
                or _NUMBER.fullmatch(lexical_value)
                or _DATE.fullmatch(lexical_value)
                or _NAMED_DATE.fullmatch(lexical_value)
            ):
                endpoints.append(value)
                continue

            key = text.casefold()
            if key not in placeholders:
                placeholder = f"[ENT{len(entities) + 1}]"
                placeholders[key] = placeholder
                entities[placeholder] = text
            endpoints.append(placeholders[key])
        rewritten.append(f"{endpoints[0]} | {relation} | {endpoints[1]}")
    return rewritten, entities


def _reference_entity_pattern(names: list[str]) -> re.Pattern[str]:
    separators = {" ": r"[\s_]+", "'": "['‘’]", '"': '["“”]'}
    choices = []
    for name in names:
        pattern = "".join(separators.get(char, re.escape(char)) for char in name)
        choices.append(f"({pattern})")
    return re.compile(r"(?<!\w)(?:" + "|".join(choices) + r")(?!\w)", re.IGNORECASE)


class SFTDataset(Dataset):
    """Build response-only next-token targets from grouped WebNLG records.

    Args:
        records: Inputs with id, triples, and a list of references.
        tokenizer: P1 tokenizer with encode() and eos_id.
        max_length: Maximum number of input tokens, excluding the shifted EOS.
        expand_references: Train on all references; use the first for dev CE.
    """
    def __init__(self, records, tokenizer, max_length, *, expand_references=True):
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
            raise ValueError("max_length must be positive")
        if not records:
            raise ValueError("The dataset must contain examples")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        for record in records:
            refs = record.get("references")
            if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or not r.strip() for r in refs):
                raise ValueError("Every labeled input needs nonempty references")
            triples, entities = delexicalize_triples(record["triples"])
            prompt = tokenizer.encode(format_webnlg_prompt(triples))
            ordered = sorted(entities, key=lambda placeholder: len(entities[placeholder]), reverse=True)
            pattern = None
            if ordered:
                pattern = _reference_entity_pattern([entities[placeholder] for placeholder in ordered])
            for response in refs if expand_references else refs[:1]:
                if pattern is not None:
                    response = pattern.sub(lambda match: ordered[match.lastindex - 1], response)
                answer = tokenizer.encode(response)
                if not prompt or not answer:
                    raise ValueError("Prompt and response must contain tokens")
                if len(prompt) + len(answer) > max_length:
                    raise ValueError(f"Input {record['id']} exceeds context {max_length}; no text was truncated")
                self.examples.append(self._make_example(prompt, answer))

    def _make_example(self, prompt, answer):
        """Return shifted input_ids and labels; supervise response and EOS only."""
        # TODO: Join prompt, response, and EOS. Shift once for next-token prediction.
        # The first response target sits at index len(prompt) - 1.
        tokens = prompt + answer + [self.tokenizer.eos_id]

        input_ids = torch.tensor(tokens[:-1], dtype = torch.long)
        labels = torch.tensor(tokens[1:], dtype = torch.long)

        labels[:len(prompt) - 1] = -100
        return {
            "input_ids": input_ids,
            "labels": labels,
        }
        raise NotImplementedError("Complete _make_example")

    def __len__(self):
        # TODO: Return the number of prompt/response pairs.
        return len(self.examples)
        #raise NotImplementedError("Complete __len__")

    def __getitem__(self, index):
        # TODO: Return one example without allowing the caller to alter stored tensors.
        example = self.examples[index]
        return {
            "input_ids": example["input_ids"].clone(),
            "labels": example["labels"].clone(),
        }
        #raise NotImplementedError("Complete __getitem__")

    def collate_fn(self, examples):
        """Right-pad inputs with EOS, and labels with -100 (not EOS)."""
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        # TODO: Pad each field to the longest example in this batch
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [example["input_ids"] for example in examples],
            batch_first = True,
            padding_value = self.tokenizer.eos_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [example["labels"] for example in examples],
            batch_first = True,
            padding_value = -100
        )
        return {
            "input_ids": input_ids,
            "labels": labels,
        }
        #raise NotImplementedError("Complete collate_fn")
