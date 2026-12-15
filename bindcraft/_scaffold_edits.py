# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0

"""Pure-Python residue flag definitions and `mutate_positions` span parser (JAX-free)."""
from __future__ import annotations

import re
from enum import IntFlag


class ResidueFlags(IntFlag):
    NONE = 0
    DESIGN = 1 << 0
    TEMPLATE = 1 << 1
    SEQUENCE = 1 << 2
    CONTACT = 1 << 3
    HOTSPOT = 1 << 4
    COLDSPOT = 1 << 5
    CYCLIC = 1 << 6
    PADDING = 1 << 7


_EDIT_RE = re.compile(
    r'(?P<chain>[A-Za-z]+)(?P<start>\d+)(?:-(?P<end>\d+))?(?:\((?P<lengths>[^)]+)\))?(?P<flags>(?:[+-][A-Za-z]+|[*!])*)'
)


def parse_residue_length_choices(length_specification: str) -> list[int]:
    length_choices: list[int] = []
    for length_option in length_specification.split(','):
        length_option = length_option.strip()
        if '-' in length_option:
            minimum_length, maximum_length = (int(length_value) for length_value in length_option.split('-', 1))
            length_choices.extend(range(min(minimum_length, maximum_length), max(minimum_length, maximum_length) + 1))
        else:
            length_choices.append(int(length_option))
    return length_choices


def named_residue_flag(name: str) -> ResidueFlags:
    if name not in ResidueFlags.__members__:
        raise ValueError(
            f'residue span flag {name!r} is not a residue flag; the flags are {", ".join(flag.name for flag in ResidueFlags)}'
        )
    return ResidueFlags[name]


def scaffold_edit_spans(
    edit_string: str,
    chain_letter: str,
    default_flags: ResidueFlags = ResidueFlags.DESIGN | ResidueFlags.CONTACT,
) -> list:
    edit_spans, unmatched_text, parsed_position = [], [], 0
    for residue_selection in _EDIT_RE.finditer(edit_string):
        unmatched_text.append(edit_string[parsed_position:residue_selection.start()].strip(', '))
        parsed_position = residue_selection.end()
        if residue_selection.group('chain') != chain_letter:
            continue
        start = int(residue_selection.group('start'))
        end = int(residue_selection.group('end')) if residue_selection.group('end') else start
        start, end = min(start, end), max(start, end)
        replacement_length_choices = residue_selection.group('lengths')
        flags = default_flags
        for flag_delta in re.findall(r'[+-][A-Za-z]+|[*!]', residue_selection.group('flags')):
            flag = (
                ResidueFlags.CONTACT
                if flag_delta == '*'
                else ResidueFlags.DESIGN
                if flag_delta == '!'
                else named_residue_flag(flag_delta[1:])
            )
            flags = flags | flag if flag_delta.startswith('+') else flags & ~flag
        edit_spans.append(
            (
                start,
                end,
                parse_residue_length_choices(replacement_length_choices) if replacement_length_choices else None,
                flags,
            )
        )
    unmatched_text.append(edit_string[parsed_position:].strip(', '))
    if any(unmatched_text):
        raise ValueError(
            f'residue spans {edit_string!r} carry {" ".join(dict.fromkeys(text for text in unmatched_text if text))!r} outside any span; a span is written "A35", "A35-40", "A35-40(5-7)", "A35*" for a framework position, "A35!" to hold the residue unredesigned, or "A35+COLDSPOT" to set a flag by name'
        )
    return edit_spans


def scaffold_edit_flags(edit_string: str) -> list:
    return [
        flags
        for chain_letter in dict.fromkeys(match.group('chain') for match in _EDIT_RE.finditer(edit_string))
        for _, _, _, flags in scaffold_edit_spans(edit_string, chain_letter)
    ]
