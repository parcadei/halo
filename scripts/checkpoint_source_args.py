"""The trust opt-in shared by tools that read a tokenizer or checkpoint."""

import argparse

# Each ``--trust_remote_code`` default's rationale and way out, by the source that earns it.
_TRUST_REMOTE_CODE_DEFAULTS = {
    True: (
        "True — the remote-code families, e.g. Bailing/Ling, do not load without it",
        "Pass --no-trust_remote_code for a source you do not trust",
    ),
    False: (
        "False — this source may be a Hub repo",
        "Pass --trust_remote_code for a remote-code family (Bailing/Ling, Laguna) you trust",
    ),
    None: (
        "on for a local checkpoint or an adapter on a local base, off for an adapter whose base is a Hub repo",
        "Pass --trust_remote_code for a remote-code family (Bailing/Ling, Laguna) you trust, "
        "or --no-trust_remote_code for a source you do not",
    ),
}


def add_trust_remote_code_arg(
    parser: argparse.ArgumentParser, *, default: bool | None = True
) -> argparse.ArgumentParser:
    """The default follows the source: a local checkpoint defaults on, since remote-code families (Bailing/Ling,
    Laguna) ship their modeling files inside it; a possible Hub repo (``--model_id``) defaults off, so a downloaded
    third-party repo does not run its code. ``None`` is a tool loading the base an adapter names, which resolves the
    unset flag off that base."""
    note, remedy = _TRUST_REMOTE_CODE_DEFAULTS[default]
    parser.add_argument(
        "--trust_remote_code",
        action=argparse.BooleanOptionalAction,
        default=default,
        help=f"Execute the checkpoint's own modeling/config code when loading it (default: {note}). {remedy}.",
    )
    return parser
