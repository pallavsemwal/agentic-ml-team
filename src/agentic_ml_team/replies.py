"""Types that the schemas of several agents' replies share."""

from typing import Annotated, Any

from pydantic import AfterValidator


def text(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    if "\0" in value:
        raise ValueError("must not contain NUL")
    return value


Text = Annotated[str, AfterValidator(text), AfterValidator(str.strip)]

# A few sentences. Strict schemas cannot say it, so prompts do.
LONGEST_REASON = 800


def _short(value: str) -> str:
    if len(value) > LONGEST_REASON:
        raise ValueError(f"must have at most {LONGEST_REASON} characters, not {len(value)}")
    return value


# Why an agent chose what it did. The lab notebook keeps it, for the user.
Reason = Annotated[Text, AfterValidator(_short)]


def any_of(schema: dict[str, Any]) -> None:
    """Providers' strict schemas take ``anyOf``, not ``oneOf`` with a discriminator."""
    schema.pop("discriminator", None)
    schema["anyOf"] = schema.pop("oneOf")
