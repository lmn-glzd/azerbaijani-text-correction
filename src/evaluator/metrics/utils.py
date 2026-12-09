from .base_metrics import References


def _as_list(refs: References) -> list[str]:
    refs = [refs] if isinstance(refs, str) else list(refs)

    if not refs:
        raise ValueError("at least one reference is required")
    return refs
