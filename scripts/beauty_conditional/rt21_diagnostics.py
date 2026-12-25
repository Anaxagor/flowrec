"""The old paired decoder experiment required unnormalized beam scores."""


def diagnose(*args, **kwargs):
    raise RuntimeError(
        "Paired legacy beam diagnostics are retired. Use evaluate.verify_beam "
        "to check eligible-child beam against native generation."
    )


if __name__ == "__main__":
    diagnose()
