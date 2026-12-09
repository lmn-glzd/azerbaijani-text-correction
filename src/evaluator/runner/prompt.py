def build_messages(
    text: str,
    system_prompt: str | None,
    user_prompt: str | None = None,
) -> list[dict[str, str]]:

    content = user_prompt.replace("{input}", text) if user_prompt else text
    user = {"role": "user", "content": content}

    # No system turn when there is no system prompt: an empty one still
    # changes what some chat templates render.
    if not system_prompt:
        return [user]

    return [
        {"role": "system", "content": system_prompt},
        user,
    ]
