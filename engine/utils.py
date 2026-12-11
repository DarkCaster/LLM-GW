import logger


def count_openai_request_images(request_data: dict) -> int:
    """
    Count image_url content items in OpenAI chat messages.

    Each occurrence counts as one image, including repeated URLs and inline
    data URLs. Images are not downloaded or inspected, and the request is not
    modified.
    """
    messages = request_data.get("messages")
    if not isinstance(messages, list):
        return 0

    image_count = 0
    for message in messages:
        if not isinstance(message, dict):
            continue

        content = message.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                image_count += 1

    return image_count


def parse_openai_request_content(
    request_data: dict, fallback_max_tokens: int
) -> tuple[str, str, int, int]:
    log = logger.get_logger("Utils")
    # For now, supported content comes from input or messages.
    input_data = request_data.get("input")
    messages = request_data.get("messages")

    content_type = ""
    prompt = ""
    max_tokens = 1
    message_count = 0

    if isinstance(input_data, str):
        prompt = input_data
        content_type = "input_str"
        message_count = 1
    elif isinstance(input_data, list):
        content_type = "input_list"
        for item in input_data:
            if isinstance(item, str):
                prompt += item
                message_count += 1
    elif isinstance(messages, list):
        content_type = "messages"
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                prompt += content
                message_count += 1
            elif isinstance(content, list):
                # Handle multi-modal content arrays.
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        prompt += item.get("text", "")
                        message_count += 1

        # Explicit response limits take priority over the configured fallback.
        # Check for None so that an explicit zero is preserved.
        max_tokens = request_data.get("max_tokens")
        if max_tokens is None:
            max_tokens = request_data.get("max_completion_tokens")
        if max_tokens is None:
            max_tokens = fallback_max_tokens
            log.warning(
                "No max_tokens or max_completion_tokens in request "
                "(both absent or null); using fallback_max_tokens=%s "
                "for context-size estimation",
                max_tokens,
            )
    else:
        message_count = 1
        log.error("No supported data for tokenization found in request")

    return content_type, prompt, max_tokens, message_count
