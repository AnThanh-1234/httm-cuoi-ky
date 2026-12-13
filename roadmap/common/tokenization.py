"""Tách token ngữ cảnh và đáp án sau khi mã hóa chung."""


def encode_pair(encode, context: str, continuation: str):
    if not continuation:
        return encode(context), []
    split = len(context.rstrip())
    if split < len(context):
        context, continuation = context[:split], context[split:] + continuation
    prefix = encode(context)
    whole = encode(context + continuation)
    boundary = 0
    for before, after in zip(prefix, whole):
        if before != after:
            break
        boundary += 1
    return whole[:boundary], whole[boundary:]
