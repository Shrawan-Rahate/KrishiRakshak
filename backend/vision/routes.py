"""Bounded raw upload avoids multipart buffering before authentication."""
from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from backend.vision.inference import MAX_BYTES, classify, decode


async def scan(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        if len(chunk) + len(data) > MAX_BYTES:
            raise HTTPException(413, "Image too large")
        data.extend(chunk)
    try:
        image = await run_in_threadpool(decode, data)
    except ValueError as exc:
        raise HTTPException(422, "Use a valid JPEG or PNG within the image limits") from exc
    except ImportError as exc:
        raise HTTPException(503, "Image classifier unavailable") from exc
    try:
        return await run_in_threadpool(classify, image)
    except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Image classifier unavailable") from exc
