import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles

from app.decision import Reason
from app.inference import Screener
from app.photo import MAX_FILE_SIZE, PhotoError, check_photo

STATIC_DIR = Path(__file__).parent / "static"
QUALITY_REASONS = (Reason.BAD_QUALITY, Reason.STILL_BAD_QUALITY)

@asynccontextmanager
async def lifespan(app):
    app.state.screener = Screener()
    yield

app = FastAPI(title="DR screening research prototype", lifespan=lifespan)

@app.get("/api/cameras")
def cameras(request: Request):
    return request.app.state.screener.camera_names

@app.post("/api/screen")
def screen(
    request: Request,
    photo: Annotated[UploadFile, File()],
    camera: Annotated[str, Form()],
    attempt: Annotated[int, Form(ge=1)] = 1,
):
    screener = request.app.state.screener
    if camera not in screener.camera_names:
        raise HTTPException(400, "unknown_camera")
    data = photo.file.read(MAX_FILE_SIZE + 1)
    try:
        check_photo(data)
    except PhotoError as error:
        raise HTTPException(400, str(error)) from None

    result, scores = screener.screen(io.BytesIO(data), camera, attempt)
    problem = scores.main_problem if result.reason in QUALITY_REASONS else None
    maps = screener.explain(io.BytesIO(data)) if result.reason == Reason.SIGNS_FOUND else None
    return {
        "decision": result.decision,
        "reason": result.reason,
        "problem": problem,
        "maps": {name: base64.b64encode(image).decode() for name, image in maps.items()} if maps else None,
    }

app.mount("/", StaticFiles(directory=STATIC_DIR, html=True))
