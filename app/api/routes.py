"""API router composition."""

from fastapi import APIRouter

from app.api import admin, auth, buddy, chat, documents, speech, users

router = APIRouter()
router.include_router(auth.router)
router.include_router(users.router)
router.include_router(documents.router)
router.include_router(chat.router)
router.include_router(speech.router)
router.include_router(buddy.router)
router.include_router(admin.router)
