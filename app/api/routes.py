"""API router composition."""

from fastapi import APIRouter

from app.api import admin, auth, chat, documents, users

router = APIRouter()
router.include_router(auth.router)
router.include_router(users.router)
router.include_router(documents.router)
router.include_router(chat.router)
router.include_router(admin.router)
