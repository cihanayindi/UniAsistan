from fastapi import APIRouter

from app.api import auth, conversations, messages, sources, users

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(conversations.router, prefix="/conversations", tags=["conversations"])
api_router.include_router(messages.router, prefix="/conversations", tags=["messages"])
api_router.include_router(sources.router, prefix="/sources", tags=["sources"])
