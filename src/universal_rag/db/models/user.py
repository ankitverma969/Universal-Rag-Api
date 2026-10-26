"""User and Administrative credentials PostgreSQL model."""

from sqlalchemy import Boolean, String
from sqlalchemy.orm import Mapped, mapped_column

from universal_rag.db.base import IdentifiableBase


class User(IdentifiableBase):
    """User account entity for platform access and administrative authorization."""

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
