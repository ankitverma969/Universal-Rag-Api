"""Authentication and authorization schemas."""

from pydantic import BaseModel, EmailStr, Field


class TokenResponse(BaseModel):
    """Bearer token response payload."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int


class AdminLoginRequest(BaseModel):
    """Admin login request with email and password."""

    email: EmailStr
    password: str = Field(min_length=8)


class OTPRequest(BaseModel):
    """Request for sending an OTP to an admin email address."""

    email: EmailStr


class OTPVerifyRequest(BaseModel):
    """Request to verify an OTP code."""

    email: EmailStr
    otp_code: str = Field(min_length=6, max_length=6)


class UserProfile(BaseModel):
    """Authenticated user/admin profile representation."""

    id: str
    email: EmailStr
    is_active: bool
    is_admin: bool
