"""Authentication and Administrative access routes."""

from fastapi import APIRouter, HTTPException, status

from universal_rag.schemas.auth import (
    AdminLoginRequest,
    OTPRequest,
    OTPVerifyRequest,
    TokenResponse,
    UserProfile,
)
from universal_rag.schemas.common import APIResponse

router = APIRouter(prefix="/auth", tags=["Authentication & Administration"])


@router.post(
    "/login",
    response_model=APIResponse[TokenResponse],
    summary="Admin credentials login",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def admin_login(payload: AdminLoginRequest) -> APIResponse[TokenResponse]:
    """Admin email and password login (Foundation stub; implementation in Phase 4)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Administrative password authentication will be enabled in Phase 4.",
    )


@router.post(
    "/otp/request",
    response_model=APIResponse[dict[str, str]],
    summary="Request email OTP",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def request_otp(payload: OTPRequest) -> APIResponse[dict[str, str]]:
    """Dispatch one-time verification password to admin email (Foundation stub)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Email OTP verification will be enabled in Phase 4.",
    )


@router.post(
    "/otp/verify",
    response_model=APIResponse[TokenResponse],
    summary="Verify email OTP",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def verify_otp(payload: OTPVerifyRequest) -> APIResponse[TokenResponse]:
    """Verify email OTP code and issue admin JWT access token (Foundation stub)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Email OTP verification will be enabled in Phase 4.",
    )


@router.get(
    "/me",
    response_model=APIResponse[UserProfile],
    summary="Current authenticated user profile",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
async def get_current_user_profile() -> APIResponse[UserProfile]:
    """Fetch current user identity and authorization claims (Foundation stub)."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="User session inspection will be enabled in Phase 4.",
    )
