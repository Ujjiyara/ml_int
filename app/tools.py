from datetime import datetime, timezone
from typing import Dict, List


_captured_leads: List[Dict[str, str]] = []


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """Mock API function for lead capture."""
    lead = {
        "name": name,
        "email": email,
        "platform": platform,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "status": "qualified",
    }
    _captured_leads.append(lead)

    # Required assignment output.
    print(f"Lead captured successfully: {name}, {email}, {platform}")

    return {
        "success": True,
        "lead_id": f"LEAD-{len(_captured_leads):04d}",
        "message": f"Lead for {name} captured successfully.",
    }


def get_all_leads() -> List[Dict[str, str]]:
    return list(_captured_leads)


def reset_captured_leads() -> None:
    _captured_leads.clear()
