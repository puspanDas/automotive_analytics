"""
☁️ Cloud Detection — Detect Streamlit Cloud vs Local Environment

Provides `is_cloud()` to gate features that require local-only resources
(disk persistence, C++ compilation, local LLM models, etc.).
"""

import os
import functools


@functools.lru_cache(maxsize=1)
def is_cloud() -> bool:
    """
    Return True if the app is running on Streamlit Community Cloud.

    Detection heuristics (in priority order):
    1. STREAMLIT_SHARING_MODE env var (set by Streamlit Cloud)
    2. HOSTNAME starting with 'streamlit' (container naming convention)
    3. Filesystem writability test (project root is read-only on cloud)
    """
    # Heuristic 1: Official Streamlit Cloud env var
    if os.environ.get("STREAMLIT_SHARING_MODE"):
        return True

    # Heuristic 2: Common cloud environment markers
    if os.environ.get("STREAMLIT_SERVER_HEADLESS") == "true":
        # Check additional cloud-only signals
        hostname = os.environ.get("HOSTNAME", "")
        if hostname.startswith("streamlit") or "heroku" in hostname:
            return True

    # Heuristic 3: Check if the project root is writable
    # On Streamlit Cloud, the app directory is typically read-only
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_file = os.path.join(project_root, ".cloud_write_test")
    try:
        with open(test_file, "w") as f:
            f.write("test")
        os.remove(test_file)
        return False  # Writable = local
    except (OSError, PermissionError):
        return True  # Not writable = cloud

    return False


def get_tmp_dir(subdir: str = "") -> str:
    """
    Return a writable temporary directory path, safe for both cloud and local.

    On cloud: uses /tmp/<subdir>
    On local: uses the project's own directory structure
    """
    import tempfile

    if is_cloud():
        base = os.path.join(tempfile.gettempdir(), "autoanalytics")
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    path = os.path.join(base, subdir) if subdir else base
    os.makedirs(path, exist_ok=True)
    return path
