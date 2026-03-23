import os
import tempfile
from src.mcp.filesystem_server import save_report, read_report


def test_save_and_read_report():
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test_report.md")
        save_report(filepath, "# Test Report\n\nContent here.")
        content = read_report(filepath)
        assert content == "# Test Report\n\nContent here."


def test_save_report_creates_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "subdir", "report.md")
        save_report(filepath, "# Report")
        assert os.path.exists(filepath)
