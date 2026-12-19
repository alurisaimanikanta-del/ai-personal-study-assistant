from pathlib import Path

MAX_FILE_SIZE_MB = 20
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def validate_file(file_name, file_bytes):
    extension = Path(file_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF and TXT files are supported.")

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    file_size_mb = len(file_bytes) / (1024 * 1024)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError("File exceeds the maximum size of 20 MB.")

    return True