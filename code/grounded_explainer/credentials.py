"""Windows-user-encrypted credentials; plaintext never enters an artifact."""
from __future__ import annotations

import ctypes
import getpass
import os
from ctypes import wintypes
from pathlib import Path


KEY_PATH = Path(__file__).resolve().parents[1] / ".secrets" / "openai_key.dpapi"


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _crypt(data: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise RuntimeError("Encrypted local credential storage requires Windows; use OPENAI_API_KEY elsewhere.")
    buffer = ctypes.create_string_buffer(data)
    source = _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = _Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    operation.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    operation.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    # CRYPTPROTECT_UI_FORBIDDEN; default DPAPI scope is the current Windows user.
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise RuntimeError("Windows could not encrypt/decrypt the credential for the current user.")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel32.LocalFree(target.data)


def save_key(key: str, path: Path = KEY_PATH) -> None:
    key = key.strip()
    if not key or not key.startswith("sk-"):
        raise ValueError("Enter an OpenAI API key beginning with sk-.")
    encrypted = _crypt(key.encode("utf-8"), decrypt=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    with temporary.open("xb") as handle:
        handle.write(encrypted)
    temporary.replace(path)


def load_key(path: Path = KEY_PATH) -> str | None:
    environment_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if environment_key:
        return environment_key
    if not path.is_file():
        return None
    return _crypt(path.read_bytes(), decrypt=True).decode("utf-8")


def key_status(path: Path = KEY_PATH) -> dict[str, object]:
    return {"environment_key_present": bool(os.environ.get("OPENAI_API_KEY")),
            "encrypted_key_present": path.is_file(), "storage": "Windows DPAPI current user"}


def check_models(config) -> dict[str, object]:
    from openai import OpenAI
    key = load_key()
    if not key:
        raise RuntimeError("API credential is unavailable")
    client = OpenAI(api_key=key, timeout=20, max_retries=0)
    output = {}
    for model in (config.generation_model, config.chat_model):
        try:
            returned = client.models.retrieve(model)
            output[model] = {"status": "accessible", "returned_id": returned.id}
        except Exception as exc:
            output[model] = {"status": "unavailable", "error_type": type(exc).__name__,
                             "http_status": getattr(exc, "status_code", None),
                             "code": getattr(exc, "code", None)}
    return output


def configure_key(*, gui: bool = False) -> None:
    if not gui:
        save_key(getpass.getpass("OpenAI API key (hidden): "))
        print("API key saved with Windows user encryption. No key value is displayed.")
        return
    import tkinter as tk
    from tkinter import messagebox

    window = tk.Tk()
    window.title("Thesis — encrypted OpenAI key setup")
    window.geometry("560x210")
    tk.Label(window, text="Enter your OpenAI API key. It will be encrypted for your Windows user.",
             wraplength=520).pack(padx=20, pady=15)
    entry = tk.Entry(window, show="*", width=65)
    entry.pack(padx=20, pady=8)
    entry.focus_set()
    outcome = {"saved": False}

    def submit():
        try:
            save_key(entry.get())
        except (ValueError, RuntimeError, OSError) as exc:
            messagebox.showerror("Key setup", str(exc), parent=window)
            return
        entry.delete(0, tk.END)
        outcome["saved"] = True
        window.destroy()

    tk.Button(window, text="Save encrypted key", command=submit).pack(pady=10)
    tk.Label(window, text="A cumulative USD 5 project cap includes prior attempts. Saving the key makes no API calls.").pack()
    window.mainloop()
    if not outcome["saved"]:
        raise RuntimeError("Credential entry was cancelled; no API key was saved.")
    print("Encrypted credential saved; no secret was printed.")
