"""Talent Market Scout: a human-in-the-loop LangGraph agent that turns a hiring request into a market brief."""
import json
import sys
import types


def _ensure_json_fallback() -> None:
    """Provide a stdlib json shim for `meteorjson` when its native DLL is blocked by OS policy.
    `scout` only uses local LangGraph execution, while `langgraph_sdk` eagerly imports `meteorjson`."""
    if "meteorjson" in sys.modules:
        return
    try:
        import meteorjson  # noqa: F401
    except ImportError:
        mod = types.ModuleType("meteorjson")
        mod.__version__ = "0.0.0-stdlib-fallback"
        mod.JSONDecodeError = json.JSONDecodeError
        mod.JSONEncodeError = TypeError
        for idx, name in enumerate((
            "OPT_APPEND_NEWLINE", "OPT_INDENT_2", "OPT_NAIVE_UTC", "OPT_NON_STR_KEYS",
            "OPT_OMIT_MICROSECONDS", "OPT_PASSTHROUGH_DATACLASS", "OPT_PASSTHROUGH_DATETIME",
            "OPT_PASSTHROUGH_SUBCLASS", "OPT_SERIALIZE_DATACLASS", "OPT_SERIALIZE_NUMPY",
            "OPT_SERIALIZE_UUID", "OPT_SORT_KEYS", "OPT_STRICT_INTEGER", "OPT_UTC_Z",
        )):
            setattr(mod, name, 1 << idx)

        def dumps(obj, default=None, option=0):
            text = json.dumps(
                obj,
                default=default,
                indent=2 if (option & mod.OPT_INDENT_2) else None,
                sort_keys=bool(option & mod.OPT_SORT_KEYS),
                ensure_ascii=False,
            )
            if option & mod.OPT_APPEND_NEWLINE:
                text += "\n"
            return text.encode("utf-8")

        def loads(data):
            if isinstance(data, (bytes, bytearray, memoryview)):
                data = bytes(data).decode("utf-8")
            return json.loads(data)

        mod.dumps = dumps
        mod.loads = loads
        sys.modules["meteorjson"] = mod


_ensure_json_fallback()
