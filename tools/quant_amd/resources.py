"""Process-local resource readings for the AMD pilot."""
import sys


def peak_working_set():
    """OS high-water mark of this process in bytes, including file mappings."""
    if sys.platform != "win32":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024
    import ctypes as c

    class Counters(c.Structure):
        _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                    ("remaining", c.c_size_t * 7)]

    counters = Counters()
    query = c.WinDLL("kernel32", use_last_error=True).K32GetProcessMemoryInfo
    query.argtypes = [c.c_void_p, c.POINTER(Counters), c.c_uint32]
    if not query(c.c_void_p(-1), c.byref(counters), c.sizeof(counters)):
        raise c.WinError(c.get_last_error())
    return counters.peak
