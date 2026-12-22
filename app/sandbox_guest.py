"""Entrypoint mounted inside Bubblewrap. Everything in this process is disposable."""
import ctypes
import errno
import json
import os
import resource
import sys


def restrict_syscalls():
    # Allow single-process Python file I/O and computation within the mount namespace.
    # libseccomp handles the native syscall numbers and rejects other architectures.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not context:
        raise RuntimeError("Cannot initialize seccomp")
    allowed = """
        read write readv writev pread64 pwrite64 close close_range lseek fcntl ioctl dup dup2 dup3
        open openat openat2 stat lstat fstat newfstatat statx statfs fstatfs access faccessat faccessat2
        getcwd chdir fchdir getdents64 readlink readlinkat mkdir mkdirat rmdir unlink unlinkat
        rename renameat renameat2 link linkat symlink symlinkat chmod fchmod fchmodat fchmodat2 utimensat
        truncate ftruncate fsync fdatasync umask flock sendfile copy_file_range
        brk mmap mmap2 munmap mremap mprotect madvise futex futex_time64
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack getpid getppid gettid getuid geteuid
        getgid getegid getgroups getrandom gettimeofday clock_gettime clock_getres clock_nanosleep
        nanosleep times getrusage getrlimit prlimit64 uname sysinfo sched_getaffinity sched_yield
        poll ppoll select pselect6 exit exit_group
    """.split()
    try:
        for name in allowed:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(context, 0x7fff0000, number, 0) < 0:  # SCMP_ACT_ALLOW
                raise RuntimeError(f"Cannot configure seccomp for {name}")
        if lib.seccomp_load(context) < 0:
            raise RuntimeError("Cannot apply seccomp")
    finally:
        lib.seccomp_release(context)


def main():
    for key, limit in (
        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, 10),
        (resource.RLIMIT_AS, 768 * 1024**2), (resource.RLIMIT_FSIZE, 96 * 1024**2),
        (resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_NPROC, 0),
    ):
        resource.setrlimit(key, (limit, limit))
    restrict_syscalls()
    job = json.load(sys.stdin)
    if job["packages"]:
        sys.path.insert(0, "/installer")
        from pip._internal.cli.main import main as pip
        status = pip(["--isolated", "--disable-pip-version-check", "--no-cache-dir", "install",
                      "--quiet", "--no-index", "--find-links=/wheels", "--only-binary=:all:",
                      "--no-compile", "--target=/tmp/packages", *job["packages"]])
        if status:
            raise SystemExit(status)
    sys.path.insert(0, "/tmp/packages")
    os.makedirs("/tmp/work", exist_ok=True)
    os.chdir("/tmp/work")
    with open("experiment.py", "w", encoding="utf-8") as source:
        source.write(job["code"])
    exec(compile(job["code"], "experiment.py", "exec"), {"__name__": "__main__", "__file__": "experiment.py"})


if __name__ == "__main__":
    main()
