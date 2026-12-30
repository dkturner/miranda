"""Launch the staged walker trainer or an explicit whole-body command."""
import sys

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].startswith("-"):
        options = {arg.partition("=")[0] for arg in args}
        if "--myodyssey" in options:
            args.insert(0, "preview")
        elif options & {"--shared", "--run", "--backend", "--asset", "--skill", "--level"}:
            args.insert(0, "watch")
    if args and not args[0].startswith("-"):
        from .miranda_motor.__main__ import main
        main(args)
    else:
        from .simple.app import main
        main([arg for arg in args if arg != "--simple"])
