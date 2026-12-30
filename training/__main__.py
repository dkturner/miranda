"""Start recurrent Miranda training, the simple walker, or a legacy motor command."""
import sys


if __name__ == "__main__":
    args = sys.argv[1:]
    options = {arg.partition("=")[0] for arg in args}
    if "--simple" in options:
        from .simple.app import main
        main([arg for arg in args if arg != "--simple"])
    elif "--myodyssey" in options or "--shared" in options:
        from .miranda_motor.__main__ import main
        if args[0].startswith("-"):
            args.insert(0, "preview" if "--myodyssey" in options else "watch")
        main(args)
    elif args and not args[0].startswith("-") and args[0] not in ("watch", "imitate"):
        from .miranda_motor.__main__ import main
        main(args)
    else:
        from .miranda_motor.gait_app import main
        if args and args[0] in ("watch", "imitate"):
            mode = args.pop(0)
            if mode == "imitate":
                args.insert(0, "--headless")
        main([arg for arg in args if arg != "--miranda"])
